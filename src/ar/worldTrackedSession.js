import * as THREE from 'three';

// XR image/hit-test poses use an XZ horizontal plane (+Y normal). The book uses XY (+Z normal).
const planeToBook = new THREE.Matrix4().makeRotationX(-Math.PI / 2);

export async function checkNativeHitTestSupport() {
  if (
    typeof navigator === 'undefined' ||
    !navigator.xr ||
    typeof navigator.xr.isSessionSupported !== 'function'
  ) {
    return false;
  }
  try {
    return Boolean(await navigator.xr.isSessionSupported('immersive-ar'));
  } catch {
    return false;
  }
}

export async function prepareTrackedImage(config) {
  if (
    !navigator.xr ||
    !window.createImageBitmap ||
    !window.XRFrame ||
    !('getImageTrackingResults' in XRFrame.prototype)
  ) {
    return null;
  }
  if (!(await navigator.xr.isSessionSupported('immersive-ar'))) return null;
  const response = await fetch('./targets/wedding-card.jpg');
  if (!response.ok) return null;
  return {
    image: await createImageBitmap(await response.blob()),
    widthInMeters: config.tracking?.printedTargetWidthMeters ?? config.qr.cardWidthMeters,
  };
}

/**
 * Native WebXR Image-Tracking + Persistent XRAnchor session (Android Chrome with image-tracking).
 */
export async function startWorldTrackedSession(app, target) {
  const session = await navigator.xr.requestSession('immersive-ar', {
    requiredFeatures: ['local', 'image-tracking'],
    optionalFeatures: ['anchors', 'dom-overlay', 'light-estimation'],
    trackedImages: [target],
    domOverlay: { root: app.mobileUiEl },
  });
  const scene = app.arScene;
  const renderer = scene.renderer;
  const root = scene.qrAnchorGroup;
  let anchor;
  let pending = false;
  let placed = false;
  let ended = false;
  let lastTime;
  const placement = new THREE.Matrix4();

  function reset() {
    anchor?.delete();
    anchor = null;
    placed = false;
    root.visible = false;
    app.stateMachine.resetToScanning();
  }
  let generation = 0;
  app.worldSession = {
    reset() {
      generation++;
      reset();
    },
    stop: () => session.end(),
  };

  session.addEventListener(
    'end',
    () => {
      ended = true;
      generation++;
      anchor?.delete();
      renderer.setAnimationLoop(null);
      renderer.xr.enabled = false;
      root.matrixAutoUpdate = true;
      root.matrix.identity();
      root.visible = false;
      scene.externalRenderer = false;
      app.worldSession = null;
      app.stateMachine.resetToScanning();
      app.scanOverlayEl.classList.add('hidden');
      app.permScreenEl.classList.remove('hidden');
      app.btnStartEl.disabled = false;
      app.btnStartEl.textContent = 'Open Camera & Scan QR';
    },
    { once: true }
  );

  try {
    renderer.xr.enabled = true;
    renderer.xr.setReferenceSpaceType('local');
    await renderer.xr.setSession(session);
    if (
      session.getTrackedImageScores &&
      (await session.getTrackedImageScores())[0] === 'untrackable'
    ) {
      throw new Error('Image tracking unavailable');
    }
    scene.externalRenderer = true;
    root.matrixAutoUpdate = false;
    app.permScreenEl.classList.add('hidden');
    app.stateMachine.startScanning();

    renderer.setAnimationLoop((time, frame) => {
      if (!frame || ended) return;
      const space = renderer.xr.getReferenceSpace();
      const viewer = frame.getViewerPose(space);
      const dt = lastTime == null ? 0 : (time - lastTime) / 1000;
      lastTime = time;
      if (!viewer || viewer.emulatedPosition) {
        root.visible = false;
        return;
      }

      if (!placed && app.assetsReady) {
        const image = Array.from(frame.getImageTrackingResults()).find(
          (r) => r.index === 0 && r.trackingState === 'tracked'
        );
        const pose = image && frame.getPose(image.imageSpace, space);
        if (pose && !pose.emulatedPosition) {
          placement.fromArray(pose.transform.matrix);
          placed = true;
          app.stateMachine.onTargetFound();
          if (frame.createAnchor && !pending) {
            pending = true;
            const version = generation;
            frame
              .createAnchor(pose.transform, space)
              .then((a) => {
                if (ended || generation !== version) a.delete();
                else anchor = a;
              })
              .catch(() => {})
              .finally(() => {
                pending = false;
              });
          }
        }
      }

      if (placed) {
        const anchorTracked =
          anchor && (!frame.trackedAnchors || frame.trackedAnchors.has(anchor));
        const pose = anchorTracked && frame.getPose(anchor.anchorSpace, space);
        if (pose && !pose.emulatedPosition) {
          placement.fromArray(pose.transform.matrix);
        }
        root.matrix.copy(placement).multiply(planeToBook);
        root.matrixWorldNeedsUpdate = true;
        scene.update(dt, time / 1000, app.stateMachine.update(dt));
      }
      renderer.render(scene.scene, scene.camera);
    });
  } catch (error) {
    await session.end().catch(() => {});
    throw error;
  }
}

/**
 * Native ARCore / WebXR 6DoF Hit-Test + Hardware XRAnchor World-Mapping Session.
 * Uses OS-level C++ VIO + multi-plane meshing + continuous XRAnchor loop-closure drift correction
 * so the 3D wedding invitation stays locked to the exact physical spot even under heavy shaking.
 */
export async function startNativeHitTestSession(app) {
  const sessionInit = {
    requiredFeatures: ['local', 'hit-test'],
    optionalFeatures: ['local-floor', 'anchors', 'dom-overlay', 'light-estimation'],
  };
  if (app.mobileUiEl) {
    sessionInit.domOverlay = { root: app.mobileUiEl };
  }

  const session = await navigator.xr.requestSession('immersive-ar', sessionInit);
  const scene = app.arScene;
  const renderer = scene.renderer;
  const root = scene.qrAnchorGroup;

  let viewerSpace = null;
  let hitTestSource = null;
  let lightProbe = null;
  let anchor = null;
  let pendingAnchor = false;
  let placed = false;
  let ended = false;
  let lastTime = null;
  let latestHitResult = null;
  let latestHitPose = null;
  let generation = 0;

  const placement = new THREE.Matrix4();
  const hitPos = new THREE.Vector3();
  const hitQuat = new THREE.Quaternion();
  const hitScale = new THREE.Vector3();
  const reticleQuat = new THREE.Quaternion();
  const viewerPos = new THREE.Vector3();
  const rotMinus90X = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    -Math.PI / 2
  );

  const lockPlacementFromLatestHit = () => {
    if (placed || !latestHitPose || !app.assetsReady) return false;
    placement.fromArray(latestHitPose.transform.matrix);
    placed = true;
    scene.setSurfaceReticle({ visible: false });
    app.audio?.unlock?.();
    app.stateMachine.confirmSurfacePlacement();

    const version = generation;
    if (!pendingAnchor) {
      if (latestHitResult && typeof latestHitResult.createAnchor === 'function') {
        pendingAnchor = true;
        latestHitResult
          .createAnchor()
          .then((a) => {
            if (ended || generation !== version) a.delete?.();
            else anchor = a;
          })
          .catch(() => {})
          .finally(() => {
            pendingAnchor = false;
          });
      }
    }
    return true;
  };

  function resetToSurfaceScan() {
    generation++;
    anchor?.delete?.();
    anchor = null;
    placed = false;
    latestHitResult = null;
    latestHitPose = null;
    root.visible = false;
    scene.setSurfaceReticle({ visible: false });
    app.qrScannedForSurface = true;
    app.stateMachine.enterSurfaceScan();
  }

  app.worldSession = {
    isHitTestSession: true,
    confirmPlacement: lockPlacementFromLatestHit,
    reset: resetToSurfaceScan,
    stop: () => session.end(),
  };

  const onSelect = (evt) => {
    if (placed) return;
    // Ignore UI button clicks inside DOM overlay
    const targetEl = evt?.inputSource?.gamepad ? null : document.activeElement;
    if (targetEl && targetEl.tagName === 'BUTTON') return;
    lockPlacementFromLatestHit();
  };
  session.addEventListener('select', onSelect);

  session.addEventListener(
    'end',
    () => {
      ended = true;
      generation++;
      session.removeEventListener('select', onSelect);
      hitTestSource?.cancel?.();
      anchor?.delete?.();
      renderer.setAnimationLoop(null);
      renderer.xr.enabled = false;
      root.matrixAutoUpdate = true;
      root.matrix.identity();
      root.visible = false;
      scene.setSurfaceReticle({ visible: false });
      scene.externalRenderer = false;
      app.worldSession = null;
      app.surfaceOverlayEl?.classList.add('hidden');
      app.scanOverlayEl?.classList.add('hidden');
      app.permScreenEl?.classList.remove('hidden');
      if (app.btnStartEl) {
        app.btnStartEl.disabled = false;
        app.btnStartEl.textContent = 'Open Camera & Scan QR';
      }
    },
    { once: true }
  );

  try {
    renderer.xr.enabled = true;
    renderer.xr.setReferenceSpaceType('local');
    await renderer.xr.setSession(session);

    viewerSpace = await session.requestReferenceSpace('viewer');
    hitTestSource = await session.requestHitTestSource({ space: viewerSpace });
    if (typeof session.requestLightProbe === 'function') {
      lightProbe = await session.requestLightProbe().catch(() => null);
    }

    scene.externalRenderer = true;
    root.matrixAutoUpdate = false;
    app.permScreenEl?.classList.add('hidden');
    app.scanOverlayEl?.classList.add('hidden');
    app.videoEl?.classList.add('hidden');
    app.xr8FeedCanvasEl?.classList.add('hidden');
    app.qrScannedForSurface = true;
    app.stateMachine.onCameraReady();
    app.stateMachine.enterSurfaceScan();

    renderer.setAnimationLoop((time, frame) => {
      if (!frame || ended) return;
      const refSpace = renderer.xr.getReferenceSpace();
      const viewer = frame.getViewerPose(refSpace);
      const dt = lastTime == null ? 0.016 : Math.min(0.1, (time - lastTime) / 1000);
      lastTime = time;

      if (!viewer) return;

      // Adapt scene lighting smoothly to real-world room brightness when light-estimation is active
      if (lightProbe && typeof frame.getLightEstimate === 'function') {
        const est = frame.getLightEstimate(lightProbe);
        if (est?.primaryLightIntensity) {
          const lum =
            (est.primaryLightIntensity.x * 0.299 +
              est.primaryLightIntensity.y * 0.587 +
              est.primaryLightIntensity.z * 0.114) *
            135;
          if (Number.isFinite(lum) && lum > 5) {
            scene.adaptNaturalLighting(Math.min(220, Math.max(25, lum)));
          }
        }
      }

      if (!placed) {
        const hits = hitTestSource ? frame.getHitTestResults(hitTestSource) : [];
        if (hits.length > 0) {
          const hit = hits[0];
          const pose = hit.getPose(refSpace);
          if (pose) {
            latestHitResult = hit;
            latestHitPose = pose;
            placement.fromArray(pose.transform.matrix);
            placement.decompose(hitPos, hitQuat, hitScale);
            reticleQuat.copy(hitQuat).multiply(rotMinus90X).normalize();

            const vp = viewer.transform.position;
            viewerPos.set(vp.x, vp.y, vp.z);
            const hitDistance = viewerPos.distanceTo(hitPos);

            scene.setSurfaceReticle({
              visible: true,
              position: hitPos,
              quaternion: reticleQuat,
              ready: true,
              confidence: 1.0,
            });
            app.stateMachine.setSurfaceLocked(true);
            app._updateSurfaceHud?.({
              ready: true,
              confidence: 1.0,
              reason: 'ready',
              hitDistance,
            });

            // Opportunistically upgrade fallback frame.createAnchor if hit.createAnchor is absent
            if (!hit.createAnchor && frame.createAnchor && app._pendingNativeConfirm) {
              app._pendingNativeConfirm = false;
              lockPlacementFromLatestHit();
              const version = generation;
              frame
                .createAnchor(pose.transform, refSpace)
                .then((a) => {
                  if (ended || generation !== version) a.delete?.();
                  else anchor = a;
                })
                .catch(() => {});
            }
          }
        } else {
          latestHitResult = null;
          latestHitPose = null;
          app.stateMachine.setSurfaceLocked(false);
          app._updateSurfaceHud?.({
            ready: false,
            confidence: 0.35,
            reason: 'scanning',
          });
        }
      } else {
        const anchorTracked =
          anchor && (!frame.trackedAnchors || frame.trackedAnchors.has(anchor));
        const anchorPose = anchorTracked ? frame.getPose(anchor.anchorSpace, refSpace) : null;
        if (anchorPose && !anchorPose.emulatedPosition) {
          placement.fromArray(anchorPose.transform.matrix);
        }
        root.matrix.copy(placement).multiply(planeToBook);
        root.matrixWorldNeedsUpdate = true;
      }

      const snap = app.stateMachine.update(
        dt,
        app.config.animations?.coupleRotateDegPerSec ?? 20.0
      );
      scene.update(dt, time / 1000, snap);
      renderer.render(scene.scene, scene.camera);
    });
  } catch (error) {
    await session.end().catch(() => {});
    throw error;
  }
}
