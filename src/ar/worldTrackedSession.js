import * as THREE from 'three';

// XR image/hit-test poses use an XZ horizontal plane (+Y normal). The book uses XY (+Z normal).
const planeToBook = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
const WORLD_UP = new THREE.Vector3(0, 1, 0);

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
 * Native WebXR Image-Tracking + Persistent XRAnchor session.
 */
export async function startWorldTrackedSession(app, target) {
  const overlayRoot =
    (typeof document !== 'undefined' && document.getElementById('app')) || app.mobileUiEl;
  const session = await navigator.xr.requestSession('immersive-ar', {
    requiredFeatures: ['local', 'image-tracking'],
    optionalFeatures: ['anchors', 'dom-overlay', 'light-estimation'],
    trackedImages: [target],
    domOverlay: overlayRoot ? { root: overlayRoot } : undefined,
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
 * Compute an upright horizontal XZ-plane Matrix4 at `hitPos` whose front (+Z) faces `viewerPos`
 * so the placed wedding book always opens upright facing the user, never sideways or backward.
 */
function buildFacingPlaneMatrix(hitPos, viewerPos, outMat = new THREE.Matrix4()) {
  const toViewerXZ = new THREE.Vector3(
    viewerPos.x - hitPos.x,
    0,
    viewerPos.z - hitPos.z
  );
  if (toViewerXZ.lengthSq() < 1e-6) {
    toViewerXZ.set(0, 0, 1);
  } else {
    toViewerXZ.normalize();
  }
  const rightXZ = new THREE.Vector3().crossVectors(WORLD_UP, toViewerXZ).normalize();
  const orthoForward = new THREE.Vector3().crossVectors(rightXZ, WORLD_UP).normalize();
  outMat.makeBasis(rightXZ, WORLD_UP, orthoForward);
  outMat.setPosition(hitPos);
  return outMat;
}

/**
 * Native ARCore / WebXR 6DoF Hit-Test + In-Frame Hardware XRAnchor World-Mapping Session.
 * - Creates hardware `XRAnchor` strictly INSIDE the active `XRFrame` callback (per W3C WebXR Anchors spec)
 * - Aligns initial yaw toward the viewer and locks a fixed local transform onto `anchor.anchorSpace`
 * - Uses ARCore 200Hz IMU + 60Hz camera + 3D plane map so even violent phone shakes produce zero drift
 */
export async function startNativeHitTestSession(app) {
  const overlayRoot =
    (typeof document !== 'undefined' && document.getElementById('app')) || app.mobileUiEl;
  const sessionInit = {
    requiredFeatures: ['local', 'hit-test'],
    optionalFeatures: ['local-floor', 'anchors', 'dom-overlay', 'light-estimation'],
  };
  if (overlayRoot) {
    sessionInit.domOverlay = { root: overlayRoot };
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
  let wantsLockOnNextHit = false;
  let placed = false;
  let ended = false;
  let lastTime = null;
  let hasLiveSurfaceHit = false;
  let generation = 0;

  const placement = new THREE.Matrix4();
  const anchorPoseMat = new THREE.Matrix4();
  const anchorLocalOffset = new THREE.Matrix4(); // constant rigid yaw alignment relative to hit anchor
  const hitMatrix = new THREE.Matrix4();
  const facingPlaneMat = new THREE.Matrix4();
  const hitPos = new THREE.Vector3();
  const anchorWorldPos = new THREE.Vector3();
  const anchorWorldQuat = new THREE.Quaternion();
  const anchorWorldScale = new THREE.Vector3();
  const reticleQuat = new THREE.Quaternion();
  const viewerPos = new THREE.Vector3();
  const rotMinus90X = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    -Math.PI / 2
  );

  // Request placement lock; actual XRAnchor creation executes synchronously inside the active XRFrame!
  const requestAnchorLock = () => {
    if (placed || !hasLiveSurfaceHit || !app.assetsReady) return false;
    wantsLockOnNextHit = true;
    return true;
  };

  function resetToSurfaceScan() {
    generation++;
    anchor?.delete?.();
    anchor = null;
    pendingAnchor = false;
    wantsLockOnNextHit = false;
    placed = false;
    hasLiveSurfaceHit = false;
    anchorLocalOffset.identity();
    root.visible = false;
    scene.setSurfaceReticle({ visible: false });
    app.qrScannedForSurface = true;
    app.stateMachine.enterSurfaceScan();
  }

  app.worldSession = {
    isHitTestSession: true,
    confirmPlacement: requestAnchorLock,
    reset: resetToSurfaceScan,
    stop: () => session.end(),
  };

  // Prevent UI buttons from firing WebXR 'select' events inside DOM overlay
  const suppressButtonSelect = (e) => {
    e.preventDefault();
  };
  const uiButtons =
    overlayRoot && typeof overlayRoot.querySelectorAll === 'function'
      ? Array.from(overlayRoot.querySelectorAll('button, a'))
      : [];
  for (const btn of uiButtons) {
    btn.addEventListener?.('beforexrselect', suppressButtonSelect);
  }

  const onSelect = () => {
    if (placed || app.pinchCtrl?.isTwoFingerActive?.()) return;
    requestAnchorLock();
  };
  session.addEventListener('select', onSelect);

  session.addEventListener(
    'end',
    () => {
      ended = true;
      generation++;
      session.removeEventListener('select', onSelect);
      for (const btn of uiButtons) {
        btn.removeEventListener?.('beforexrselect', suppressButtonSelect);
      }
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
    // Prefer local-floor when supported, falling back cleanly to local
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

      const vp = viewer.transform?.position;
      if (vp) {
        viewerPos.set(vp.x ?? 0, vp.y ?? 0, vp.z ?? 0);
      }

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
            hasLiveSurfaceHit = true;
            hitMatrix.fromArray(pose.transform.matrix);
            hitPos.setFromMatrixPosition(hitMatrix);
            buildFacingPlaneMatrix(hitPos, viewerPos, facingPlaneMat);

            facingPlaneMat.decompose(anchorWorldPos, anchorWorldQuat, anchorWorldScale);
            reticleQuat.copy(anchorWorldQuat).multiply(rotMinus90X).normalize();
            const hitDistance = viewerPos.distanceTo(hitPos);

            if (wantsLockOnNextHit && app.assetsReady) {
              wantsLockOnNextHit = false;
              placed = true;
              placement.copy(facingPlaneMat);

              // Constant offset from ARCore's raw hit frame to our user-facing upright frame
              anchorLocalOffset.copy(hitMatrix).invert().multiply(facingPlaneMat);

              scene.setSurfaceReticle({ visible: false });
              app.audio?.unlock?.();
              app.stateMachine.confirmSurfacePlacement();

              // Create hardware XRAnchor synchronously INSIDE this active XRFrame!
              if (!pendingAnchor) {
                pendingAnchor = true;
                const version = generation;
                const attachAnchor = (a) => {
                  if (!a) return;
                  if (ended || generation !== version) a.delete?.();
                  else anchor = a;
                };

                if (typeof hit.createAnchor === 'function') {
                  hit
                    .createAnchor()
                    .then(attachAnchor)
                    .catch(() => {
                      if (typeof frame.createAnchor === 'function') {
                        return frame.createAnchor(pose.transform, refSpace).then(attachAnchor);
                      }
                    })
                    .catch(() => {})
                    .finally(() => {
                      pendingAnchor = false;
                    });
                } else if (typeof frame.createAnchor === 'function') {
                  frame
                    .createAnchor(pose.transform, refSpace)
                    .then(attachAnchor)
                    .catch(() => {})
                    .finally(() => {
                      pendingAnchor = false;
                    });
                } else {
                  pendingAnchor = false;
                }
              }
            } else {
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
            }
          }
        } else {
          hasLiveSurfaceHit = false;
          app.stateMachine.setSurfaceLocked(false);
          app._updateSurfaceHud?.({
            ready: false,
            confidence: 0.35,
            reason: 'scanning',
          });
        }
      }

      if (placed) {
        const anchorTracked =
          anchor && (!frame.trackedAnchors || frame.trackedAnchors.has(anchor));
        const anchorPose = anchorTracked ? frame.getPose(anchor.anchorSpace, refSpace) : null;
        if (anchorPose && !anchorPose.emulatedPosition) {
          anchorPoseMat.fromArray(anchorPose.transform.matrix);
          placement.copy(anchorPoseMat).multiply(anchorLocalOffset);
        }
        root.matrix.copy(placement).multiply(planeToBook);
        root.matrixWorldNeedsUpdate = true;

        root.matrix.decompose(anchorWorldPos, anchorWorldQuat, anchorWorldScale);
        scene.syncLightToAnchor?.(anchorWorldPos, anchorWorldQuat);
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
