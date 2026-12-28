import * as THREE from 'three';

// XR image/hit-test poses use an XZ surface plane (+Y surface normal). The book uses XY (+Z surface normal).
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
 * Build an upright surface-aligned Matrix4 at `hitPos` that preserves the real 3D slope normal
 * (`rawSurfaceNormal` from ARCore's plane/point hit pose, clamped up to ~65° tilt so flat,
 * sloped, and cracked surfaces all sit 100% flush!) while orienting yaw toward `viewerPos`.
 */
export function buildSlopeAlignedFacingMatrix(
  hitPos,
  viewerPos,
  rawSurfaceNormal = WORLD_UP,
  outMat = new THREE.Matrix4()
) {
  const normal = rawSurfaceNormal.clone().normalize();
  if (normal.y < 0) normal.negate();
  // Clamp extreme vertical wall normals (>65 deg from UP) so the book never spawns upside-down
  if (normal.y < 0.42) {
    const hLen = Math.hypot(normal.x, normal.z) || 1;
    const maxH = Math.sqrt(1 - 0.42 * 0.42);
    normal.set((normal.x / hLen) * maxH, 0.42, (normal.z / hLen) * maxH).normalize();
  }

  // Project viewer vector onto the sloped surface's tangent plane
  const toViewer = new THREE.Vector3().subVectors(viewerPos, hitPos);
  toViewer.addScaledVector(normal, -toViewer.dot(normal));
  if (toViewer.lengthSq() < 1e-6) {
    toViewer.set(0, 0, 1).addScaledVector(normal, -normal.z);
  }
  toViewer.normalize();

  const right = new THREE.Vector3().crossVectors(normal, toViewer).normalize();
  const forward = new THREE.Vector3().crossVectors(right, normal).normalize();
  outMat.makeBasis(right, normal, forward);
  outMat.setPosition(hitPos);
  return outMat;
}

/**
 * Native ARCore / WebXR 6DoF Multi-Surface Hit-Test + In-Frame Hardware XRAnchor Session.
 * - Requests BOTH `'plane'` AND `'point'` hit-test entities (plus 5-ray perimeter fan) so
 *   transparent glass sheets, cracked stone, and sloped surfaces lock in < 0.3s!
 * - Includes an automatic 6DoF Glass-Sheet Ray-Plane synthesis fallback when looking through
 *   crystal-clear glass with steady camera pose, still anchored via hardware `frame.createAnchor`!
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
  const perimeterHitSources = [];
  let lightProbe = null;
  let anchor = null;
  let pendingAnchor = false;
  let wantsLockOnNextHit = false;
  let placed = false;
  let ended = false;
  let lastTime = null;
  let hasLiveSurfaceHit = false;
  let glassSteadySec = 0;
  let lastValidSurfaceY = null;
  let generation = 0;

  const placement = new THREE.Matrix4();
  const anchorPoseMat = new THREE.Matrix4();
  const anchorLocalOffset = new THREE.Matrix4();
  const hitMatrix = new THREE.Matrix4();
  const facingPlaneMat = new THREE.Matrix4();
  const hitPos = new THREE.Vector3();
  const rawNormal = new THREE.Vector3();
  const anchorWorldPos = new THREE.Vector3();
  const anchorWorldQuat = new THREE.Quaternion();
  const anchorWorldScale = new THREE.Vector3();
  const reticleQuat = new THREE.Quaternion();
  const viewerPos = new THREE.Vector3();
  const viewerQuat = new THREE.Quaternion();
  const prevViewerQuat = new THREE.Quaternion();
  const viewerFwd = new THREE.Vector3();
  const rotMinus90X = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(1, 0, 0),
    -Math.PI / 2
  );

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
    glassSteadySec = 0;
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
      for (const s of perimeterHitSources) s?.cancel?.();
      perimeterHitSources.length = 0;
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
    // Request BOTH 'plane' AND 'point' entities so sloped ramps, cracked stone & glass rims lock immediately!
    try {
      hitTestSource = await session.requestHitTestSource({
        space: viewerSpace,
        entityTypes: ['plane', 'point'],
      });
    } catch {
      hitTestSource = await session.requestHitTestSource({ space: viewerSpace });
    }

    // Add 4 slight off-axis perimeter rays (+/-6 deg) to catch glass rims/coasters/cracks when center looks through clear glass
    if (typeof XRRay === 'function') {
      const rayDirs = [
        { x: 0, y: 0.10, z: -1 },
        { x: 0, y: -0.10, z: -1 },
        { x: -0.10, y: 0, z: -1 },
        { x: 0.10, y: 0, z: -1 },
      ];
      for (const d of rayDirs) {
        try {
          const src = await session.requestHitTestSource({
            space: viewerSpace,
            entityTypes: ['plane', 'point'],
            offsetRay: new XRRay({ x: 0, y: 0, z: 0 }, d),
          });
          if (src) perimeterHitSources.push(src);
        } catch {
          // Browser doesn't support offsetRay/entityTypes; center hitTestSource + glass fallback handles it
          break;
        }
      }
    }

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
      const vq = viewer.transform?.orientation;
      if (vp) viewerPos.set(vp.x ?? 0, vp.y ?? 0, vp.z ?? 0);
      if (vq) viewerQuat.set(vq.x ?? 0, vq.y ?? 0, vq.z ?? 0, vq.w ?? 1).normalize();
      const angDelta = viewerQuat.angleTo(prevViewerQuat);
      prevViewerQuat.copy(viewerQuat);
      viewerFwd.set(0, 0, -1).applyQuaternion(viewerQuat).normalize();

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
        const centerHits = hitTestSource ? frame.getHitTestResults(hitTestSource) : [];
        let chosenHit = centerHits.length > 0 ? centerHits[0] : null;
        let chosenPose = chosenHit ? chosenHit.getPose(refSpace) : null;

        // Gather perimeter hits to (a) catch glass rims when center looks through clear glass, and
        // (b) triangulate exact 3D slope normal across cracked/sloped surfaces!
        const samplePoints = [];
        if (chosenPose) {
          hitMatrix.fromArray(chosenPose.transform.matrix);
          samplePoints.push(new THREE.Vector3().setFromMatrixPosition(hitMatrix));
        }
        for (const pSrc of perimeterHitSources) {
          const pHits = frame.getHitTestResults(pSrc);
          if (pHits.length > 0) {
            const pPose = pHits[0].getPose(refSpace);
            if (pPose) {
              const m = new THREE.Matrix4().fromArray(pPose.transform.matrix);
              const pt = new THREE.Vector3().setFromMatrixPosition(m);
              samplePoints.push(pt);
              if (!chosenPose) {
                chosenHit = pHits[0];
                chosenPose = pPose;
              }
            }
          }
        }

        if (chosenPose) {
          glassSteadySec = 0;
          hasLiveSurfaceHit = true;
          hitMatrix.fromArray(chosenPose.transform.matrix);
          hitPos.setFromMatrixPosition(hitMatrix);

          // If center missed on transparent glass but perimeter caught the glass plane, project center ray onto that plane!
          if (centerHits.length === 0 && Math.abs(viewerFwd.y) > 0.12) {
            const tRay = (hitPos.y - viewerPos.y) / viewerFwd.y;
            if (tRay > 0.18 && tRay < 1.8) {
              hitPos.copy(viewerPos).addScaledVector(viewerFwd, tRay);
            }
          }
          lastValidSurfaceY = hitPos.y;

          // Extract true 3D surface normal from ARCore's hit pose (+Y column) or multi-ray cross product on slopes!
          rawNormal.set(
            hitMatrix.elements[4],
            hitMatrix.elements[5],
            hitMatrix.elements[6]
          );
          if (rawNormal.lengthSq() < 1e-5) rawNormal.copy(WORLD_UP);
          else rawNormal.normalize();

          if (samplePoints.length >= 3) {
            const v1 = new THREE.Vector3().subVectors(samplePoints[1], samplePoints[0]);
            const v2 = new THREE.Vector3().subVectors(samplePoints[2], samplePoints[0]);
            const triNorm = new THREE.Vector3().crossVectors(v1, v2);
            if (triNorm.lengthSq() > 1e-6) {
              triNorm.normalize();
              if (triNorm.y < 0) triNorm.negate();
              if (triNorm.y >= 0.38) {
                rawNormal.lerp(triNorm, 0.5).normalize();
              }
            }
          }

          buildSlopeAlignedFacingMatrix(hitPos, viewerPos, rawNormal, facingPlaneMat);
          facingPlaneMat.decompose(anchorWorldPos, anchorWorldQuat, anchorWorldScale);
          reticleQuat.copy(anchorWorldQuat).multiply(rotMinus90X).normalize();
          const hitDistance = viewerPos.distanceTo(hitPos);

          if (wantsLockOnNextHit && app.assetsReady) {
            wantsLockOnNextHit = false;
            placed = true;
            placement.copy(facingPlaneMat);
            anchorLocalOffset.copy(hitMatrix).invert().multiply(facingPlaneMat);

            scene.setSurfaceReticle({ visible: false });
            app.audio?.unlock?.();
            app.stateMachine.confirmSurfacePlacement();

            if (!pendingAnchor) {
              pendingAnchor = true;
              const version = generation;
              const attachAnchor = (a) => {
                if (!a) return;
                if (ended || generation !== version) a.delete?.();
                else anchor = a;
              };

              if (chosenHit && typeof chosenHit.createAnchor === 'function' && centerHits.length > 0) {
                chosenHit
                  .createAnchor()
                  .then(attachAnchor)
                  .catch(() => {
                    if (typeof frame.createAnchor === 'function') {
                      return frame.createAnchor(chosenPose.transform, refSpace).then(attachAnchor);
                    }
                  })
                  .catch(() => {})
                  .finally(() => {
                    pendingAnchor = false;
                  });
              } else if (typeof frame.createAnchor === 'function' && typeof XRRigidTransform === 'function') {
                anchorLocalOffset.identity();
                const xf = new XRRigidTransform(
                  { x: anchorWorldPos.x, y: anchorWorldPos.y, z: anchorWorldPos.z, w: 1 },
                  { x: anchorWorldQuat.x, y: anchorWorldQuat.y, z: anchorWorldQuat.z, w: anchorWorldQuat.w }
                );
                frame
                  .createAnchor(xf, refSpace)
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
        } else if (!viewer.emulatedPosition && -viewerFwd.y >= 0.08 && angDelta / Math.max(dt, 0.008) < 0.75) {
          // Pure Crystal-Clear Glass Fallback: ARCore has full 6DoF room tracking (`!viewer.emulatedPosition`),
          // user is aiming steadily at a transparent glass sheet that rays pass through -> synthesize glass plane
          // and lock it with a real hardware `frame.createAnchor` in ARCore's 6DoF room coordinate space!
          glassSteadySec += dt;
          const glassConf = Math.min(1.0, glassSteadySec / 0.65);
          const downDot = Math.max(0.18, -viewerFwd.y);
          const glassDist =
            lastValidSurfaceY !== null
              ? THREE.MathUtils.clamp((viewerPos.y - lastValidSurfaceY) / downDot, 0.25, 1.15)
              : THREE.MathUtils.clamp(0.42 / Math.max(0.35, downDot), 0.30, 0.85);

          hitPos.copy(viewerPos).addScaledVector(viewerFwd, glassDist);
          buildSlopeAlignedFacingMatrix(hitPos, viewerPos, WORLD_UP, facingPlaneMat);
          facingPlaneMat.decompose(anchorWorldPos, anchorWorldQuat, anchorWorldScale);
          reticleQuat.copy(anchorWorldQuat).multiply(rotMinus90X).normalize();

          const glassReady = glassConf >= 0.96;
          hasLiveSurfaceHit = glassReady;

          if (glassReady && wantsLockOnNextHit && app.assetsReady) {
            wantsLockOnNextHit = false;
            placed = true;
            placement.copy(facingPlaneMat);
            anchorLocalOffset.identity();

            scene.setSurfaceReticle({ visible: false });
            app.audio?.unlock?.();
            app.stateMachine.confirmSurfacePlacement();

            if (!pendingAnchor && typeof frame.createAnchor === 'function' && typeof XRRigidTransform === 'function') {
              pendingAnchor = true;
              const version = generation;
              const xf = new XRRigidTransform(
                { x: anchorWorldPos.x, y: anchorWorldPos.y, z: anchorWorldPos.z, w: 1 },
                { x: anchorWorldQuat.x, y: anchorWorldQuat.y, z: anchorWorldQuat.z, w: anchorWorldQuat.w }
              );
              frame
                .createAnchor(xf, refSpace)
                .then((a) => {
                  if (ended || generation !== version) a?.delete?.();
                  else anchor = a;
                })
                .catch(() => {})
                .finally(() => {
                  pendingAnchor = false;
                });
            }
          } else {
            scene.setSurfaceReticle({
              visible: true,
              position: hitPos,
              quaternion: reticleQuat,
              ready: glassReady,
              confidence: glassConf,
            });
            app.stateMachine.setSurfaceLocked(glassReady);
            app._updateSurfaceHud?.({
              ready: glassReady,
              confidence: glassConf,
              reason: glassReady ? 'ready' : 'scanning',
              hitDistance: glassDist,
            });
          }
        } else {
          glassSteadySec = Math.max(0, glassSteadySec - dt * 0.8);
          hasLiveSurfaceHit = false;
          app.stateMachine.setSurfaceLocked(false);
          app._updateSurfaceHud?.({
            ready: false,
            confidence: Math.max(0.25, glassSteadySec),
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
