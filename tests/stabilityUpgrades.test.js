import { describe, it, expect, vi } from 'vitest';
import * as THREE from 'three';
import { XR8SlamController } from '../src/ar/xr8SlamController.js';
import { VisualMotionTracker } from '../src/ar/visualMotionTracker.js';
import { WorldOrientationTracker } from '../src/ar/gyroTracker.js';
import { startNativeHitTestSession } from '../src/ar/worldTrackedSession.js';

function renderSyntheticLumaScene(camPos, camQuat, w = 90, h = 160, fovDeg = 62) {
  const buf = new Uint8Array(w * h);
  buf.fill(90);

  const cam = new THREE.PerspectiveCamera(fovDeg, w / h, 0.02, 10);
  cam.position.copy(camPos);
  cam.quaternion.copy(camQuat);
  cam.updateMatrixWorld();

  const blobs = [];
  for (let gx = -5; gx <= 5; gx++) {
    for (let gy = -6; gy <= 6; gy++) {
      // Slightly jittered natural tabletop texture so large shifts never hit periodic checkerboard aliasing
      const jx = Math.sin(gx * 12.9898 + gy * 78.233) * 0.018;
      const jy = Math.cos(gx * 39.346 + gy * 11.135) * 0.018;
      const p3 = new THREE.Vector3(gx * 0.08 + jx, gy * 0.08 + jy, -0.4);
      const ndc = p3.clone().project(cam);
      if (ndc.z < 1 && Math.abs(ndc.x) < 1.15 && Math.abs(ndc.y) < 1.15) {
        blobs.push({
          ux: (ndc.x * 0.5 + 0.5) * w,
          vy: (-ndc.y * 0.5 + 0.5) * h,
          amp: ((gx + gy) & 1) === 0 ? 130 : -75,
        });
      }
    }
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let val = 100;
      for (let i = 0; i < blobs.length; i++) {
        const b = blobs[i];
        const dx = x - b.ux;
        const dy = y - b.vy;
        const d2 = dx * dx + dy * dy;
        if (d2 < 18) {
          val += b.amp * Math.exp(-d2 * 0.32);
        }
      }
      buf[y * w + x] = Math.max(0, Math.min(255, Math.round(val)));
    }
  }
  return buf;
}

describe('World-Mapping Stability & Zero-Lag Upgrades', () => {
  it('keeps camera quaternion phase-locked during real oscillatory phone shakes (< 2.5 deg lag)', () => {
    const gyro = new WorldOrientationTracker();
    // Simulate rapid +-8 deg phone shaking at 60Hz
    for (let i = 0; i < 12; i++) {
      const yaw = (i % 2 === 0 ? 1 : -1) * 8.0;
      gyro.feedOrientation(yaw, 50, 0, 0, i * 16.6);
    }
    expect(gyro.isShaking()).toBe(true);
    const camQ = gyro.getCameraQuaternion(new THREE.Quaternion(), 12 * 16.6);
    const phaseLagDeg = THREE.MathUtils.radToDeg(camQ.angleTo(gyro.rawQuat));
    // Must stay tightly phase-locked (< 2.5 deg) so the 3D model never whips across the video feed
    expect(phaseLagDeg).toBeLessThan(2.5);
  });

  it('preserves sharp pre-shake reference across violent shake frames and recovers net translation cleanly', () => {
    const vio = new VisualMotionTracker();
    const qCam = new THREE.Quaternion();
    const p0 = new THREE.Vector3(0, 0, 0);
    const pAfterShake = new THREE.Vector3(0.04, -0.02, 0);

    const frameStart = renderSyntheticLumaScene(p0, qCam);
    const blurredShakeFrame = new Uint8Array(90 * 160).fill(125); // completely motion-blurred frame!
    const frameCalmAfter = renderSyntheticLumaScene(pAfterShake, qCam);

    vio.captureAnchorKeyframe(qCam);
    vio.trackLumaFrame(frameStart, {
      w: 90,
      h: 160,
      fovDeg: 62,
      cameraWorldQuat: qCam,
      hasGyro: true,
      sceneDepthMeters: 0.4,
      isShaking: false,
      nowMs: 1000,
    });

    // Feed 5 completely motion-blurred shake frames -> must NOT overwrite sharp prevLuma!
    for (let s = 1; s <= 5; s++) {
      const shakeRes = vio.trackLumaFrame(blurredShakeFrame, {
        w: 90,
        h: 160,
        fovDeg: 62,
        cameraWorldQuat: qCam,
        hasGyro: true,
        sceneDepthMeters: 0.4,
        isShaking: true,
        nowMs: 1000 + s * 20,
      });
      expect(shakeRes.cameraWorldPos.length()).toBeLessThan(0.002);
    }

    // First calm frame after shake recovers exact net translation (+0.04m X, -0.02m Y) from preserved pre-shake reference!
    let postShakeRes = null;
    for (let k = 1; k <= 3; k++) {
      postShakeRes = vio.trackLumaFrame(frameCalmAfter, {
        w: 90,
        h: 160,
        fovDeg: 62,
        cameraWorldQuat: qCam,
        hasGyro: true,
        sceneDepthMeters: 0.4,
        isShaking: false,
        nowMs: 1120 + k * 33,
      });
    }
    expect(postShakeRes.cameraWorldPos.x).toBeGreaterThan(0.025);
    expect(postShakeRes.cameraWorldPos.y).toBeLessThan(-0.01);
  });

  it('builds a multi-keyframe local map as the user explores viewpoints around the anchor', () => {
    const vio = new VisualMotionTracker();
    const q0 = new THREE.Quaternion();
    vio.captureAnchorKeyframe(q0);

    const f0 = renderSyntheticLumaScene(new THREE.Vector3(0, 0, 0), q0);
    vio.trackLumaFrame(f0, {
      w: 90,
      h: 160,
      fovDeg: 62,
      cameraWorldQuat: q0,
      hasGyro: true,
      sceneDepthMeters: 0.4,
      nowMs: 1000,
    });
    expect(vio.keyframes.length).toBe(1);

    // Smoothly pan > 12 deg to a new steady viewpoint -> inserts a second local keyframe
    let t = 1000;
    for (let step = 1; step <= 12; step++) {
      t += 33;
      const qStep = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(0, step * 0.02, 0, 'YXZ')
      );
      const frame = renderSyntheticLumaScene(new THREE.Vector3(step * 0.012, 0, 0), qStep);
      vio.trackLumaFrame(frame, {
        w: 90,
        h: 160,
        fovDeg: 62,
        cameraWorldQuat: qStep,
        hasGyro: true,
        sceneDepthMeters: 0.4,
        nowMs: t,
      });
    }
    expect(vio.keyframes.length).toBeGreaterThanOrEqual(2);
  });

  it('detaches XR8 CameraPixelArray after QR stage and refines placed anchor onto nearby SLAM plane', () => {
    const removeSpy = vi.fn();
    const hitTestSpy = vi.fn(() => [
      { type: 'DETECTED_SURFACE', position: { x: 0.02, y: 0.015, z: -0.62 }, distance: 0.62 },
    ]);
    vi.stubGlobal('window', {
      XR8: {
        removeCameraPipelineModule: removeSpy,
        XrController: { hitTest: hitTestSpy },
      },
      innerWidth: 390,
      innerHeight: 844,
    });

    try {
      const ctrl = new XR8SlamController();
      ctrl._pixelModuleAttached = true;
      ctrl.running = true;
      ctrl.trackingStatus = 'NORMAL';
      const cam = new THREE.PerspectiveCamera(62, 390 / 844, 0.01, 25);
      cam.position.set(0, 0.45, 0);
      cam.lookAt(0, 0, -0.62);
      cam.updateMatrixWorld();
      ctrl.arScene = { camera: cam };

      // Switching from 'qr' -> 'surface' detaches GPU readPixels module immediately
      ctrl.setStage('surface');
      expect(removeSpy).toHaveBeenCalledWith('camerapixelarray');
      expect(ctrl._pixelModuleAttached).toBe(false);

      // Continuous nearby SLAM feature plane refinement settles anchor Y toward detected surface (0.015m)
      ctrl.setStage('placed');
      const worldAnchor = {
        position: new THREE.Vector3(0, 0.04, -0.62),
        quaternion: new THREE.Quaternion(),
      };
      ctrl.refinePlacedAnchor(worldAnchor, 2000);
      expect(hitTestSpy).toHaveBeenCalled();
      expect(worldAnchor.position.y).toBeLessThan(0.04);
      expect(worldAnchor.position.y).toBeGreaterThan(0.014);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('locks native WebXR Hit-Test placement to hardware XRAnchor across camera shakes', async () => {
    const session = new EventTarget();
    session.end = async () => session.dispatchEvent(new Event('end'));
    session.requestReferenceSpace = async () => ({});
    session.requestHitTestSource = async () => ({ cancel: vi.fn() });

    const anchorSpace = {};
    const mockAnchor = { anchorSpace, delete: vi.fn() };
    const initialMatrix = new THREE.Matrix4().makeTranslation(0.1, -0.35, -0.65).toArray();
    const driftCorrectedMatrix = new THREE.Matrix4().makeTranslation(0.102, -0.348, -0.651).toArray();

    vi.stubGlobal('navigator', {
      xr: { requestSession: async () => session },
    });

    try {
      let loopFn = null;
      const root = new THREE.Group();
      const renderer = {
        xr: { setReferenceSpaceType() {}, async setSession() {}, getReferenceSpace: () => ({}) },
        setAnimationLoop: (fn) => {
          loopFn = fn;
        },
        render: vi.fn(),
      };
      const el = { classList: { add() {}, remove() {} } };
      const app = {
        assetsReady: true,
        config: { animations: { coupleRotateDegPerSec: 20 } },
        arScene: {
          qrAnchorGroup: root,
          renderer,
          scene: new THREE.Scene(),
          camera: new THREE.PerspectiveCamera(),
          setSurfaceReticle: vi.fn(),
          adaptNaturalLighting: vi.fn(),
          update: vi.fn(),
        },
        stateMachine: {
          onCameraReady: vi.fn(),
          enterSurfaceScan: vi.fn(),
          setSurfaceLocked: vi.fn(),
          confirmSurfacePlacement: vi.fn(),
          update: () => ({}),
        },
        permScreenEl: el,
        scanOverlayEl: el,
        surfaceOverlayEl: el,
        videoEl: el,
        xr8FeedCanvasEl: el,
        btnStartEl: {},
      };

      await startNativeHitTestSession(app);

      // Frame 1: Hit-test detects surface & user confirms placement -> creates hardware XRAnchor
      const hitResult = {
        getPose: () => ({ transform: { matrix: initialMatrix } }),
        createAnchor: async () => mockAnchor,
      };
      const frame1 = {
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0, y: 0, z: 0 } } }),
        getHitTestResults: () => [hitResult],
        getPose: () => ({ emulatedPosition: false, transform: { matrix: initialMatrix } }),
      };
      loopFn(16, frame1);
      expect(app.stateMachine.setSurfaceLocked).toHaveBeenCalledWith(true);

      const confirmed = app.worldSession.confirmPlacement();
      expect(confirmed).toBe(true);
      await Promise.resolve(); // flush createAnchor promise

      // Frame 2: Violent camera shake + SLAM loop-closure refines anchorSpace by +2mm
      const frame2 = {
        trackedAnchors: new Set([mockAnchor]),
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0.4, y: 0.2, z: -0.1 } } }),
        getHitTestResults: () => [],
        getPose: (space) =>
          space === anchorSpace
            ? { emulatedPosition: false, transform: { matrix: driftCorrectedMatrix } }
            : null,
      };
      loopFn(32, frame2);

      // Root anchor tracks hardware XRAnchor drift-corrected world coordinate
      expect(root.matrix.elements[12]).toBeCloseTo(0.102, 5);
      expect(root.matrix.elements[13]).toBeCloseTo(-0.348, 5);
      expect(root.matrix.elements[14]).toBeCloseTo(-0.651, 5);

      await session.end();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
