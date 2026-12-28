import { describe, it, expect, vi } from 'vitest';
import * as THREE from 'three';
import { XR8SlamController } from '../src/ar/xr8SlamController.js';
import { VisualMotionTracker } from '../src/ar/visualMotionTracker.js';
import { WorldOrientationTracker } from '../src/ar/gyroTracker.js';
import {
  buildFlatFacingMatrix,
  startNativeHitTestSession,
} from '../src/ar/worldTrackedSession.js';
import { SurfaceDetector } from '../src/ar/surfaceDetector.js';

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

describe('Strict Flat-Surface Accuracy, Zero Still-Hold Float & 360° Shake/Rotation Lock', () => {
  it('freezes XR8 SLAM camera pose with 0.0000m movement under indoor ISO grain when held still, and tracks shakes 1:1', () => {
    const ctrl = new XR8SlamController();
    ctrl._updateStabilizedCameraPose(0, 0.48, 0, 0, 0, 0, 1, 0.016, 1000);
    const initialPos = ctrl.cameraPosition.clone();
    const initialQuat = ctrl.cameraQuaternion.clone();

    // Simulate 20 frames of indoor camera ISO grain (+-0.6mm position noise & +-0.04 deg rotation noise)
    for (let i = 1; i <= 20; i++) {
      const s = i % 2 === 0 ? 1 : -1;
      const noisyQ = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(s * 0.0005, -s * 0.0005, 0)
      );
      ctrl._updateStabilizedCameraPose(
        s * 0.0006,
        0.48 + s * 0.0004,
        -s * 0.0005,
        noisyQ.x,
        noisyQ.y,
        noisyQ.z,
        noisyQ.w,
        0.016,
        1000 + i * 16
      );
    }
    // Must not move a fraction of a millimeter when held still!
    expect(ctrl.cameraPosition.distanceTo(initialPos)).toBe(0);
    expect(ctrl.cameraQuaternion.angleTo(initialQuat)).toBe(0);

    // Real shake / fast rotation (> 6mm / > 0.5 deg) tracks 1:1 with zero lag!
    const fastQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.25, 0.4, 0.15, 'YXZ'));
    ctrl._updateStabilizedCameraPose(0.08, 0.51, -0.04, fastQ.x, fastQ.y, fastQ.z, fastQ.w, 0.016, 1400);
    expect(ctrl.cameraPosition.distanceTo(new THREE.Vector3(0.08, 0.51, -0.04))).toBeLessThan(1e-6);
    expect(ctrl.cameraQuaternion.angleTo(fastQ)).toBeLessThan(1e-6);
  });

  it('integrates hardware MEMS gyroscope rotationRate in any 3D direction with zero still-hold drift', () => {
    const gyro = new WorldOrientationTracker();
    gyro.feedOrientation(0, 50, 0, 0, 100);
    const startQuat = gyro.getCameraQuaternion(new THREE.Quaternion(), 100).clone();

    // Sub-threshold MEMS bias (< 0.8 deg/s) while holding phone still -> 0.0000 deg drift!
    for (let i = 1; i <= 20; i++) {
      gyro.feedGyroscopeRate(0.3, -0.25, 0.2, 100 + i * 16);
    }
    expect(gyro.getCameraQuaternion(new THREE.Quaternion(), 420).angleTo(startQuat)).toBe(0);

    // Active 3D diagonal rotation (pitch + yaw + roll simultaneously) tracks smoothly with zero gimbal lock
    for (let i = 1; i <= 15; i++) {
      gyro.feedGyroscopeRate(45, -60, 30, 420 + i * 16);
    }
    const rotatedQuat = gyro.getCameraQuaternion(new THREE.Quaternion(), 660);
    expect(THREE.MathUtils.radToDeg(rotatedQuat.angleTo(startQuat))).toBeGreaterThan(12);
  });

  it('prevents 360° camera rotation in any direction from leaking into fake sideways translation drift', () => {
    const vio = new VisualMotionTracker();
    const pFixed = new THREE.Vector3(0, 0, 0);
    const q0 = new THREE.Quaternion();
    vio.captureAnchorKeyframe(q0);
    vio.trackLumaFrame(renderSyntheticLumaScene(pFixed, q0), {
      w: 90,
      h: 160,
      fovDeg: 62,
      cameraWorldQuat: q0,
      hasGyro: true,
      sceneDepthMeters: 0.4,
      nowMs: 1000,
    });

    // Rotate camera rapidly across yaw, pitch, and roll while standing at the exact same spot (0,0,0)
    for (let i = 1; i <= 12; i++) {
      const qRot = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(Math.sin(i * 0.4) * 0.25, i * 0.05, Math.cos(i * 0.3) * 0.15, 'YXZ')
      );
      // Even with simulated 1-frame video lag (rendering slightly earlier angle), translation stays locked at 0!
      const qLaggedVideo = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(Math.sin((i - 0.5) * 0.4) * 0.25, (i - 0.5) * 0.05, 0, 'YXZ')
      );
      const res = vio.trackLumaFrame(renderSyntheticLumaScene(pFixed, qLaggedVideo), {
        w: 90,
        h: 160,
        fovDeg: 62,
        cameraWorldQuat: qRot,
        hasGyro: true,
        sceneDepthMeters: 0.4,
        nowMs: 1000 + i * 33,
      });
      expect(res.cameraWorldPos.length()).toBe(0);
    }
  });

  it('strictly rejects tilted/non-flat surfaces in SurfaceDetector and XR8 while locking flat horizontal planes', () => {
    const det = new SurfaceDetector();
    const qShallow = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.1, 0, 0, 'YXZ'));
    const rejected = det.analyze(null, { cameraWorldQuat: qShallow, hasGyro: true, downDot: 0.10 }, 100);
    expect(rejected.ready).toBe(false);
    expect(rejected.reason).toBe('tilt');

    const removeSpy = vi.fn();
    const hitTestSpy = vi.fn(() => [
      { type: 'DETECTED_SURFACE', position: { x: 0.02, y: 0.0, z: -0.52 }, distance: 0.52 },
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
      ctrl.cameraQuaternion.setFromEuler(new THREE.Euler(-0.7, 0, 0, 'YXZ'));

      let latestSurf = null;
      ctrl.callbacks.onSurfaceUpdate = (s) => {
        latestSurf = s;
      };

      ctrl.setStage('surface');
      expect(removeSpy).toHaveBeenCalledWith('camerapixelarray');

      ctrl._processSurfaceHitTest(window.XR8, 0.033);
      expect(hitTestSpy).toHaveBeenCalledWith(0.5, 0.5, ['DETECTED_SURFACE', 'ESTIMATED_SURFACE']);
      expect(latestSurf.pose.position.y).toBeCloseTo(0.0, 5);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects non-horizontal WebXR planes, converges flat plane height, and deadbands micro-chatter when held still', async () => {
    const session = new EventTarget();
    session.end = async () => session.dispatchEvent(new Event('end'));
    session.requestReferenceSpace = async () => ({});
    session.requestHitTestSource = async () => ({ cancel: vi.fn() });

    const anchorSpace = {};
    const mockAnchor = { anchorSpace, delete: vi.fn() };
    // 45-degree sloped/wall plane -> must be REJECTED!
    const slopedMatrix = new THREE.Matrix4()
      .makeRotationZ(Math.PI / 4)
      .setPosition(0, -0.2, -0.5)
      .toArray();
    // Level horizontal flat plane (normal = +Y) -> must LOCK after 4 steady frames!
    const flatMatrix = new THREE.Matrix4().makeTranslation(0.1, -0.35, -0.65).toArray();
    // Tiny 0.5mm polygon boundary chatter when held still -> must be DEADBANDED to 0 movement!
    const tinyChatterMatrix = new THREE.Matrix4().makeTranslation(0.1004, -0.3503, -0.6502).toArray();
    // Real 12mm loop-closure correction after heavy shake -> must update!
    const loopClosureMatrix = new THREE.Matrix4().makeTranslation(0.112, -0.35, -0.65).toArray();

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
          syncLightToAnchor: vi.fn(),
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

      // 1. Sloped 45-deg surface is strictly rejected
      const slopedHit = { getPose: () => ({ transform: { matrix: slopedMatrix } }) };
      loopFn(16, {
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0, y: 0, z: 0 } } }),
        getHitTestResults: () => [slopedHit],
      });
      expect(app.stateMachine.setSurfaceLocked).toHaveBeenLastCalledWith(false);
      expect(app.worldSession.confirmPlacement()).toBe(false);

      // 2. Level horizontal plane converges over 4 frames -> locks cleanly
      const flatHit = {
        getPose: () => ({ transform: { matrix: flatMatrix } }),
        createAnchor: async () => mockAnchor,
      };
      const flatFrame = {
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0, y: 0, z: 0 } } }),
        getHitTestResults: () => [flatHit],
        getPose: () => ({ emulatedPosition: false, transform: { matrix: flatMatrix } }),
      };
      for (let f = 1; f <= 4; f++) {
        loopFn(16 + f * 16, flatFrame);
      }
      expect(app.stateMachine.setSurfaceLocked).toHaveBeenLastCalledWith(true);
      expect(app.worldSession.confirmPlacement()).toBe(true);
      loopFn(100, flatFrame);
      await Promise.resolve();

      const matrixAtSpawn = root.matrix.clone();

      // 3. Holding still with 0.5mm ARCore boundary chatter -> 0.000000m movement!
      loopFn(116, {
        trackedAnchors: new Set([mockAnchor]),
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0, y: 0, z: 0 } } }),
        getHitTestResults: () => [],
        getPose: (s) => (s === anchorSpace ? { emulatedPosition: false, transform: { matrix: tinyChatterMatrix } } : null),
      });
      expect(root.matrix.equals(matrixAtSpawn)).toBe(true);

      // 4. Real 12mm loop-closure correction after heavy shake -> smoothly applies horizontal correction
      loopFn(132, {
        trackedAnchors: new Set([mockAnchor]),
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0.4, y: 0.2, z: -0.1 } } }),
        getHitTestResults: () => [],
        getPose: (s) => (s === anchorSpace ? { emulatedPosition: false, transform: { matrix: loopClosureMatrix } } : null),
      });
      expect(root.matrix.elements[12]).toBeGreaterThan(0.101);

      const flatCheck = buildFlatFacingMatrix(new THREE.Vector3(0, -0.35, -0.65), new THREE.Vector3(0, 0, 0));
      expect(flatCheck.elements[5]).toBeCloseTo(1.0, 6); // +Y normal is strictly 1.0 vertical!

      await session.end();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
