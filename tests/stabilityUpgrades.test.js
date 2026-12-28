import { describe, it, expect, vi } from 'vitest';
import * as THREE from 'three';
import { XR8SlamController } from '../src/ar/xr8SlamController.js';
import { VisualMotionTracker } from '../src/ar/visualMotionTracker.js';
import { WorldOrientationTracker } from '../src/ar/gyroTracker.js';
import {
  buildSlopeAlignedFacingMatrix,
  startNativeHitTestSession,
} from '../src/ar/worldTrackedSession.js';
import {
  SurfaceDetector,
  computeHorizontalSurfacePose,
} from '../src/ar/surfaceDetector.js';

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

describe('World-Mapping Stability & Immutable Coordinate Lock', () => {
  it('damps accelerometer fake-tilt thrashing during high-speed oscillatory linear shakes', () => {
    const gyro = new WorldOrientationTracker();
    // Simulate rapid +-8 deg accelerometer shake spikes at 60Hz (>16 rad/s)
    for (let i = 0; i < 12; i++) {
      const yaw = (i % 2 === 0 ? 1 : -1) * 8.0;
      gyro.feedOrientation(yaw, 50, 0, 0, i * 16.6);
    }
    expect(gyro.isShaking()).toBe(true);
    const camQ = gyro.getCameraQuaternion(new THREE.Quaternion(), 12 * 16.6);
    // Forward overshoot lead must stay strictly zero during shaking
    expect(camQ.angleTo(gyro.smoothedQuat)).toBeLessThan(1e-5);
  });

  it('preserves sharp pre-shake reference across violent shake frames and recovers smoothly without jumping', () => {
    const vio = new VisualMotionTracker();
    const qCam = new THREE.Quaternion();
    const p0 = new THREE.Vector3(0, 0, 0);
    const pAfterShake = new THREE.Vector3(0.035, -0.015, 0);

    const frameStart = renderSyntheticLumaScene(p0, qCam);
    const blurredShakeFrame = new Uint8Array(90 * 160).fill(125);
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

    let postShakeRes = null;
    for (let k = 1; k <= 4; k++) {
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
    expect(postShakeRes.cameraWorldPos.x).toBeGreaterThan(0.018);
    expect(postShakeRes.cameraWorldPos.y).toBeLessThan(-0.006);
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

  it('detaches XR8 CameraPixelArray after QR stage and hit-tests strictly plane surfaces (no noisy FEATURE_POINT)', () => {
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
      expect(ctrl._pixelModuleAttached).toBe(false);

      ctrl._processSurfaceHitTest(window.XR8, 0.033);
      expect(hitTestSpy).toHaveBeenCalledWith(0.5, 0.5, ['DETECTED_SURFACE', 'ESTIMATED_SURFACE']);
      expect(latestSurf.pose.position.y).toBeCloseTo(0.0, 5);
      expect(latestSurf.pose.position.z).toBeCloseTo(-0.52, 5);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('locks onto transparent/specular glass sheets without false edge or uneven rejections', () => {
    const det = new SurfaceDetector();
    const w = 64;
    const mkGlassFrame = (glareShift = 0) => {
      const buf = new Uint8Array(w * w);
      for (let y = 0; y < w; y++) {
        for (let x = 0; x < w; x++) {
          // Smooth low-contrast glass sheet over dim room (~52 luma) + bright window specular highlight in top-left quadrant
          let v = 52 + Math.sin(x * 0.08) * 1.5;
          const gx = x - (16 + glareShift);
          const gy = y - 16;
          if (gx * gx + gy * gy < 95) {
            v = 235;
          }
          buf[y * w + x] = Math.round(v);
        }
      }
      return buf;
    };

    const qShallow = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.18, 0, 0, 'YXZ'));
    let res = null;
    for (let i = 0; i < 11; i++) {
      res = det.analyzeLumaBuffer(
        mkGlassFrame(i % 2),
        { cameraWorldQuat: qShallow, hasGyro: true, downDot: 0.16 },
        65
      );
    }
    expect(res.ready).toBe(true);
    expect(res.reason).toBe('ready');
  });

  it('locks onto high-contrast cracked surfaces without aperture-slip or false edge rejection', () => {
    const det = new SurfaceDetector();
    const w = 64;
    const mkCrackedFrame = (dx = 0, dy = 0) => {
      const buf = new Uint8Array(w * w);
      for (let y = 0; y < w; y++) {
        for (let x = 0; x < w; x++) {
          const sx = x - dx;
          const sy = y - dy;
          // Natural stone slab (~172 luma) cut by sharp dark branching cracks (~24 luma)
          let v = 172 + Math.sin(sx * 0.35) * Math.cos(sy * 0.39) * 8;
          if (Math.abs(sx - 22 - sy * 0.25) < 1.4 || Math.abs(sy - 38 + sx * 0.18) < 1.3) {
            v = 24;
          }
          buf[y * w + x] = Math.max(0, Math.min(255, Math.round(v)));
        }
      }
      return buf;
    };

    const qDown = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.65, 0, 0, 'YXZ'));
    let res = null;
    for (let i = 0; i < 10; i++) {
      res = det.analyzeLumaBuffer(
        mkCrackedFrame(i % 2, 0),
        { cameraWorldQuat: qDown, hasGyro: true, downDot: 0.6 },
        65
      );
    }
    expect(res.ready).toBe(true);
    expect(res.reason).toBe('ready');
  });

  it('locks onto sloped/inclined surfaces with affine foreshortening and aligns book normal flush to the slope', () => {
    const det = new SurfaceDetector();
    const w = 64;
    // Continuous 30-deg sloped plane: smooth linear velocity gradient across rows (unlike a 2-depth step cliff!)
    const mkSlopedFrame = (step = 0) => {
      const buf = new Uint8Array(w * w);
      for (let y = 0; y < w; y++) {
        const linearSlopeShift = step * (1.0 + (y - 32) * 0.06);
        for (let x = 0; x < w; x++) {
          const sx = x - linearSlopeShift;
          const v = 135 + 50 * Math.sin(sx * 0.42) * Math.cos(y * 0.42);
          buf[y * w + x] = Math.max(0, Math.min(255, Math.round(v)));
        }
      }
      return buf;
    };

    const qSlopeAim = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.08, 0, 0, 'YXZ'));
    let res = det.analyzeLumaBuffer(
      mkSlopedFrame(0),
      { cameraWorldQuat: qSlopeAim, hasGyro: true, downDot: 0.08 },
      65
    );
    res = det.analyzeLumaBuffer(
      mkSlopedFrame(1),
      { cameraWorldQuat: qSlopeAim, hasGyro: true, downDot: 0.08 },
      65
    );
    expect(res.reason).not.toBe('uneven');
    expect(res.reason).not.toBe('tilt');
    expect(res.planarDispersion).toBeLessThan(1.5);

    for (let i = 0; i < 10; i++) {
      res = det.analyzeLumaBuffer(
        mkSlopedFrame(1),
        { cameraWorldQuat: qSlopeAim, hasGyro: true, downDot: 0.08 },
        65
      );
    }
    expect(res.ready).toBe(true);

    // Verify 30-deg sloped normal tilts BOTH WebXR placement matrix and VIO surface pose flush onto the slope!
    const slopeNormal = new THREE.Vector3(0, Math.cos(Math.PI / 6), Math.sin(Math.PI / 6)).normalize();
    const hitPos = new THREE.Vector3(0, -0.2, -0.55);
    const viewerPos = new THREE.Vector3(0, 0, 0);

    const xrMat = buildSlopeAlignedFacingMatrix(hitPos, viewerPos, slopeNormal);
    const xrUpAxis = new THREE.Vector3(xrMat.elements[4], xrMat.elements[5], xrMat.elements[6]);
    expect(xrUpAxis.angleTo(slopeNormal)).toBeLessThan(1e-4);

    const vioPose = computeHorizontalSurfacePose(
      qSlopeAim,
      { hitDistanceMeters: 0.5, surfaceNormal: slopeNormal },
      true
    );
    const bookNormalWorld = new THREE.Vector3(0, 0, 1).applyQuaternion(vioPose.quaternion);
    expect(bookNormalWorld.angleTo(slopeNormal)).toBeLessThan(1e-4);
  });

  it('creates WebXR hardware XRAnchor strictly INSIDE the active XRFrame and locks world coordinates across shakes', async () => {
    const session = new EventTarget();
    session.end = async () => session.dispatchEvent(new Event('end'));
    session.requestReferenceSpace = async () => ({});
    session.requestHitTestSource = async () => ({ cancel: vi.fn() });

    const anchorSpace = {};
    let createdInsideFrame = false;
    let inActiveFrame = false;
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

      const hitResult = {
        getPose: () => ({ transform: { matrix: initialMatrix } }),
        createAnchor: async () => {
          createdInsideFrame = inActiveFrame;
          return mockAnchor;
        },
      };
      const frame1 = {
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0, y: 0, z: 0 } } }),
        getHitTestResults: () => [hitResult],
        getPose: () => ({ emulatedPosition: false, transform: { matrix: initialMatrix } }),
      };

      inActiveFrame = true;
      loopFn(16, frame1);
      inActiveFrame = false;

      // User taps outside XRFrame -> queues lock request without throwing InvalidStateError
      const queued = app.worldSession.confirmPlacement();
      expect(queued).toBe(true);
      expect(createdInsideFrame).toBe(false);

      // Next active XRFrame executes hit.createAnchor() synchronously inside the frame!
      inActiveFrame = true;
      loopFn(32, frame1);
      inActiveFrame = false;
      expect(createdInsideFrame).toBe(true);
      await Promise.resolve();

      // Violent camera shake + SLAM loop-closure refines anchorSpace by +2mm
      const frame2 = {
        trackedAnchors: new Set([mockAnchor]),
        getViewerPose: () => ({ emulatedPosition: false, transform: { position: { x: 0.5, y: 0.3, z: -0.2 } } }),
        getHitTestResults: () => [],
        getPose: (space) =>
          space === anchorSpace
            ? { emulatedPosition: false, transform: { matrix: driftCorrectedMatrix } }
            : null,
      };
      inActiveFrame = true;
      loopFn(48, frame2);
      inActiveFrame = false;

      expect(root.matrix.elements[12]).toBeCloseTo(0.102, 5);
      expect(root.matrix.elements[13]).toBeCloseTo(-0.348, 5);
      expect(root.matrix.elements[14]).toBeCloseTo(-0.651, 5);

      await session.end();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
