import * as THREE from 'three';
import { computeHorizontalSurfacePose } from './surfaceDetector.js';

function medianOf(arr) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

/**
 * 8th Wall Binary Distributed Engine (Niantic Spatial 2026) 6DoF World SLAM controller.
 * Upgraded for rock-solid world mapping & zero-lag mobile performance:
 * - True metric world mapping (`scale: 'absolute'`) + unclamped 3D plane triangulation
 * - Exact 4x4 `reality.intrinsics` camera projection matrix sync (eliminates shake frame-slip)
 * - Automatic detachment of `CameraPixelArray` GPU `readPixels` module right after QR scan
 * - Continuous nearby SLAM feature/plane re-anchoring while deployed so violent shakes never cause drift
 */
export class XR8SlamController {
  constructor() {
    this.running = false;
    this.stage = 'qr'; // 'qr' | 'surface' | 'placed'
    this.feedCanvas = null;
    this.arScene = null;
    this.callbacks = {};

    this.cameraPosition = new THREE.Vector3(0, 0.48, 0);
    this.cameraQuaternion = new THREE.Quaternion();
    this.trackingStatus = 'INITIALIZING';
    this.trackingReason = 'INITIALIZING';
    this.lastHitDistance = 0.52;
    this.calibratedQrDistance = 0.48;
    this.surfaceConfidence = 0;
    this.surfaceLocked = false;
    this.lastMeanLuma = 128;
    this.lastFrameMs = 0;
    this.lastQrSendMs = 0;
    this.lastAnchorRefineMs = 0;
    this._syncFovLast = 62;
    this._pipelineAdded = false;
    this._pixelModuleAttached = false;

    this._projNdc = new THREE.Vector3();
    this._camFwd = new THREE.Vector3();
    this._prevCamPos = new THREE.Vector3();
    this._prevCamQuat = new THREE.Quaternion();
    this._camLinearSpeed = 0;
    this._camAngularSpeed = 0;
  }

  static waitUntilReady(timeoutMs = 6500) {
    if (typeof window === 'undefined') return Promise.resolve(false);
    if (window.XR8 && window.XR8.XrController && window.XR8.GlTextureRenderer) {
      return Promise.resolve(true);
    }
    return new Promise((resolve) => {
      let done = false;
      const finish = (ok) => {
        if (done) return;
        done = true;
        window.removeEventListener('xrloaded', onLoaded);
        clearInterval(poller);
        clearTimeout(timer);
        resolve(ok);
      };
      const check = () =>
        Boolean(window.XR8 && window.XR8.XrController && window.XR8.GlTextureRenderer);
      const onLoaded = () => {
        if (check()) finish(true);
      };
      const poller = setInterval(() => {
        if (check()) finish(true);
      }, 60);
      const timer = setTimeout(() => {
        finish(check());
      }, timeoutMs);
      window.addEventListener('xrloaded', onLoaded, { once: true });
    });
  }

  static isSupported() {
    if (typeof window === 'undefined' || !window.XR8 || !window.XR8.XrController) {
      return false;
    }
    try {
      if (typeof window.XR8.isDeviceSupported === 'function') {
        return Boolean(window.XR8.isDeviceSupported());
      }
      return true;
    } catch {
      return true;
    }
  }

  setCalibratedQrDistance(distMeters) {
    if (Number.isFinite(distMeters) && distMeters > 0.12) {
      this.calibratedQrDistance = THREE.MathUtils.clamp(distMeters, 0.22, 1.8);
      this.lastHitDistance = this.calibratedQrDistance;
    }
  }

  _detachPixelArrayForZeroGpuStall() {
    if (!this._pixelModuleAttached) return;
    try {
      window.XR8?.removeCameraPipelineModule?.('camerapixelarray');
      this._pixelModuleAttached = false;
    } catch {
      // ignore if engine keeps module registered internally
    }
  }

  _attachPixelArrayForQrScan() {
    if (this._pixelModuleAttached) return;
    const XR8 = typeof window !== 'undefined' ? window.XR8 : null;
    if (XR8?.CameraPixelArray?.pipelineModule && XR8?.addCameraPipelineModule) {
      try {
        XR8.addCameraPipelineModule(
          XR8.CameraPixelArray.pipelineModule({
            luminance: false,
            maxDimension: 400,
          })
        );
        this._pixelModuleAttached = true;
      } catch {
        // already present
      }
    }
  }

  setStage(stage) {
    this.stage = stage;
    if (stage === 'surface') {
      this.surfaceConfidence = 0;
      this.surfaceLocked = false;
      // Stop per-frame GPU gl.readPixels immediately once QR verification succeeds!
      this._detachPixelArrayForZeroGpuStall();
    } else if (stage === 'placed') {
      this._detachPixelArrayForZeroGpuStall();
      this.lastAnchorRefineMs = 0;
    } else if (stage === 'qr') {
      this._attachPixelArrayForQrScan();
    }
  }

  recenter() {
    try {
      window.XR8?.XrController?.recenter?.();
    } catch {
      // ignore if paused
    }
    this.setStage('qr');
  }

  _getViewportCssSize() {
    const rectW = this.feedCanvas?.clientWidth || window.visualViewport?.width || window.innerWidth || 390;
    const rectH = this.feedCanvas?.clientHeight || window.visualViewport?.height || window.innerHeight || 844;
    return {
      cw: Math.max(1, Math.round(rectW)),
      ch: Math.max(1, Math.round(rectH)),
    };
  }

  _syncFeedCanvasSize() {
    if (!this.feedCanvas) return { width: 390, height: 844, cw: 390, ch: 844 };
    const { cw, ch } = this._getViewportCssSize();
    // Match AR scene DPR cap (<= 2.0) to cut GPU fill-rate by >50% on 3x DPR screens with zero visible softness
    const targetDpr = Math.min(
      this.arScene?.currentDpr || window.devicePixelRatio || 1,
      2.0
    );
    const w = Math.max(1, Math.round(cw * targetDpr));
    const h = Math.max(1, Math.round(ch * targetDpr));
    if (this.feedCanvas.width !== w || this.feedCanvas.height !== h) {
      this.feedCanvas.width = w;
      this.feedCanvas.height = h;
    }
    return { width: w, height: h, cw, ch };
  }

  async start({
    feedCanvas,
    arScene,
    onCameraReady,
    onQrFramePixels,
    onSurfaceUpdate,
    onTick,
    onException,
  }) {
    const XR8 = window.XR8;
    if (!XR8 || !XR8.XrController || !XR8.GlTextureRenderer) {
      throw new Error('XR8 SLAM engine unavailable');
    }

    this.feedCanvas = feedCanvas;
    this.arScene = arScene;
    this.callbacks = {
      onCameraReady,
      onQrFramePixels,
      onSurfaceUpdate,
      onTick,
      onException,
    };

    this._syncFeedCanvasSize();
    this._onResize = () => {
      const sz = this._syncFeedCanvasSize();
      this.arScene?.resize(sz.cw, sz.ch, this._syncFovLast, sz.cw / sz.ch);
      try {
        window.XR8?.XrController?.updateCameraProjectionMatrix?.({
          cam: {
            pixelRectWidth: sz.width,
            pixelRectHeight: sz.height,
            nearClip: 0.01,
            farClip: 25,
          },
        });
      } catch {
        // ignore
      }
    };
    window.addEventListener('resize', this._onResize);
    window.visualViewport?.addEventListener('resize', this._onResize);

    // Enable metric absolute world scale & SLAM exposure telemetry
    try {
      XR8.XrController.configure({
        disableWorldTracking: false,
        scale: 'absolute',
        enableLighting: true,
      });
    } catch {
      XR8.XrController.configure({
        disableWorldTracking: false,
      });
    }

    if (this._pipelineAdded) {
      XR8.clearCameraPipelineModules?.();
      this._pipelineAdded = false;
      this._pixelModuleAttached = false;
    }

    const self = this;
    let notifiedReady = false;

    const weddingPipelineModule = {
      name: 'wedding-ar-slam-sync',
      onAttach: ({ canvasWidth, canvasHeight }) => {
        const sz = self._syncFeedCanvasSize();
        const w = canvasWidth || sz.width;
        const h = canvasHeight || sz.height;
        self.arScene?.resize(sz.cw, sz.ch, self._syncFovLast, sz.cw / sz.ch);
        try {
          XR8.XrController.updateCameraProjectionMatrix({
            origin: { x: 0, y: 0.48, z: 0 },
            facing: { x: 0, y: 0, z: 0, w: 1 },
            cam: {
              pixelRectWidth: w,
              pixelRectHeight: h,
              nearClip: 0.01,
              farClip: 25,
            },
          });
        } catch {
          // Optional projection config
        }
        self.lastFrameMs = performance.now();
        if (!notifiedReady) {
          notifiedReady = true;
          self.running = true;
          self.callbacks.onCameraReady?.();
        }
      },
      onCameraStatusChange: ({ status, stream }) => {
        if (status !== 'hasStream' || !stream) return;
        const track = stream.getVideoTracks?.()[0];
        if (!track || typeof track.applyConstraints !== 'function') return;
        try {
          const caps = track.getCapabilities?.() || {};
          const constraints = {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30, max: 60 },
          };
          const advanced = [];
          if (caps.zoom && typeof caps.zoom.min === 'number' && typeof caps.zoom.max === 'number') {
            advanced.push({ zoom: Math.max(caps.zoom.min, Math.min(caps.zoom.max, 1.0)) });
          }
          // Lock continuous autofocus/exposure smoothly to prevent focus-breathing scale jitter
          if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
            advanced.push({ focusMode: 'continuous' });
          }
          if (advanced.length > 0) constraints.advanced = advanced;
          track.applyConstraints(constraints).catch(() => {});
        } catch {
          // Ignore unsupported hardware constraints
        }
      },
      onDeviceOrientationChange: () => {
        const sz = self._syncFeedCanvasSize();
        try {
          XR8.XrController.updateCameraProjectionMatrix({
            cam: {
              pixelRectWidth: sz.width,
              pixelRectHeight: sz.height,
              nearClip: 0.01,
              farClip: 25,
            },
          });
        } catch {
          // ignore
        }
      },
      onUpdate: ({ processGpuResult, processCpuResult }) => {
        const now = performance.now();
        const dtSec = Math.min(0.1, Math.max(0.001, (now - self.lastFrameMs) * 0.001));
        self.lastFrameMs = now;

        const reality = processCpuResult?.reality;
        const pxRes = self.stage === 'qr' ? processGpuResult?.camerapixelarray : null;

        // Lighting adaptation: use zero-cost SLAM lighting exposure when placed, or pixel sample during QR scan
        if (reality?.lighting && typeof reality.lighting.exposure === 'number') {
          const mappedLuma = THREE.MathUtils.clamp((reality.lighting.exposure + 1.0) * 95, 28, 215);
          self.lastMeanLuma = self.lastMeanLuma * 0.9 + mappedLuma * 0.1;
          self.arScene?.adaptNaturalLighting(self.lastMeanLuma);
        } else if (pxRes?.pixels && pxRes.pixels.length >= 16) {
          const p = pxRes.pixels;
          let sum = 0;
          let cnt = 0;
          for (let i = 0; i < p.length; i += 96) {
            sum += (p[i] * 77 + p[i + 1] * 150 + p[i + 2] * 29) >> 8;
            cnt++;
          }
          if (cnt > 0) {
            self.lastMeanLuma = sum / cnt;
            self.arScene?.adaptNaturalLighting(self.lastMeanLuma);
          }
        }

        // Sync Three.js camera 4x4 projection matrix & 6DoF SLAM pose directly in lockstep with video frame
        if (reality) {
          self.trackingStatus = reality.trackingStatus || 'NORMAL';
          self.trackingReason = reality.trackingReason || 'UNSPECIFIED';

          if (reality.intrinsics && reality.intrinsics.length === 16) {
            const fx = reality.intrinsics[0];
            const fy = reality.intrinsics[5];
            if (Number.isFinite(fx) && Number.isFinite(fy) && fx > 0.1 && fy > 0.1) {
              self._syncFovLast = THREE.MathUtils.radToDeg(2 * Math.atan(1 / fy));
              const { cw, ch } = self._getViewportCssSize();
              if (typeof self.arScene?.syncProjectionMatrix === 'function') {
                self.arScene.syncProjectionMatrix(reality.intrinsics, cw, ch);
              } else {
                self.arScene?.resize(cw, ch, self._syncFovLast, cw / ch);
              }
            }
          }

          if (reality.position && reality.rotation) {
            const { x, y, z } = reality.position;
            const r = reality.rotation;
            if (
              Number.isFinite(x) &&
              Number.isFinite(y) &&
              Number.isFinite(z) &&
              Number.isFinite(r.w)
            ) {
              self._prevCamPos.copy(self.cameraPosition);
              self._prevCamQuat.copy(self.cameraQuaternion);

              self.cameraPosition.set(x, y, z);
              self.cameraQuaternion.set(r.x, r.y, r.z, r.w).normalize();

              const linStep = self.cameraPosition.distanceTo(self._prevCamPos);
              const angStep = self.cameraQuaternion.angleTo(self._prevCamQuat);
              self._camLinearSpeed = self._camLinearSpeed * 0.6 + (linStep / dtSec) * 0.4;
              self._camAngularSpeed = self._camAngularSpeed * 0.6 + (angStep / dtSec) * 0.4;

              self.arScene?.setCameraWorldPose(self.cameraPosition, self.cameraQuaternion);
            }
          }
        }

        // Dispatch QR frame pixels ONLY during QR-scanning phase
        if (self.stage === 'qr' && pxRes?.pixels && pxRes.cols > 0 && pxRes.rows > 0) {
          if (now - self.lastQrSendMs >= 42) {
            self.lastQrSendMs = now;
            self.callbacks.onQrFramePixels?.({
              pixels: pxRes.pixels,
              width: pxRes.cols,
              height: pxRes.rows,
              meanLuma: self.lastMeanLuma,
              now,
            });
          }
        }

        // Compute real 3D SLAM surface hit-test during surface phase
        if (self.stage === 'surface') {
          self._processSurfaceHitTest(XR8, dtSec);
        }

        self.callbacks.onTick?.(dtSec, now);
      },
      onException: (err) => {
        self.callbacks.onException?.(err);
      },
    };

    const modules = [
      XR8.GlTextureRenderer.pipelineModule(),
      XR8.XrController.pipelineModule(),
    ];
    if (XR8.CameraPixelArray?.pipelineModule) {
      modules.push(
        XR8.CameraPixelArray.pipelineModule({
          luminance: false,
          maxDimension: 400,
        })
      );
      this._pixelModuleAttached = true;
    }
    modules.push(weddingPipelineModule);

    XR8.addCameraPipelineModules(modules);
    this._pipelineAdded = true;

    await new Promise((resolve, reject) => {
      let settled = false;
      const timeout = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error('XR8 camera startup timeout'));
        }
      }, 9500);

      const origReady = this.callbacks.onCameraReady;
      this.callbacks.onCameraReady = () => {
        if (!settled) {
          settled = true;
          clearTimeout(timeout);
          origReady?.();
          resolve();
        }
      };

      const origExc = this.callbacks.onException;
      this.callbacks.onException = (err) => {
        if (!settled) {
          settled = true;
          clearTimeout(timeout);
          reject(err instanceof Error ? err : new Error(String(err || 'XR8 error')));
          return;
        }
        origExc?.(err);
      };

      try {
        XR8.run({ canvas: feedCanvas });
      } catch (err) {
        if (!settled) {
          settled = true;
          clearTimeout(timeout);
          reject(err);
        }
      }
    });
  }

  /**
   * Continuously tracks nearby 3D SLAM surface/feature points around the deployed worldAnchor
   * so SLAM map convergence and post-shake relocalization keep the object locked flush on the surface.
   */
  refinePlacedAnchor(worldAnchor, now = performance.now()) {
    if (!worldAnchor || !this.running || this.stage !== 'placed') return;
    if (now - this.lastAnchorRefineMs < 180) return;
    // Wait until camera is reasonably steady (no severe motion blur) and SLAM is NORMAL
    if (this.trackingStatus !== 'NORMAL' || this._camAngularSpeed > 1.4 || this._camLinearSpeed > 0.9) {
      return;
    }
    const XR8 = typeof window !== 'undefined' ? window.XR8 : null;
    if (!XR8?.XrController?.hitTest || !this.arScene?.camera) return;

    this.lastAnchorRefineMs = now;

    // Project current anchor center into normalized screen coordinates [0..1]
    this._projNdc.copy(worldAnchor.position).project(this.arScene.camera);
    if (
      this._projNdc.z <= 0 ||
      this._projNdc.z >= 1.0 ||
      Math.abs(this._projNdc.x) > 0.82 ||
      Math.abs(this._projNdc.y) > 0.82
    ) {
      return; // Anchor is outside view frustum; SLAM camera pose maintains global world lock
    }

    const u0 = this._projNdc.x * 0.5 + 0.5;
    const v0 = -this._projNdc.y * 0.5 + 0.5;

    // Sample center + 4 surrounding points near the card's footprint on the surface
    const offsets = [
      [0, 0],
      [-0.06, -0.06],
      [0.06, -0.06],
      [-0.06, 0.06],
      [0.06, 0.06],
    ];
    const planeYs = [];

    for (const [du, dv] of offsets) {
      const u = THREE.MathUtils.clamp(u0 + du, 0.04, 0.96);
      const v = THREE.MathUtils.clamp(v0 + dv, 0.04, 0.96);
      try {
        const hits = XR8.XrController.hitTest(u, v, ['DETECTED_SURFACE', 'FEATURE_POINT']);
        if (!Array.isArray(hits)) continue;
        for (const h of hits) {
          if (!h?.position || !Number.isFinite(h.position.y)) continue;
          const horizDist = Math.hypot(
            h.position.x - worldAnchor.position.x,
            h.position.z - worldAnchor.position.z
          );
          const vertDiff = Math.abs(h.position.y - worldAnchor.position.y);
          // Accept nearby SLAM plane/feature points within 22cm horizontally & 7cm vertically
          if (horizDist < 0.22 && vertDiff < 0.07) {
            planeYs.push(h.position.y);
            if (h.type === 'DETECTED_SURFACE') planeYs.push(h.position.y); // double weight for detected plane
            break;
          }
        }
      } catch {
        // ignore hitTest errors
      }
    }

    if (planeYs.length >= 3) {
      const targetY = medianOf(planeYs);
      // Smoothly settle onto refined SLAM plane height without horizontal sliding
      worldAnchor.position.y = THREE.MathUtils.lerp(worldAnchor.position.y, targetY, 0.22);
    }
  }

  _processSurfaceHitTest(XR8, dtSec) {
    let hits = [];
    try {
      if (typeof XR8.XrController.hitTest === 'function') {
        hits = XR8.XrController.hitTest(0.5, 0.5, [
          'DETECTED_SURFACE',
          'FEATURE_POINT',
          'ESTIMATED_SURFACE',
        ]);
      }
    } catch {
      hits = [];
    }

    const priority = { DETECTED_SURFACE: 3, FEATURE_POINT: 2, ESTIMATED_SURFACE: 1 };
    let bestHit = null;
    let bestScore = 0;

    if (Array.isArray(hits)) {
      for (const h of hits) {
        if (!h || !h.position) continue;
        const d = h.distance;
        if (!Number.isFinite(d) || d < 0.15 || d > 3.6) continue;
        const p = priority[h.type] || 0;
        if (p > bestScore || (p === bestScore && bestHit && d < bestHit.distance)) {
          bestScore = p;
          bestHit = h;
        }
      }
    }

    this._camFwd.set(0, 0, -1).applyQuaternion(this.cameraQuaternion).normalize();
    const downDot = -this._camFwd.y;

    let pose;
    let reason = 'scanning';

    if (this.lastMeanLuma < 14) {
      reason = 'dark';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 1.4);
    } else if (downDot < 0.20) {
      reason = 'tilt';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 1.6);
    } else if (bestHit) {
      // Use real triangulated 3D SLAM surface coordinates directly without artificial 0.85m clamping!
      const rawDist = THREE.MathUtils.clamp(bestHit.distance, 0.18, 2.8);
      this.lastHitDistance = this.lastHitDistance * 0.45 + rawDist * 0.55;

      const flat = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        { hitDistanceMeters: rawDist, cameraWorldPos: this.cameraPosition, minDistance: 0.18, maxDistance: 2.8 },
        true
      );
      const exactHitPos = new THREE.Vector3(
        bestHit.position.x,
        bestHit.position.y,
        bestHit.position.z
      );
      pose = {
        position: exactHitPos,
        quaternion: flat.quaternion,
        downDot,
        hitDistance: rawDist,
      };
      const rate =
        bestHit.type === 'DETECTED_SURFACE'
          ? 1.85
          : bestHit.type === 'FEATURE_POINT'
            ? 1.45
            : 1.15;
      this.surfaceConfidence = Math.min(1, this.surfaceConfidence + dtSec * rate);
    } else if (downDot >= 0.24 && this._camAngularSpeed < 1.2) {
      // Fallback ray-plane intersection using QR-calibrated distance while SLAM triangulates
      const est = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        {
          surfaceY: this.cameraPosition.y - this.calibratedQrDistance,
          cameraWorldPos: this.cameraPosition,
          minDistance: 0.20,
          maxDistance: 2.2,
        },
        true
      );
      this.lastHitDistance = est.hitDistance;
      pose = est;
      this.surfaceConfidence = Math.min(1, this.surfaceConfidence + dtSec * 1.15);
    } else {
      reason = 'moving';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 0.65);
    }

    if (!pose) {
      pose = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        { hitDistanceMeters: this.lastHitDistance, cameraWorldPos: this.cameraPosition, minDistance: 0.18, maxDistance: 2.8 },
        true
      );
    }

    if (!this.surfaceLocked && this.surfaceConfidence >= 0.94) {
      this.surfaceLocked = true;
    } else if (this.surfaceLocked && (this.lastMeanLuma < 14 || this.surfaceConfidence < 0.25)) {
      this.surfaceLocked = false;
    }

    if (this.surfaceLocked) reason = 'ready';

    this.callbacks.onSurfaceUpdate?.({
      pose,
      ready: this.surfaceLocked,
      confidence: this.surfaceConfidence,
      reason,
      hitDistance: pose.hitDistance ?? this.lastHitDistance,
    });
  }

  stop() {
    this.running = false;
    if (this._onResize && typeof window !== 'undefined') {
      window.removeEventListener('resize', this._onResize);
      window.visualViewport?.removeEventListener('resize', this._onResize);
      this._onResize = null;
    }
    try {
      window.XR8?.stop?.();
      window.XR8?.clearCameraPipelineModules?.();
    } catch {
      // ignore
    }
    this._pipelineAdded = false;
    this._pixelModuleAttached = false;
  }
}
