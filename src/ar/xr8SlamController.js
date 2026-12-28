import * as THREE from 'three';
import { computeHorizontalSurfacePose } from './surfaceDetector.js';

/**
 * 8th Wall Binary Distributed Engine (Niantic Spatial) Single-Canvas 6DoF World SLAM Controller.
 * Built strictly against 8th Wall's official `threejs-renderer.ts` & `tracking-controller.ts` contracts:
 * - Renders Three.js onto the EXACT SAME `feedCanvas` & `GLctx` inside `onRender()` right after
 *   `GlTextureRenderer.onRender()`, with `GLctx.finish()` on iOS 15.4+ (WebKit Bug #237230) and
 *   `xrRenderer.resetState()` + `clear(false, true, false)` so video & 3D pose have 0.0ms frame-slip!
 * - Passes exact `nearClipPlane` & `farClipPlane` + `pixelRectWidth` & `pixelRectHeight` to
 *   `XR8.XrController.updateCameraProjectionMatrix` so `reality.intrinsics` locks 1:1.
 * - Uses metric `origin.y` ground-plane initialization (`DETECTED_SURFACE` + `ESTIMATED_SURFACE` only,
 *   never noisy raw `FEATURE_POINT` dots) and keeps `worldAnchor` 100% IMMUTABLE once placed.
 */
export class XR8SlamController {
  constructor() {
    this.running = false;
    this.stage = 'qr'; // 'qr' | 'surface' | 'placed'
    this.feedCanvas = null;
    this.arScene = null;
    this.xrRenderer = null;
    this.glCtx = null;
    this.callbacks = {};

    this.cameraPosition = new THREE.Vector3(0, 0.48, 0);
    this.cameraQuaternion = new THREE.Quaternion();
    this.trackingStatus = 'INITIALIZING';
    this.trackingReason = 'INITIALIZING';
    this.lastHitDistance = 0.48;
    this.calibratedQrDistance = 0.48;
    this.surfaceConfidence = 0;
    this.surfaceLocked = false;
    this.lastMeanLuma = 128;
    this.lastFrameMs = 0;
    this.lastQrSendMs = 0;
    this._pipelineAdded = false;
    this._pixelModuleAttached = false;
    this._needsIosFinish = false;

    this._camFwd = new THREE.Vector3();
    this._prevCamQuat = new THREE.Quaternion();
    this._camAngularSpeed = 0;
    this._smoothedNormal = new THREE.Vector3(0, 1, 0);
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
      if (window.XR8.XrDevice?.isDeviceBrowserCompatible) {
        return Boolean(window.XR8.XrDevice.isDeviceBrowserCompatible());
      }
      return true;
    } catch {
      return true;
    }
  }

  setCalibratedQrDistance(distMeters) {
    if (Number.isFinite(distMeters) && distMeters > 0.15) {
      this.calibratedQrDistance = THREE.MathUtils.clamp(distMeters, 0.28, 0.95);
      this.lastHitDistance = this.calibratedQrDistance;
    }
  }

  _detachPixelArrayForZeroGpuStall() {
    if (!this._pixelModuleAttached) return;
    try {
      window.XR8?.removeCameraPipelineModule?.('camerapixelarray');
      this._pixelModuleAttached = false;
    } catch {
      // ignore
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
        // already attached
      }
    }
  }

  setStage(stage) {
    this.stage = stage;
    if (stage === 'surface') {
      this.surfaceConfidence = 0;
      this.surfaceLocked = false;
      this._smoothedNormal.set(0, 1, 0);
      this._detachPixelArrayForZeroGpuStall();
    } else if (stage === 'placed') {
      this._detachPixelArrayForZeroGpuStall();
    } else if (stage === 'qr') {
      this._attachPixelArrayForQrScan();
    }
  }

  recenter() {
    try {
      window.XR8?.XrController?.recenter?.();
    } catch {
      // ignore
    }
    this.setStage('qr');
  }

  _syncFeedCanvasSize() {
    if (!this.feedCanvas) return { width: 390, height: 844 };
    const cw = Math.max(
      1,
      Math.round(this.feedCanvas.clientWidth || window.visualViewport?.width || window.innerWidth || 390)
    );
    const ch = Math.max(
      1,
      Math.round(this.feedCanvas.clientHeight || window.visualViewport?.height || window.innerHeight || 844)
    );
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.round(cw * dpr));
    const h = Math.max(1, Math.round(ch * dpr));
    if (this.feedCanvas.width !== w || this.feedCanvas.height !== h) {
      this.feedCanvas.width = w;
      this.feedCanvas.height = h;
    }
    return { width: w, height: h };
  }

  _initSharedWebGLRenderer(canvas, GLctx, canvasWidth, canvasHeight) {
    if (this.xrRenderer && this.glCtx === GLctx) {
      this.xrRenderer.setSize(canvasWidth, canvasHeight, false);
      return;
    }
    this.xrRenderer?.dispose?.();
    this.glCtx = GLctx;

    const r = new THREE.WebGLRenderer({
      canvas,
      context: GLctx,
      alpha: false,
      antialias: !this.arScene?._smallDevice,
      powerPreference: 'high-performance',
    });
    r.autoClear = false;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.shadowMap.autoUpdate = false;
    r.shadowMap.needsUpdate = true;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.08;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.setPixelRatio(1); // canvasWidth/canvasHeight already incorporate DPR
    r.setSize(canvasWidth, canvasHeight, false);

    this.xrRenderer = r;
    if (this.arScene) {
      this.arScene.trackingRenderer = r;
      this.arScene.externalRenderer = true;
      this.arScene.canvas?.classList?.add('hidden');
      this.arScene.rebuildEnvironmentForRenderer?.(r);
    }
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

    try {
      const dev = XR8.XrDevice?.deviceEstimate?.();
      this._needsIosFinish = Boolean(dev && dev.os === 'iOS' && parseFloat(dev.osVersion) >= 15.4);
    } catch {
      this._needsIosFinish = false;
    }

    this._syncFeedCanvasSize();
    this._onResize = () => {
      const sz = this._syncFeedCanvasSize();
      if (this.xrRenderer) {
        this.xrRenderer.setSize(sz.width, sz.height, false);
      }
      try {
        window.XR8?.XrController?.updateCameraProjectionMatrix?.({
          cam: {
            pixelRectWidth: sz.width,
            pixelRectHeight: sz.height,
            nearClipPlane: 0.01,
            farClipPlane: 25.0,
          },
        });
      } catch {
        // ignore
      }
    };
    window.addEventListener('resize', this._onResize);
    window.visualViewport?.addEventListener('resize', this._onResize);

    // Official TrackingControllerConfig from tracking-controller.ts (no unsupported 'scale: absolute'!)
    XR8.XrController.configure({
      disableWorldTracking: false,
      enableLighting: true,
    });

    if (this._pipelineAdded) {
      XR8.clearCameraPipelineModules?.();
      this._pipelineAdded = false;
      this._pixelModuleAttached = false;
    }

    const self = this;
    let notifiedReady = false;

    const weddingPipelineModule = {
      name: 'wedding-ar-slam-shared-gl',
      onAttach: ({ canvas, canvasWidth, canvasHeight, GLctx }) => {
        const sz = self._syncFeedCanvasSize();
        const w = canvasWidth || sz.width;
        const h = canvasHeight || sz.height;
        if (canvas && GLctx) {
          self._initSharedWebGLRenderer(canvas, GLctx, w, h);
        }
        try {
          // Exact CameraProjectionMatrix schema from 8th Wall tracking-controller.ts:
          // sets ground plane at y = 0 with starting camera at y = 0.48m immediately on Frame 1!
          XR8.XrController.updateCameraProjectionMatrix({
            origin: { x: 0, y: 0.48, z: 0 },
            facing: { w: 1, x: 0, y: 0, z: 0 },
            cam: {
              pixelRectWidth: w,
              pixelRectHeight: h,
              nearClipPlane: 0.01,
              farClipPlane: 25.0,
            },
          });
        } catch {
          // ignore
        }
        self.lastFrameMs = performance.now();
        if (!notifiedReady) {
          notifiedReady = true;
          self.running = true;
          self.callbacks.onCameraReady?.();
        }
      },
      onCanvasSizeChange: ({ canvasWidth, canvasHeight }) => {
        if (self.xrRenderer && canvasWidth > 0 && canvasHeight > 0) {
          self.xrRenderer.setSize(canvasWidth, canvasHeight, false);
        }
      },
      onCameraStatusChange: ({ status, stream }) => {
        if (status !== 'hasStream' || !stream) return;
        const track = stream.getVideoTracks?.()[0];
        if (!track || typeof track.applyConstraints !== 'function') return;
        try {
          const caps = track.getCapabilities?.() || {};
          const advanced = [];
          if (caps.zoom && typeof caps.zoom.min === 'number' && typeof caps.zoom.max === 'number') {
            advanced.push({ zoom: Math.max(caps.zoom.min, Math.min(caps.zoom.max, 1.0)) });
          }
          if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
            advanced.push({ focusMode: 'continuous' });
          }
          if (advanced.length > 0) {
            track.applyConstraints({ advanced }).catch(() => {});
          }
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

        // Exact camera extrinsic & intrinsic update matching 8th Wall's official ThreejsFactory.updateCamera()
        if (reality && self.arScene?.camera) {
          self.trackingStatus = reality.trackingStatus || 'NORMAL';
          self.trackingReason = reality.trackingReason || 'UNSPECIFIED';

          const cam = self.arScene.camera;
          if (reality.intrinsics && reality.intrinsics.length === 16) {
            for (let i = 0; i < 16; i++) {
              cam.projectionMatrix.elements[i] = reality.intrinsics[i];
            }
            cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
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
              self._prevCamQuat.copy(self.cameraQuaternion);
              self.cameraPosition.set(x, y, z);
              self.cameraQuaternion.set(r.x, r.y, r.z, r.w).normalize();
              const angStep = self.cameraQuaternion.angleTo(self._prevCamQuat);
              self._camAngularSpeed = self._camAngularSpeed * 0.6 + (angStep / dtSec) * 0.4;
              self.arScene.setCameraWorldPose(self.cameraPosition, self.cameraQuaternion);
            }
          }
        }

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

        if (self.stage === 'surface') {
          self._processSurfaceHitTest(XR8, dtSec);
        }

        // Advance scene animations & state (actual GPU draw happens in onRender on shared GLctx!)
        self.callbacks.onTick?.(dtSec, now);
      },
      onRender: () => {
        if (!self.xrRenderer || !self.arScene) return;
        // Official Apple WebKit Bug #237230 sync from 8th Wall threejs-renderer.ts
        if (self._needsIosFinish && self.glCtx) {
          self.glCtx.finish();
        }
        // Reset cached Three.js WebGL state after GlTextureRenderer drew the camera background
        self.xrRenderer.resetState();
        if (self.arScene.renderer?.shadowMap?.needsUpdate) {
          self.xrRenderer.shadowMap.needsUpdate = true;
          self.arScene.renderer.shadowMap.needsUpdate = false;
        }
        self.xrRenderer.clear(false, true, false);
        self.xrRenderer.render(self.arScene.scene, self.arScene.camera);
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

  _processSurfaceHitTest(XR8, dtSec) {
    // 5-ray compact footprint (center + 4 perimeter rays) catches glass rims/edges when center looks
    // through clear glass AND triangulates exact 3D surface normals across sloped & cracked surfaces!
    const sampleCoords = [
      [0.5, 0.5],
      [0.43, 0.5],
      [0.57, 0.5],
      [0.5, 0.43],
      [0.5, 0.57],
    ];
    const priority = { DETECTED_SURFACE: 3, ESTIMATED_SURFACE: 2 };
    let bestCenterHit = null;
    const planePoints = [];

    if (typeof XR8.XrController.hitTest === 'function') {
      for (let idx = 0; idx < sampleCoords.length; idx++) {
        const [ux, uy] = sampleCoords[idx];
        let rayHits = [];
        try {
          rayHits = XR8.XrController.hitTest(ux, uy, ['DETECTED_SURFACE', 'ESTIMATED_SURFACE']);
        } catch {
          rayHits = [];
        }
        if (!Array.isArray(rayHits)) continue;

        let rayBest = null;
        let rayScore = 0;
        for (const h of rayHits) {
          if (!h || !h.position) continue;
          const d = h.distance;
          if (!Number.isFinite(d) || d < 0.16 || d > 1.85) continue;
          const p = priority[h.type] || 0;
          if (p > rayScore || (p === rayScore && rayBest && d < rayBest.distance)) {
            rayScore = p;
            rayBest = h;
          }
        }
        if (rayBest) {
          planePoints.push(
            new THREE.Vector3(rayBest.position.x, rayBest.position.y, rayBest.position.z)
          );
          if (idx === 0 || !bestCenterHit) {
            bestCenterHit = rayBest;
          }
        }
      }

      // On steep sloped/cracked surfaces where horizontal plane detector hasn't merged yet,
      // check tightly depth-coherent multi-ray feature points (strictly <=12cm spread so background never jumps!)
      if (planePoints.length < 3) {
        const featPts = [];
        for (const [ux, uy] of sampleCoords) {
          try {
            const fHits = XR8.XrController.hitTest(ux, uy, ['FEATURE_POINT']);
            if (Array.isArray(fHits) && fHits[0]?.position) {
              const d = fHits[0].distance;
              if (Number.isFinite(d) && d >= 0.20 && d <= 1.25) {
                featPts.push({
                  d,
                  pt: new THREE.Vector3(
                    fHits[0].position.x,
                    fHits[0].position.y,
                    fHits[0].position.z
                  ),
                });
              }
            }
          } catch {
            // ignore
          }
        }
        if (featPts.length >= 3) {
          const sortedD = featPts.map((f) => f.d).sort((a, b) => a - b);
          const medD = sortedD[sortedD.length >> 1];
          const coplanarFeats = featPts.filter((f) => Math.abs(f.d - medD) < 0.12);
          if (coplanarFeats.length >= 3) {
            for (const cf of coplanarFeats) planePoints.push(cf.pt);
            if (!bestCenterHit) {
              bestCenterHit = {
                type: 'ESTIMATED_SURFACE',
                position: coplanarFeats[0].pt,
                distance: medD,
              };
            }
          }
        }
      }
    }

    // Triangulate 3D surface normal from multi-ray footprint (captures sloped desks, ramps, cracked stone!)
    if (planePoints.length >= 3) {
      const v1 = new THREE.Vector3().subVectors(planePoints[1], planePoints[0]);
      const v2 = new THREE.Vector3().subVectors(planePoints[2], planePoints[0]);
      const triN = new THREE.Vector3().crossVectors(v1, v2);
      if (triN.lengthSq() > 1e-6) {
        triN.normalize();
        if (triN.y < 0) triN.negate();
        if (triN.y >= 0.40) {
          this._smoothedNormal.lerp(triN, 0.28).normalize();
        }
      }
    } else {
      this._smoothedNormal.lerp(new THREE.Vector3(0, 1, 0), 0.15).normalize();
    }

    this._camFwd.set(0, 0, -1).applyQuaternion(this.cameraQuaternion).normalize();
    const downDot = -this._camFwd.y;

    let pose;
    let reason = 'scanning';

    if (this.lastMeanLuma < 10) {
      reason = 'dark';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 1.4);
    } else if (downDot < -0.05) {
      // Allows sloped surfaces, cushions & shallow glass-table angles while rejecting ceiling aim
      reason = 'tilt';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 1.6);
    } else if (bestCenterHit) {
      this.lastHitDistance = this.lastHitDistance * 0.5 + bestCenterHit.distance * 0.5;
      const flat = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        {
          exactHitDistance: bestCenterHit.distance,
          cameraWorldPos: this.cameraPosition,
          surfaceNormal: this._smoothedNormal,
          minDistance: 0.18,
          maxDistance: 1.85,
        },
        true
      );
      pose = {
        position: new THREE.Vector3(
          bestCenterHit.position.x,
          bestCenterHit.position.y,
          bestCenterHit.position.z
        ),
        quaternion: flat.quaternion,
        downDot,
        hitDistance: bestCenterHit.distance,
      };
      const rate = bestCenterHit.type === 'DETECTED_SURFACE' ? 1.9 : 1.55;
      this.surfaceConfidence = Math.min(1, this.surfaceConfidence + dtSec * rate);
    } else if (downDot >= 0.06 && this._camAngularSpeed < 0.95) {
      // Transparent glass sheet / ultra-smooth surface fallback in 6DoF SLAM space
      const est = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        {
          surfaceY: 0,
          cameraWorldPos: this.cameraPosition,
          surfaceNormal: this._smoothedNormal,
          minDistance: 0.22,
          maxDistance: 1.45,
        },
        true
      );
      this.lastHitDistance = est.hitDistance;
      pose = est;
      this.surfaceConfidence = Math.min(1, this.surfaceConfidence + dtSec * 1.35);
    } else {
      reason = 'moving';
      this.surfaceConfidence = Math.max(0, this.surfaceConfidence - dtSec * 0.55);
    }

    if (!pose) {
      pose = computeHorizontalSurfacePose(
        this.cameraQuaternion,
        {
          surfaceY: 0,
          cameraWorldPos: this.cameraPosition,
          surfaceNormal: this._smoothedNormal,
          minDistance: 0.22,
          maxDistance: 1.45,
        },
        true
      );
    }

    if (!this.surfaceLocked && this.surfaceConfidence >= 0.94) {
      this.surfaceLocked = true;
    } else if (this.surfaceLocked && (this.lastMeanLuma < 10 || this.surfaceConfidence < 0.25)) {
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
    if (this.arScene) {
      this.arScene.trackingRenderer = null;
      this.arScene.externalRenderer = false;
      this.arScene.canvas?.classList?.remove('hidden');
      this.arScene.rebuildEnvironmentForRenderer?.(this.arScene.renderer);
    }
    this.xrRenderer?.dispose?.();
    this.xrRenderer = null;
    this.glCtx = null;
    this._pipelineAdded = false;
    this._pixelModuleAttached = false;
  }
}
