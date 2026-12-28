import * as THREE from 'three';

const WORLD_UP = new THREE.Vector3(0, 1, 0);
const ORIGIN_VEC = new THREE.Vector3(0, 0, 0);
const _camFwd = new THREE.Vector3();
const _camUp = new THREE.Vector3();
const _camRight = new THREE.Vector3();
const _surfNorm = new THREE.Vector3();
const _awayTangent = new THREE.Vector3();
const _localX = new THREE.Vector3();
const _localY = new THREE.Vector3();
const _basisMat = new THREE.Matrix4();

/**
 * Compute world-space surface plane pose ahead of the phone camera.
 * Supports both flat horizontal planes AND sloped/inclined planes (via optional `surfaceNormal`
 * in world space, clamped up to 65 degrees from vertical so the card lies flush on ramps,
 * book stands, cushions, or sloped desks while always facing the viewer upright).
 */
export function computeHorizontalSurfacePose(
  cameraWorldQuat,
  distanceOrOptions = 0.36,
  hasGyro = true,
  fallbackTiltRad = -0.78
) {
  _camFwd.set(0, 0, -1).applyQuaternion(cameraWorldQuat).normalize();
  _camUp.set(0, 1, 0).applyQuaternion(cameraWorldQuat).normalize();
  _camRight.set(1, 0, 0).applyQuaternion(cameraWorldQuat).normalize();

  const opts =
    typeof distanceOrOptions === 'object' && distanceOrOptions !== null
      ? distanceOrOptions
      : { hitDistanceMeters: distanceOrOptions };

  const minDistance = opts.minDistance ?? 0.22;
  const maxDistance = opts.maxDistance ?? 1.25;
  const camOrigin = opts.cameraWorldPos || ORIGIN_VEC;
  const rawDownDot = -_camFwd.y;

  // Determine target surface normal (defaults to WORLD_UP, or clamped real 3D slope normal up to ~65 deg)
  if (opts.surfaceNormal && opts.surfaceNormal.isVector3 && opts.surfaceNormal.lengthSq() > 1e-6) {
    _surfNorm.copy(opts.surfaceNormal).normalize();
    if (_surfNorm.y < 0) _surfNorm.negate();
    // Clamp maximum slope tilt to ~65 deg (cos 65° ≈ 0.42) so vertical walls never flip the book upside-down
    if (_surfNorm.y < 0.42) {
      const horizLen = Math.hypot(_surfNorm.x, _surfNorm.z) || 1;
      const maxHoriz = Math.sqrt(1 - 0.42 * 0.42);
      _surfNorm.set(
        (_surfNorm.x / horizLen) * maxHoriz,
        0.42,
        (_surfNorm.z / horizLen) * maxHoriz
      ).normalize();
    }
  } else {
    _surfNorm.copy(WORLD_UP);
  }

  let dist;
  if (opts.exactHitDistance != null && Number.isFinite(opts.exactHitDistance)) {
    dist = THREE.MathUtils.clamp(opts.exactHitDistance, minDistance, maxDistance);
  } else if (hasGyro && (opts.surfaceY != null || opts.surfaceHeightMeters != null)) {
    const planeY = opts.surfaceY != null ? opts.surfaceY : -Math.abs(opts.surfaceHeightMeters);
    const heightAbovePlane = Math.max(0.12, camOrigin.y - planeY);
    // Support shallow viewing rays on glass tables & sloped surfaces without blowing up distance
    const normalDot = Math.max(rawDownDot, -_camFwd.dot(_surfNorm));
    const effDown = Math.max(0.22, normalDot);
    dist = THREE.MathUtils.clamp(heightAbovePlane / effDown, minDistance, maxDistance);
  } else {
    dist = THREE.MathUtils.clamp(opts.hitDistanceMeters ?? 0.36, minDistance, maxDistance);
  }

  const position = camOrigin.clone().addScaledVector(_camFwd, dist);

  if (!hasGyro) {
    const tiltQuat = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(fallbackTiltRad, 0, 0, 'YXZ')
    );
    const quaternion = cameraWorldQuat.clone().multiply(tiltQuat).normalize();
    return {
      position,
      quaternion,
      downDot: Math.abs(Math.sin(fallbackTiltRad)),
      hitDistance: dist,
    };
  }

  const downDot = rawDownDot;

  // Singularity-free tangent vector pointing "up-page / away from viewer" along the (possibly sloped) plane
  _awayTangent.copy(_camFwd).add(_camUp);
  // Project onto tangent plane perpendicular to _surfNorm
  _awayTangent.addScaledVector(_surfNorm, -_awayTangent.dot(_surfNorm));
  if (_awayTangent.lengthSq() < 1e-5) {
    _awayTangent.set(0, 0, -1).addScaledVector(_surfNorm, -_surfNorm.z * -1);
  }
  if (_awayTangent.lengthSq() < 1e-5) {
    _awayTangent.set(1, 0, 0);
  } else {
    _awayTangent.normalize();
  }

  _localX.crossVectors(_awayTangent, _surfNorm);
  if (_localX.lengthSq() < 1e-5) {
    _localX.set(1, 0, 0);
  } else {
    _localX.normalize();
  }
  _localY.crossVectors(_surfNorm, _localX).normalize();

  _basisMat.makeBasis(_localX, _localY, _surfNorm);
  const quaternion = new THREE.Quaternion().setFromRotationMatrix(_basisMat).normalize();

  return { position, quaternion, downDot, hitDistance: dist };
}

/**
 * Solve 3x3 symmetric linear system A * x = b via Cramer's / Gaussian elimination for 2D affine plane fit.
 */
function solve3x3(A, b) {
  const m = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    }
    if (Math.abs(m[piv][col]) < 1e-7) return null;
    if (piv !== col) {
      const tmp = m[col];
      m[col] = m[piv];
      m[piv] = tmp;
    }
    const div = m[col][col];
    for (let j = col; j < 4; j++) m[col][j] /= div;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = m[r][col];
      for (let j = col; j < 4; j++) m[r][j] -= f * m[col][j];
    }
  }
  return [m[0][3], m[1][3], m[2][3]];
}

/**
 * Multi-Surface Planar Detector supporting:
 *  - Standard flat surfaces (wood, cloth, marble, floor, paper, bed)
 *  - Transparent & reflective GLASS sheets (tolerates specular highlights & low-contrast glass interiors)
 *  - CRACKED / veined / fissured / grooved surfaces (projects 1D linear crack patches onto crack-normal
 *    via 2x2 Structure Tensor eigenvalues to eliminate aperture-slide false rejections)
 *  - SLOPED / inclined planes up to ~65° (3x4 = 12-patch 2D Affine Homography solver separates smooth
 *    foreshortened slope gradients from discontinuous 2-depth foreground/background cliffs, and estimates
 *    local slope normal offsets!)
 */
export class SurfaceDetector {
  constructor() {
    this.patchSize = 64;
    this.canvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
    if (this.canvas) {
      this.canvas.width = this.patchSize;
      this.canvas.height = this.patchSize;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    } else {
      this.ctx = null;
    }

    this.prevLuma = null;
    this.currLuma = new Uint8Array(this.patchSize * this.patchSize);
    this.confidence = 0;
    this.isLocked = false;
    this.lastSampleMs = 0;
    this.prevGyroQuat = new THREE.Quaternion();
    this.hasPrevGyro = false;
    this.emaDispersion = 0;
    this.hasDispersion = false;
    this.estimatedSlopeCam = new THREE.Vector3(0, 0, 1); // local camera-relative normal hint
    this.lastResult = {
      ready: false,
      confidence: 0,
      reason: 'scanning',
      downDot: 0.7,
      meanLuma: 120,
      motionDelta: 0,
      planarDispersion: 0,
      scaleFactor: 1.0,
      meanShiftPx: 0,
      surfaceKind: 'flat',
      slopeShearX: 0,
      slopeShearY: 0,
    };
  }

  reset() {
    this.prevLuma = null;
    this.confidence = 0;
    this.isLocked = false;
    this.lastSampleMs = 0;
    this.hasPrevGyro = false;
    this.emaDispersion = 0;
    this.hasDispersion = false;
    this.estimatedSlopeCam.set(0, 0, 1);
    this.lastResult = {
      ready: false,
      confidence: 0,
      reason: 'scanning',
      downDot: 0.7,
      meanLuma: 120,
      motionDelta: 0,
      planarDispersion: 0,
      scaleFactor: 1.0,
      meanShiftPx: 0,
      surfaceKind: 'flat',
      slopeShearX: 0,
      slopeShearY: 0,
    };
  }

  /**
   * 3x4 (12-patch) Structure-Tensor + 2D Affine Planar Flow analyzer.
   * - Distinguishes continuous sloped planes (smooth affine flow across 4 rows) from
   *   split-depth step discontinuities (foreground/background cliff -> high residual!).
   * - Uses structure-tensor eigenvalues (lambdaMax vs lambdaMin) so 1D cracks/grooves only
   *   evaluate normal flow perpendicular to the crack (immune to 1D aperture slip!).
   */
  _measurePlanarCoherence(prev, curr, w) {
    const xs = [15, 32, 49];
    const ys = [12, 25, 39, 52];
    const blockR = 5;
    const search = 4;
    const obs = [];
    let lowTextureCount = 0;
    let crackLineCount = 0;

    for (const cy of ys) {
      for (const cx of xs) {
        // Compute 2x2 gradient structure tensor S = [sxx, sxy; sxy, syy]
        let sxx = 0;
        let sxy = 0;
        let syy = 0;
        let gradEnergy = 0;
        let samples = 0;

        for (let y = cy - blockR; y <= cy + blockR; y += 2) {
          const row = y * w;
          for (let x = cx - blockR; x <= cx + blockR; x += 2) {
            const gx = prev[row + x + 1] - prev[row + x - 1];
            const gy = prev[(y + 1) * w + x] - prev[(y - 1) * w + x];
            sxx += gx * gx;
            sxy += gx * gy;
            syy += gy * gy;
            gradEnergy += Math.abs(gx) + Math.abs(gy);
            samples++;
          }
        }

        const avgGrad = gradEnergy / Math.max(1, samples);
        // Low-gradient patches occur naturally on clean glass sheets & smooth acrylic/marble
        if (avgGrad < 4.2) {
          lowTextureCount++;
          continue;
        }

        const trace = sxx + syy;
        const det = sxx * syy - sxy * sxy;
        const disc = Math.sqrt(Math.max(0, trace * trace * 0.25 - det));
        const lambdaMax = trace * 0.5 + disc;
        const lambdaMin = Math.max(0, trace * 0.5 - disc);
        // Strong 1D anisotropy indicates a sharp linear crack, tile joint, or glass rim!
        const is1DCrack = lambdaMax > 1e-3 && lambdaMax > lambdaMin * 5.5;
        if (is1DCrack) crackLineCount++;

        // Unit normal along dominant gradient (perpendicular to the crack line)
        let nx = 1;
        let ny = 0;
        if (is1DCrack) {
          const vx = sxy;
          const vy = lambdaMax - sxx;
          const vLen = Math.hypot(vx, vy);
          if (vLen > 1e-4) {
            nx = vx / vLen;
            ny = vy / vLen;
          } else if (sxx >= syy) {
            nx = 1;
            ny = 0;
          } else {
            nx = 0;
            ny = 1;
          }
        }

        // Zero-mean normalized block matching (tolerates specular brightness shimmer on glass!)
        let sumP = 0;
        let cntP = 0;
        for (let by = -blockR; by <= blockR; by += 2) {
          const row1 = (cy + by) * w;
          for (let bx = -blockR; bx <= blockR; bx += 2) {
            sumP += prev[row1 + cx + bx];
            cntP++;
          }
        }
        const meanP = sumP / Math.max(1, cntP);

        let bestDx = 0;
        let bestDy = 0;
        let bestSad = Infinity;
        let zeroSad = 0;

        for (let dy = -search; dy <= search; dy++) {
          for (let dx = -search; dx <= search; dx++) {
            let sumC = 0;
            for (let by = -blockR; by <= blockR; by += 2) {
              const row2 = (cy + by + dy) * w;
              for (let bx = -blockR; bx <= blockR; bx += 2) {
                sumC += curr[row2 + cx + bx + dx];
              }
            }
            const meanDiff = meanP - sumC / Math.max(1, cntP);
            let sad = 0;
            for (let by = -blockR; by <= blockR; by += 2) {
              const row1 = (cy + by) * w;
              const row2 = (cy + by + dy) * w;
              for (let bx = -blockR; bx <= blockR; bx += 2) {
                sad += Math.abs(prev[row1 + cx + bx] - curr[row2 + cx + bx + dx] - meanDiff);
              }
            }
            if (dx === 0 && dy === 0) zeroSad = sad;
            const candNorm = dx * dx + dy * dy;
            const bestNorm = bestDx * bestDx + bestDy * bestDy;
            // Minimum-norm tie-breaker prevents 1D cracks & smooth glass from picking (-4,-4) aperture slides!
            if (sad < bestSad - 3 || (sad <= bestSad + 3 && candNorm < bestNorm)) {
              bestSad = Math.min(bestSad, sad);
              bestDx = dx;
              bestDy = dy;
            }
          }
        }

        if (bestSad <= zeroSad * 0.97 || zeroSad - bestSad > 14 || (bestDx === 0 && bestDy === 0)) {
          obs.push({
            ox: cx - w * 0.5,
            oy: cy - w * 0.5,
            dx: bestDx,
            dy: bestDy,
            is1DCrack,
            nx,
            ny,
          });
        }
      }
    }

    const isGlassCandidate = lowTextureCount >= 7;
    const isCrackedCandidate = crackLineCount >= 2;

    if (obs.length < 3) {
      return {
        dispersion: 0,
        scaleFactor: 1.0,
        meanShiftPx: 0,
        slopeShearX: 0,
        slopeShearY: 0,
        surfaceKind: isGlassCandidate ? 'glass' : isCrackedCandidate ? 'cracked' : 'flat',
      };
    }

    // Solve Aperture-Free 2D Translation (meanDx, meanDy) using Normal-Flow Tensor:
    // 2D corners contribute full I_2x2; 1D cracks contribute strictly normal outer-product n*n^T!
    let m00 = 0.01;
    let m01 = 0;
    let m11 = 0.01;
    let rhsX = 0;
    let rhsY = 0;
    for (const o of obs) {
      if (o.is1DCrack) {
        const vn = o.nx * o.dx + o.ny * o.dy;
        m00 += o.nx * o.nx;
        m01 += o.nx * o.ny;
        m11 += o.ny * o.ny;
        rhsX += o.nx * vn;
        rhsY += o.ny * vn;
      } else {
        m00 += 1;
        m11 += 1;
        rhsX += o.dx;
        rhsY += o.dy;
      }
    }
    const detM = m00 * m11 - m01 * m01;
    const meanDx = Math.abs(detM) > 1e-5 ? (m11 * rhsX - m01 * rhsY) / detM : 0;
    const meanDy = Math.abs(detM) > 1e-5 ? (m00 * rhsY - m01 * rhsX) / detM : 0;
    const meanShiftPx = Math.hypot(meanDx, meanDy);

    // Physical planar foreshortening bound: real sloped planes scale affine shear proportionally to camera motion,
    // whereas opposing split-depth cliffs (top +3px, bottom -3px -> meanShiftPx ~ 0) have zero net motion!
    const maxAffineGrad = Math.min(0.11, 0.055 * meanShiftPx + 0.010);

    let uParams = [meanDx, 0, 0];
    let vParams = [meanDy, 0, 0];

    const cornerObs = obs.filter((o) => !o.is1DCrack);
    if (cornerObs.length >= 5) {
      const ATA = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      const ATu = [0, 0, 0];
      const ATv = [0, 0, 0];

      for (const o of cornerObs) {
        const r = [1, o.ox, o.oy];
        for (let i = 0; i < 3; i++) {
          ATu[i] += r[i] * o.dx;
          ATv[i] += r[i] * o.dy;
          for (let j = 0; j < 3; j++) {
            ATA[i][j] += r[i] * r[j];
          }
        }
      }
      ATA[1][1] += 24;
      ATA[2][2] += 24;

      const solU = solve3x3(ATA, ATu);
      const solV = solve3x3(ATA, ATv);
      if (solU && solV) {
        uParams = [
          solU[0],
          THREE.MathUtils.clamp(solU[1], -maxAffineGrad, maxAffineGrad),
          THREE.MathUtils.clamp(solU[2], -maxAffineGrad, maxAffineGrad),
        ];
        vParams = [
          solV[0],
          THREE.MathUtils.clamp(solV[1], -maxAffineGrad, maxAffineGrad),
          THREE.MathUtils.clamp(solV[2], -maxAffineGrad, maxAffineGrad),
        ];
      }
    }

    const devs = [];
    for (const o of obs) {
      const predDx = uParams[0] + uParams[1] * o.ox + uParams[2] * o.oy;
      const predDy = vParams[0] + vParams[1] * o.ox + vParams[2] * o.oy;
      const ex = o.dx - predDx;
      const ey = o.dy - predDy;
      // On 1D cracks/grooves, measure strictly perpendicular to the crack (eliminates aperture slip!)
      const err = o.is1DCrack ? Math.abs(ex * o.nx + ey * o.ny) : Math.hypot(ex, ey);
      devs.push(err);
    }

    devs.sort((a, b) => a - b);
    // On glass sheets (many smooth transparent cells), ignore isolated specular glare outliers;
    // on fully textured scenes, use upper-decile/max residual so split-depth cliffs reject sharply.
    const idx =
      lowTextureCount >= 3
        ? Math.min(devs.length - 1, Math.floor(devs.length * 0.7))
        : devs.length - 1;
    const dispersion = devs[idx];

    const divScale = 0.5 * (uParams[1] + vParams[2]);
    const scaleFactor = THREE.MathUtils.clamp(1 + divScale, 0.88, 1.14);
    const hasSlopeGradient = Math.hypot(uParams[2], vParams[1], uParams[1] - vParams[2]) > 0.028;

    let surfaceKind = 'flat';
    if (isGlassCandidate) surfaceKind = 'glass';
    else if (isCrackedCandidate) surfaceKind = 'cracked';
    else if (hasSlopeGradient) surfaceKind = 'sloped';

    return {
      dispersion,
      scaleFactor,
      meanShiftPx,
      slopeShearX: uParams[1] - vParams[2],
      slopeShearY: uParams[2] + vParams[1],
      surfaceKind,
    };
  }

  /**
   * Distinguish a TRUE table-to-abyss cliff drop-off (one side textured bright tabletop,
   * other side pitch-black < 28 void with near-zero texture) from:
   *  - Glass sheets with window reflections / highlights
   *  - Cracked / veined / shadowed stone or wood surfaces
   */
  _measureQuadBalance(buf, w) {
    const qMeans = [];
    const qStds = [];
    const half = w >> 1;

    for (let qy = 0; qy < 2; qy++) {
      for (let qx = 0; qx < 2; qx++) {
        const y0 = qy * half + 4;
        const y1 = (qy + 1) * half - 4;
        const x0 = qx * half + 4;
        const x1 = (qx + 1) * half - 4;
        let s = 0;
        let s2 = 0;
        let specularCount = 0;
        let cnt = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * w;
          for (let x = x0; x < x1; x++) {
            const v = buf[row + x];
            s += v;
            s2 += v * v;
            if (v >= 235) specularCount++;
            cnt++;
          }
        }
        const m = s / Math.max(1, cnt);
        qMeans.push(m);
        qStds.push(Math.sqrt(Math.max(0, s2 / Math.max(1, cnt) - m * m)));
        void specularCount;
      }
    }

    const minM = Math.min(...qMeans);
    const maxM = Math.max(...qMeans);
    const minS = Math.min(...qStds);
    const maxS = Math.max(...qStds);

    const meanJump = maxM - minM;
    const stdRatio = maxS / Math.max(2, minS);
    // True cliff edge ONLY when half the ROI drops into a pitch-dark (<28), completely flat (<2.2 std) abyss
    // while the other half is bright (>145). Glass glare & surface cracks have minM >= 28 or texture on both sides!
    const isAbyssCliff = minM < 28 && minS < 2.2 && meanJump > 120 && stdRatio > 4.0;
    return { meanJump, stdRatio, isAbyssCliff };
  }

  analyzeLumaBuffer(lumaArr, { cameraWorldQuat, hasGyro = false, downDot = 0.7 } = {}, dtMs = 65) {
    const n = this.currLuma.length;
    this.currLuma.set(lumaArr);

    let sum = 0;
    let sumSq = 0;
    let diffSum = 0;

    for (let i = 0; i < n; i++) {
      const y = this.currLuma[i];
      sum += y;
      sumSq += y * y;
      if (this.prevLuma) {
        diffSum += Math.abs(y - this.prevLuma[i]);
      }
    }

    const meanLuma = sum / n;
    const stdLuma = Math.sqrt(Math.max(0, sumSq / n - meanLuma * meanLuma));
    const motionDelta = this.prevLuma ? diffSum / n : 3;
    const quadBalance = this._measureQuadBalance(this.currLuma, this.patchSize);

    let planarDispersion = 0;
    let scaleFactor = 1.0;
    let meanShiftPx = 0;
    let surfaceKind = 'flat';
    let slopeShearX = 0;
    let slopeShearY = 0;

    if (this.prevLuma) {
      const coh = this._measurePlanarCoherence(this.prevLuma, this.currLuma, this.patchSize);
      planarDispersion = coh.dispersion;
      scaleFactor = coh.scaleFactor;
      meanShiftPx = coh.meanShiftPx;
      surfaceKind = coh.surfaceKind;
      slopeShearX = coh.slopeShearX;
      slopeShearY = coh.slopeShearY;
      this.emaDispersion = this.hasDispersion
        ? this.emaDispersion * 0.45 + planarDispersion * 0.55
        : planarDispersion;
      this.hasDispersion = true;
    } else {
      this.prevLuma = new Uint8Array(n);
    }
    this.prevLuma.set(this.currLuma);

    return this._evaluateSignals(
      {
        meanLuma,
        stdLuma,
        motionDelta,
        planarDispersion: this.emaDispersion,
        scaleFactor,
        meanShiftPx,
        isAbyssCliff: quadBalance.isAbyssCliff,
        surfaceKind,
        slopeShearX,
        slopeShearY,
        cameraWorldQuat,
        hasGyro,
        downDot,
      },
      dtMs
    );
  }

  _evaluateSignals(
    {
      meanLuma,
      stdLuma,
      motionDelta,
      planarDispersion,
      scaleFactor = 1.0,
      meanShiftPx = 0,
      isAbyssCliff = false,
      surfaceKind = 'flat',
      slopeShearX = 0,
      slopeShearY = 0,
      cameraWorldQuat,
      hasGyro,
      downDot,
    },
    dtMs
  ) {
    let gyroSpeedRadSec = 0;
    if (hasGyro && cameraWorldQuat) {
      if (this.hasPrevGyro && dtMs > 0) {
        const ang = cameraWorldQuat.angleTo(this.prevGyroQuat);
        gyroSpeedRadSec = ang / (dtMs * 0.001);
      }
      this.prevGyroQuat.copy(cameraWorldQuat);
      this.hasPrevGyro = true;
    }

    // Allow clear/dark-tinted glass (down to luma 10) while still rejecting a covered pitch-black lens
    const lightingOk = meanLuma >= 10 && !(stdLuma < 0.9 && meanLuma < 18);
    // Allow steep sloped ramps, lecterns, cushions & shallow glass views (downDot >= -0.05 = up to ~93° from vertical!)
    // while still rejecting upward ceiling aim (e.g. downDot = -0.5)
    const tiltOk = !hasGyro || downDot >= -0.05;
    // Slightly wider motion tolerance for shimmering reflections on glass sheets
    const maxMotion = surfaceKind === 'glass' ? 11.0 : hasGyro ? 9.5 : 7.5;
    const steadyOk = motionDelta < maxMotion && gyroSpeedRadSec < 0.62;
    const planarOk = planarDispersion < 1.95;
    const surfaceContinuous = !isAbyssCliff;

    const dtSec = dtMs * 0.001;
    let reason = 'scanning';

    if (!lightingOk) {
      this.confidence = Math.max(0, this.confidence - dtSec * 1.4);
      reason = 'dark';
    } else if (!tiltOk) {
      this.confidence = Math.max(0, this.confidence - dtSec * 1.8);
      reason = 'tilt';
    } else if (!surfaceContinuous) {
      this.confidence = Math.max(0, this.confidence - dtSec * 0.9);
      reason = 'edge';
    } else if (!planarOk && gyroSpeedRadSec < 0.65) {
      this.confidence = Math.max(0, this.confidence - dtSec * 0.85);
      reason = 'uneven';
    } else if (!steadyOk) {
      const bleed = this.isLocked ? 0.45 : 0.85;
      this.confidence = Math.max(0, this.confidence - dtSec * bleed);
      reason = 'moving';
    } else {
      // Fast confident lock (~0.55s) across flat, glass, cracked, and sloped planes
      const gain = surfaceKind === 'cracked' ? 1.75 : surfaceKind === 'glass' ? 1.65 : 1.6;
      this.confidence = Math.min(1, this.confidence + dtSec * gain);
    }

    if (!this.isLocked && this.confidence >= 0.96) {
      this.isLocked = true;
    } else if (
      this.isLocked &&
      (!lightingOk || (hasGyro && downDot < -0.15) || this.confidence < 0.25)
    ) {
      this.isLocked = false;
    }

    if (this.isLocked) {
      reason = 'ready';
    }

    this.lastResult = {
      ready: this.isLocked,
      confidence: this.confidence,
      reason,
      downDot,
      meanLuma,
      motionDelta,
      planarDispersion,
      scaleFactor,
      meanShiftPx,
      surfaceKind,
      slopeShearX,
      slopeShearY,
      dtSec,
    };
    return this.lastResult;
  }

  analyze(videoEl, { cameraWorldQuat, hasGyro = false, downDot = 0.7 } = {}, nowMs = performance.now()) {
    const dtMs = this.lastSampleMs > 0 ? Math.min(200, nowMs - this.lastSampleMs) : 65;
    if (nowMs - this.lastSampleMs < 55 && this.lastSampleMs > 0) {
      return this.lastResult;
    }
    this.lastSampleMs = nowMs;

    if (this.ctx && videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      const vw = videoEl.videoWidth;
      const vh = videoEl.videoHeight;
      const roiSpan = Math.round(Math.min(vw, vh) * 0.48);
      const sx = Math.max(0, Math.floor((vw - roiSpan) * 0.5));
      const sy = Math.max(0, Math.floor((vh - roiSpan) * 0.5));

      this.ctx.drawImage(videoEl, sx, sy, roiSpan, roiSpan, 0, 0, this.patchSize, this.patchSize);
      const rgba = this.ctx.getImageData(0, 0, this.patchSize, this.patchSize).data;

      const buf = new Uint8Array(this.patchSize * this.patchSize);
      for (let i = 0, p = 0; i < buf.length; i++, p += 4) {
        buf[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
      }
      return this.analyzeLumaBuffer(buf, { cameraWorldQuat, hasGyro, downDot }, dtMs);
    }

    return this._evaluateSignals(
      {
        meanLuma: 128,
        stdLuma: 18,
        motionDelta: 2,
        planarDispersion: 0,
        cameraWorldQuat,
        hasGyro,
        downDot,
      },
      dtMs
    );
  }
}

/**
 * Estimates continuous metric distance & slope orientation from camera to the active surface plane
 * across flat, glass, cracked, and sloped surfaces.
 */
export class SurfacePlaneEstimator {
  constructor({
    defaultHeightMeters = 0.42,
    minHeightMeters = 0.22,
    maxHeightMeters = 0.72,
    minHitDistance = 0.26,
    maxHitDistance = 0.95,
  } = {}) {
    this.defaultHeightMeters = defaultHeightMeters;
    this.minHeightMeters = minHeightMeters;
    this.maxHeightMeters = maxHeightMeters;
    this.minHitDistance = minHitDistance;
    this.maxHitDistance = maxHitDistance;

    this.surfaceY = -defaultHeightMeters;
    this.planeHeightMeters = defaultHeightMeters;
    this.lastHitDistance = defaultHeightMeters;
    this.surfaceNormal = new THREE.Vector3(0, 1, 0);
    this._qrWorldTmp = new THREE.Vector3();
    this._camFwdTmp = new THREE.Vector3();
  }

  reset(heightMeters = this.defaultHeightMeters) {
    const h = THREE.MathUtils.clamp(heightMeters, this.minHeightMeters, this.maxHeightMeters);
    this.surfaceY = -h;
    this.planeHeightMeters = h;
    this.lastHitDistance = THREE.MathUtils.clamp(h, this.minHitDistance, this.maxHitDistance);
    this.surfaceNormal.set(0, 1, 0);
  }

  calibrateFromQRPose(qrCamPos, cameraWorldQuat = null) {
    if (!qrCamPos) {
      this.reset();
      return this.planeHeightMeters;
    }
    this._qrWorldTmp.copy(qrCamPos);
    if (cameraWorldQuat) {
      this._qrWorldTmp.applyQuaternion(cameraWorldQuat);
    }
    const verticalDrop = -this._qrWorldTmp.y;
    const h =
      verticalDrop >= 0.20
        ? THREE.MathUtils.clamp(verticalDrop, this.minHeightMeters, 0.68)
        : THREE.MathUtils.clamp(qrCamPos.length() * 1.1, 0.36, 0.58);

    this.surfaceY = -h;
    this.planeHeightMeters = h;
    this.lastHitDistance = THREE.MathUtils.clamp(qrCamPos.length(), this.minHitDistance, this.maxHitDistance);
    return h;
  }

  update({
    downDot = 0.7,
    hasGyro = true,
    cameraWorldPos = null,
    cameraWorldQuat = null,
    scaleFactor = 1.0,
    vioScaleFactor = 1.0,
    meanShiftPx = 0,
    slopeShearX = 0,
    slopeShearY = 0,
    focalPx = 420,
    linearSpeedMps = 0,
    reason = 'scanning',
    dtSec = 0.033,
  } = {}) {
    const camY = cameraWorldPos ? cameraWorldPos.y : 0;
    let clearance = THREE.MathUtils.clamp(
      camY - this.surfaceY,
      this.minHeightMeters,
      this.maxHeightMeters
    );

    const surfaceUsable = reason !== 'dark' && reason !== 'edge' && reason !== 'tilt';
    if (surfaceUsable) {
      const looming =
        Math.abs(scaleFactor - 1.0) >= Math.abs(vioScaleFactor - 1.0)
          ? scaleFactor
          : vioScaleFactor;
      if (Math.abs(looming - 1.0) > 0.004 && Math.abs(looming - 1.0) < 0.14) {
        const dampedLoom = 1.0 + (looming - 1.0) * 0.65;
        clearance = THREE.MathUtils.clamp(
          clearance / THREE.MathUtils.clamp(dampedLoom, 0.91, 1.09),
          this.minHeightMeters,
          this.maxHeightMeters
        );
      }

      if (
        linearSpeedMps > 0.06 &&
        linearSpeedMps < 0.85 &&
        meanShiftPx > 0.35 &&
        focalPx > 60 &&
        dtSec > 0
      ) {
        const flowRadPerSec = meanShiftPx / focalPx / Math.max(0.016, dtSec);
        if (flowRadPerSec >= 0.05 && flowRadPerSec <= 2.2) {
          const metricDist = THREE.MathUtils.clamp(
            linearSpeedMps / flowRadPerSec,
            this.minHitDistance,
            this.maxHitDistance
          );
          const obsHeight = THREE.MathUtils.clamp(
            metricDist * Math.max(0.25, downDot),
            this.minHeightMeters,
            this.maxHeightMeters
          );
          clearance = clearance * 0.93 + obsHeight * 0.07;
        }
      }

      // Adapt surface normal smoothly on steep sloped surfaces or near-horizontal ramps
      if (hasGyro && cameraWorldQuat && downDot < 0.32) {
        this._camFwdTmp.set(0, 0, -1).applyQuaternion(cameraWorldQuat).normalize();
        // Tilt normal gently toward viewer when aiming at a steep inclined ramp/stand
        const rampNormal = new THREE.Vector3(
          -this._camFwdTmp.x * 0.55 + slopeShearX * 1.5,
          0.82,
          -this._camFwdTmp.z * 0.55 + slopeShearY * 1.5
        ).normalize();
        this.surfaceNormal.lerp(rampNormal, 0.18).normalize();
      } else {
        const targetNorm = new THREE.Vector3(
          THREE.MathUtils.clamp(slopeShearX * 1.4, -0.45, 0.45),
          1.0,
          THREE.MathUtils.clamp(slopeShearY * 1.4, -0.45, 0.45)
        ).normalize();
        this.surfaceNormal.lerp(targetNorm, 0.12).normalize();
      }
    }

    this.surfaceY = camY - clearance;
    this.planeHeightMeters = clearance;

    const effDown = hasGyro ? Math.max(0.16, downDot) : Math.max(0.35, downDot);
    const targetHit = THREE.MathUtils.clamp(
      clearance / effDown,
      this.minHitDistance,
      this.maxHitDistance
    );
    this.lastHitDistance = this.lastHitDistance * 0.62 + targetHit * 0.38;

    return {
      planeHeightMeters: this.planeHeightMeters,
      surfaceY: this.surfaceY,
      hitDistance: this.lastHitDistance,
      surfaceNormal: this.surfaceNormal,
    };
  }
}
