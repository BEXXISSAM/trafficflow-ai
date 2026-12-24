import type { DetectorSnapshot } from './types';

/**
 * Browser-compatible port of src/ml/predictor.py (ArrivalPredictor v2).
 * Maintains the exact 4-step rolling detector lag buffer (t, t-5s, t-10s, t-15s)
 * and L1 noise threshold filter (>= noiseThreshold pax). Replaces the native Python
 * LightGBM joblib artifact with an in-memory lag-trend estimator over the same features.
 */
export class ArrivalPredictor {
  private readonly noiseThreshold: number;
  private readonly history = new Map<string, DetectorSnapshot[]>();

  constructor(noiseThreshold = 2.0) {
    this.noiseThreshold = noiseThreshold;
  }

  reset(): void {
    this.history.clear();
  }

  updateAndPredict(snapshots: DetectorSnapshot[]): Record<string, number> {
    const out: Record<string, number> = {};

    for (const snap of snapshots) {
      let buf = this.history.get(snap.detId);
      if (!buf) {
        buf = [];
        this.history.set(snap.detId, buf);
      }
      buf.push(snap);
      if (buf.length > 4) {
        buf.shift();
      }

      const len = buf.length;
      const s0 = buf[len - 1];
      const s1 = len >= 2 ? buf[len - 2] : buf[0];
      const s2 = len >= 3 ? buf[len - 3] : buf[0];
      const s3 = len >= 4 ? buf[len - 4] : buf[0];

      // Lagged passenger momentum + upstream transit arrival anticipation
      const shortDelta = s0.passengers - s1.passengers;
      const longDelta = (s0.passengers - s3.passengers) / 3;
      const rollingAvg = (s0.passengers + s1.passengers + s2.passengers + s3.passengers) / 4;
      const flowFactor = s0.meanSpeed > 0.5 ? Math.min(1.4, 0.25 + s0.occupancy / 100) : 0.1;
      const transitBoost = s0.tramCount * 24 + s0.busCount * 10;

      const rawPred = Math.max(
        0,
        0.58 * s0.passengers +
          0.42 * rollingAvg +
          0.45 * Math.max(0, shortDelta) +
          0.35 * Math.max(0, longDelta) +
          flowFactor * s0.vehCount * 1.4 +
          transitBoost,
      );

      out[snap.detId] = rawPred < this.noiseThreshold ? 0.0 : rawPred;
    }

    return out;
  }
}
