import { ArrivalPredictor } from './predictor';
import { SimulatedAnnealingController, createSeededRng } from './solver';
import {
  PASSENGER_WEIGHTS,
  type BostonNetworkData,
  type ControlMode,
  type DetectorSnapshot,
  type LaneState,
  type NetworkEdge,
  type SimMetrics,
  type SimPoint,
  type SimTlsState,
  type SimVehicle,
  type VehicleClass,
} from './types';

export interface SimConfig {
  mode: ControlMode;
  seed: number;
  scale: number;
  maxSteps: number;
  decisionInterval: number;
  switchPenalty: number;
  noiseThreshold: number;
  minGreen: number;
  maxGreen: number;
  yellowDuration: number;
}

function interpolatePoint(pts: [number, number][], ratio: number): [number, number] {
  if (pts.length === 0) return [0, 0];
  if (pts.length === 1) return pts[0];
  const r = Math.max(0, Math.min(1, ratio));
  const scaled = r * (pts.length - 1);
  const idx = Math.min(pts.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = pts[idx];
  const b = pts[idx + 1];
  return [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
}

export class BostonTrafficSimulator {
  private readonly network: BostonNetworkData;
  private readonly carEdges: number[] = [];
  private readonly busEdges: number[] = [];
  private readonly tramEdges: number[] = [];
  private readonly outgoingByNode = new Map<string, number[]>();
  private readonly outgoingRailByNode = new Map<string, number[]>();
  private readonly edgeToTls = new Map<string, number>();
  private readonly edgeDetectors = new Map<string, string[]>();
  private readonly tlsDetectors = new Map<string, string[]>();
  private readonly tlsGreenEdges = new Map<string, Map<number, Set<string>>>();

  private rng = createSeededRng(42);
  private predictor = new ArrivalPredictor(2.0);
  private solver = new SimulatedAnnealingController(40, 500, 0.9, 42);

  public config: SimConfig;
  public stepCount = 0;
  public vehicles: SimVehicle[] = [];
  public tlsStates: SimTlsState[] = [];
  public history: SimPoint[] = [];
  public detectorLoad = new Map<string, number>();

  private linearPersonDelay = 0;
  private quadPersonDelay = 0;
  private totalCo2Mg = 0;
  private waitSum: Record<VehicleClass, number> = { passenger: 0, bus: 0, tram: 0 };
  private waitCount: Record<VehicleClass, number> = { passenger: 0, bus: 0, tram: 0 };
  private nextVehicleId = 1;
  private phaseSwitches = 0;

  constructor(network: BostonNetworkData, config: SimConfig) {
    this.network = network;
    this.config = { ...config };
    this.indexNetwork();
    this.reset(config);
  }

  private indexNetwork(): void {
    this.network.edges.forEach((edge: NetworkEdge, idx: number) => {
      const isRail = edge.ty.startsWith('rail_');
      if (isRail) {
        this.tramEdges.push(idx);
        const list = this.outgoingRailByNode.get(edge.f) ?? [];
        list.push(idx);
        this.outgoingRailByNode.set(edge.f, list);
      } else {
        this.carEdges.push(idx);
        if (['trunk', 'primary', 'secondary', 'tertiary', 'busway'].some((t) => edge.ty.startsWith(t))) {
          this.busEdges.push(idx);
        }
        const list = this.outgoingByNode.get(edge.f) ?? [];
        list.push(idx);
        this.outgoingByNode.set(edge.f, list);
      }
    });

    const tlsIdxById = new Map<string, number>();
    this.network.tls.forEach((t, i) => {
      tlsIdxById.set(t.id, i);
      this.tlsDetectors.set(t.id, []);
    });

    // Map edges ending near a TLS node to that TLS so signals genuinely govern vehicles
    this.network.edges.forEach((edge, eIdx) => {
      const end = edge.p[edge.p.length - 1];
      if (!end) return;
      let bestIdx = -1;
      let bestDist = 75;
      for (let i = 0; i < this.network.tls.length; i++) {
        const t = this.network.tls[i];
        const d = Math.hypot(end[0] - t.x, end[1] - t.y);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        this.edgeToTls.set(edge.id, bestIdx);
      }
    });

    // Index detectors by edge and TLS
    for (const det of this.network.detectors) {
      const dList = this.edgeDetectors.get(det.edge) ?? [];
      dList.push(det.id);
      this.edgeDetectors.set(det.edge, dList);

      const tList = this.tlsDetectors.get(det.tl);
      if (tList) {
        tList.push(det.id);
      }
    }

    // Partition each TLS's approaching edges across its green phases deterministically by angle
    for (const t of this.network.tls) {
      const phaseMap = new Map<number, Set<string>>();
      t.greenPhases.forEach((gp) => phaseMap.set(gp.idx, new Set<string>()));

      const approaching: { edgeId: string; angle: number; isRail: boolean }[] = [];
      for (const [edgeId, tlsIdx] of this.edgeToTls.entries()) {
        if (this.network.tls[tlsIdx]?.id === t.id) {
          const edge = this.network.edges.find((e) => e.id === edgeId);
          if (!edge || edge.p.length < 2) continue;
          const pPrev = edge.p[edge.p.length - 2];
          const pEnd = edge.p[edge.p.length - 1];
          const angle = Math.atan2(pEnd[1] - pPrev[1], pEnd[0] - pPrev[0]);
          approaching.push({ edgeId, angle, isRail: edge.ty.startsWith('rail_') });
        }
      }

      // First try exact lane mappings from SUMO if they match our edges
      let assignedFromSumo = 0;
      for (const gp of t.greenPhases) {
        const set = phaseMap.get(gp.idx)!;
        for (const lane of gp.lanes) {
          const edgeId = lane.replace(/_\d+$/, '');
          if (this.edgeToTls.has(edgeId)) {
            set.add(edgeId);
            assignedFromSumo++;
          }
        }
      }

      // Ensure every approaching edge belongs to at least one green phase
      if (t.greenPhases.length >= 2 && (assignedFromSumo === 0 || approaching.length > 0)) {
        const count = t.greenPhases.length;
        for (const item of approaching) {
          let already = false;
          for (const set of phaseMap.values()) {
            if (set.has(item.edgeId)) {
              already = true;
              break;
            }
          }
          if (!already) {
            // Group perpendicular directions cleanly into opposing phases
            const norm = ((item.angle + Math.PI) / Math.PI) % 2; // [0, 2)
            const bucket = Math.floor((norm / 2) * count) % count;
            phaseMap.get(t.greenPhases[bucket].idx)!.add(item.edgeId);
          }
        }
      }

      this.tlsGreenEdges.set(t.id, phaseMap);
    }
  }

  reset(config?: Partial<SimConfig>): void {
    if (config) {
      this.config = { ...this.config, ...config };
    }
    this.rng = createSeededRng(this.config.seed);
    this.predictor = new ArrivalPredictor(this.config.noiseThreshold);
    this.solver = new SimulatedAnnealingController(40, 500, 0.9, this.config.seed);
    this.stepCount = 0;
    this.vehicles = [];
    this.history = [];
    this.detectorLoad.clear();
    this.linearPersonDelay = 0;
    this.quadPersonDelay = 0;
    this.totalCo2Mg = 0;
    this.waitSum = { passenger: 0, bus: 0, tram: 0 };
    this.waitCount = { passenger: 0, bus: 0, tram: 0 };
    this.nextVehicleId = 1;
    this.phaseSwitches = 0;

    this.tlsStates = this.network.tls.map((t, i) => ({
      id: t.id,
      label: t.label,
      x: t.x,
      y: t.y,
      greenPhases: t.greenPhases,
      currentGreenPos: i % t.greenPhases.length,
      targetGreenPos: i % t.greenPhases.length,
      timeInPhase: Math.floor(this.rng() * 12),
      inYellow: false,
      lastCost: 0,
      switches: 0,
      servedPax: 0,
      queuedPax: 0,
      transitWaiting: false,
    }));

    // Seed initial vehicles across the network so the canvas is lively at frame 0
    const initialCars = Math.round(95 * this.config.scale);
    const initialBuses = Math.max(4, Math.round(14 * this.config.scale));
    const initialTrams = Math.max(3, Math.round(8 * this.config.scale));

    for (let i = 0; i < initialCars; i++) this.spawnVehicle('passenger', true);
    for (let i = 0; i < initialBuses; i++) this.spawnVehicle('bus', true);
    for (let i = 0; i < initialTrams; i++) this.spawnVehicle('tram', true);
  }

  private spawnVehicle(vclass: VehicleClass, randomPos = false): void {
    const pool =
      vclass === 'tram' && this.tramEdges.length > 0
        ? this.tramEdges
        : vclass === 'bus' && this.busEdges.length > 0
          ? this.busEdges
          : this.carEdges;

    if (pool.length === 0) return;
    const edgeIdx = pool[Math.floor(this.rng() * pool.length)];
    const edge = this.network.edges[edgeIdx];
    const pos = randomPos ? this.rng() * edge.len : 0;
    const [x, y] = interpolatePoint(edge.p, edge.len > 0 ? pos / edge.len : 0);

    this.vehicles.push({
      id: `${vclass[0]}${this.nextVehicleId++}`,
      vclass,
      edgeIdx,
      pos,
      speed: edge.sp * (vclass === 'tram' ? 0.72 : vclass === 'bus' ? 0.8 : 0.92),
      waitSec: 0,
      pax: PASSENGER_WEIGHTS[vclass],
      x,
      y,
    });
  }

  private isEdgeGreen(edgeId: string): boolean {
    const tlsIdx = this.edgeToTls.get(edgeId);
    if (tlsIdx === undefined) return true;
    const tls = this.tlsStates[tlsIdx];
    if (!tls || tls.inYellow) return false;
    const activePhase = tls.greenPhases[tls.currentGreenPos];
    if (!activePhase) return true;
    const phaseMap = this.tlsGreenEdges.get(tls.id);
    const greenSet = phaseMap?.get(activePhase.idx);
    if (!greenSet || greenSet.size === 0) return true;
    return greenSet.has(edgeId);
  }

  step(): void {
    this.stepCount += 1;

    // 1. Spawn demand based on scale (matches Boston ratios: cars >> buses > trams)
    const maxCars = Math.round(135 * this.config.scale);
    const maxBuses = Math.round(20 * this.config.scale);
    const maxTrams = Math.round(10 * this.config.scale);
    let cCnt = 0;
    let bCnt = 0;
    let tCnt = 0;
    for (const v of this.vehicles) {
      if (v.vclass === 'passenger') cCnt++;
      else if (v.vclass === 'bus') bCnt++;
      else tCnt++;
    }
    if (cCnt < maxCars && this.rng() < 0.45 * this.config.scale) this.spawnVehicle('passenger');
    if (bCnt < maxBuses && this.rng() < 0.08 * this.config.scale) this.spawnVehicle('bus');
    if (tCnt < maxTrams && this.rng() < 0.04 * this.config.scale) this.spawnVehicle('tram');

    // 2. Step traffic signal timers (yellow -> green transitions & fixed-time baseline)
    for (const tls of this.tlsStates) {
      tls.timeInPhase += 1;
      if (tls.inYellow && tls.timeInPhase >= this.config.yellowDuration) {
        tls.currentGreenPos = tls.targetGreenPos;
        tls.inYellow = false;
        tls.timeInPhase = 0;
      } else if (this.config.mode === 'baseline' && !tls.inYellow) {
        const dur = Math.max(15, Math.min(48, tls.greenPhases[tls.currentGreenPos]?.duration ?? 32));
        if (tls.timeInPhase >= dur) {
          tls.targetGreenPos = (tls.currentGreenPos + 1) % tls.greenPhases.length;
          tls.inYellow = true;
          tls.timeInPhase = 0;
          tls.switches += 1;
          this.phaseSwitches += 1;
        }
      }
      tls.queuedPax = 0;
      tls.servedPax = 0;
      tls.transitWaiting = false;
    }

    // 3. Move vehicles along edges, stopping for red/yellow lights near the stop line
    const edgeQueueCount = new Map<number, number>();
    for (const v of this.vehicles) {
      const edge = this.network.edges[v.edgeIdx];
      const distToEnd = edge.len - v.pos;
      const green = this.isEdgeGreen(edge.id);
      const qCount = edgeQueueCount.get(v.edgeIdx) ?? 0;
      const stopZone = 14 + qCount * 6.5;

      const mustStop = !green && distToEnd <= stopZone;
      const targetSpeed = edge.sp * (v.vclass === 'tram' ? 0.72 : v.vclass === 'bus' ? 0.8 : 0.92);

      if (mustStop) {
        v.speed = Math.max(0, v.speed - 3.0);
        if (v.speed < 0.2) v.speed = 0;
        v.waitSec += 1;
        edgeQueueCount.set(v.edgeIdx, qCount + 1);
      } else {
        v.speed = Math.min(targetSpeed, v.speed + 2.2);
        v.pos += v.speed;
        if (v.speed >= 0.5) {
          v.waitSec = Math.max(0, v.waitSec - 0.5);
        }
      }

      // Advance to connected outgoing edge on arrival
      if (v.pos >= edge.len) {
        v.pos = 0;
        v.waitSec = 0;
        const outgoingMap = v.vclass === 'tram' ? this.outgoingRailByNode : this.outgoingByNode;
        const candidates = outgoingMap.get(edge.t);
        if (candidates && candidates.length > 0) {
          v.edgeIdx = candidates[Math.floor(this.rng() * candidates.length)];
        } else {
          const fallback =
            v.vclass === 'tram' && this.tramEdges.length > 0
              ? this.tramEdges
              : v.vclass === 'bus' && this.busEdges.length > 0
                ? this.busEdges
                : this.carEdges;
          v.edgeIdx = fallback[Math.floor(this.rng() * fallback.length)];
        }
      }

      const activeEdge = this.network.edges[v.edgeIdx];
      const [nx, ny] = interpolatePoint(activeEdge.p, activeEdge.len > 0 ? v.pos / activeEdge.len : 0);
      v.x = nx;
      v.y = ny;

      // Accumulate global performance metrics (matching main.py)
      if (v.speed < 0.1) {
        this.linearPersonDelay += v.pax;
        this.quadPersonDelay += v.pax * v.waitSec * v.waitSec;
        this.waitSum[v.vclass] += v.waitSec;
        this.waitCount[v.vclass] += 1;
        // Idling emission (mg/s)
        this.totalCo2Mg += v.vclass === 'bus' ? 2800 : v.vclass === 'tram' ? 400 : 1200;
      } else {
        // Moving emission (mg/s)
        this.totalCo2Mg += v.vclass === 'bus' ? 3800 : v.vclass === 'tram' ? 600 : 1850;
      }

      // Attribute vehicle load to governing TLS
      const tlsIdx = this.edgeToTls.get(activeEdge.id);
      if (tlsIdx !== undefined) {
        const tls = this.tlsStates[tlsIdx];
        if (v.speed < 0.1) {
          tls.queuedPax += v.pax;
          if (v.vclass !== 'passenger') tls.transitWaiting = true;
        } else {
          tls.servedPax += v.pax;
        }
      }
    }

    // 4. Build detector & lane state snapshot on decision intervals
    const doDecision =
      this.config.mode !== 'baseline' && this.stepCount % this.config.decisionInterval === 0;

    if (doDecision) {
      this.detectorLoad.clear();
      const edgeStats = new Map<
        string,
        {
          vehCount: number;
          halting: number;
          speedSum: number;
          busCount: number;
          tramCount: number;
          passengers: number;
          maxWait: number;
        }
      >();

      for (const v of this.vehicles) {
        const edge = this.network.edges[v.edgeIdx];
        const distToEnd = edge.len - v.pos;
        if (distToEnd > 85) continue;
        let st = edgeStats.get(edge.id);
        if (!st) {
          st = { vehCount: 0, halting: 0, speedSum: 0, busCount: 0, tramCount: 0, passengers: 0, maxWait: 0 };
          edgeStats.set(edge.id, st);
        }
        st.vehCount += 1;
        if (v.speed < 0.1) st.halting += 1;
        st.speedSum += v.speed;
        if (v.vclass === 'bus') st.busCount += 1;
        else if (v.vclass === 'tram') st.tramCount += 1;
        st.passengers += v.pax;
        if (v.waitSec > st.maxWait) st.maxWait = v.waitSec;
      }

      const snapshots: DetectorSnapshot[] = [];
      const laneStatesByTls = new Map<string, Record<string, LaneState>>();

      for (const det of this.network.detectors) {
        const st = edgeStats.get(det.edge);
        const pax = st?.passengers ?? 0;
        const vehCount = st?.vehCount ?? 0;
        const halting = st?.halting ?? 0;
        const meanSpeed = st && st.vehCount > 0 ? st.speedSum / st.vehCount : 11.1;
        const occupancy = Math.min(100, (vehCount * 5.5 * 100) / Math.max(10, det.len));

        if (pax > 0) this.detectorLoad.set(det.id, pax);

        snapshots.push({
          detId: det.id,
          tlsId: det.tl,
          tlsPhase: 0,
          vehCount,
          haltingCount: halting,
          occupancy,
          meanSpeed,
          jamLengthM: halting * 5.5,
          busCount: st?.busCount ?? 0,
          tramCount: st?.tramCount ?? 0,
          passengers: pax,
        });

        let local = laneStatesByTls.get(det.tl);
        if (!local) {
          local = {};
          laneStatesByTls.set(det.tl, local);
        }
        if (!local[det.edge]) {
          local[det.edge] = {
            passengers: pax,
            waitSec: st?.maxWait ?? 0,
            predPassengers: pax,
            transitPresent: ((st?.busCount ?? 0) + (st?.tramCount ?? 0)) > 0,
          };
        }
      }

      if (this.config.mode === 'trafficflow') {
        const preds = this.predictor.updateAndPredict(snapshots);
        for (const det of this.network.detectors) {
          const local = laneStatesByTls.get(det.tl);
          if (local && local[det.edge]) {
            local[det.edge].predPassengers = Math.max(
              local[det.edge].predPassengers,
              preds[det.id] ?? 0,
            );
          }
        }
      }

      // Apply control decision per TLS
      for (const tls of this.tlsStates) {
        if (tls.greenPhases.length < 2 || tls.inYellow || tls.timeInPhase < this.config.minGreen) {
          continue;
        }
        const localLanes = laneStatesByTls.get(tls.id);
        const phaseMap = this.tlsGreenEdges.get(tls.id);
        if (!localLanes || !phaseMap || Object.keys(localLanes).length === 0) {
          continue;
        }

        const greenIdxList = tls.greenPhases.map((gp) => gp.idx);
        const currPhaseIdx = tls.greenPhases[tls.currentGreenPos].idx;
        let desiredPhaseIdx = currPhaseIdx;

        if (this.config.mode === 'reactive') {
          let bestScore = -1;
          for (const phIdx of greenIdxList) {
            const greenEdges = phaseMap.get(phIdx) ?? new Set<string>();
            let score = 0;
            for (const eId of greenEdges) {
              score += localLanes[eId]?.passengers ?? 0;
            }
            if (score > bestScore) {
              bestScore = score;
              desiredPhaseIdx = phIdx;
            }
          }
          tls.lastCost = bestScore;
        } else {
          const res = this.solver.selectPhase(greenIdxList, currPhaseIdx, phaseMap, localLanes, {
            switchPenalty: this.config.switchPenalty,
          });
          desiredPhaseIdx = res.phase;
          tls.lastCost = res.cost;
        }

        let desiredPos = tls.greenPhases.findIndex((gp) => gp.idx === desiredPhaseIdx);
        if (desiredPos < 0) desiredPos = tls.currentGreenPos;

        // Enforce max green anti-starvation cap
        if (desiredPos === tls.currentGreenPos && tls.timeInPhase >= this.config.maxGreen) {
          desiredPos = (tls.currentGreenPos + 1) % tls.greenPhases.length;
        }

        if (desiredPos !== tls.currentGreenPos) {
          tls.targetGreenPos = desiredPos;
          tls.inYellow = true;
          tls.timeInPhase = 0;
          tls.switches += 1;
          this.phaseSwitches += 1;
        }
      }
    }

    // Record chart sample every 10 simulation steps
    if (this.stepCount % 10 === 0) {
      const m = this.getMetrics();
      this.history.push({
        step: this.stepCount,
        linearDelayHrs: m.linear_person_delay_hrs,
        quadScore: m.quad_person_delay_score,
        co2Kg: m.co2_kg,
        carWait: m.avg_wait_sec.passenger,
        busWait: m.avg_wait_sec.bus,
        tramWait: m.avg_wait_sec.tram,
        halted: m.haltedVehicles,
      });
      if (this.history.length > 90) {
        this.history.shift();
      }
    }
  }

  getMetrics(): SimMetrics {
    let halted = 0;
    for (const v of this.vehicles) {
      if (v.speed < 0.1) halted++;
    }
    return {
      mode: this.config.mode,
      seed: this.config.seed,
      scale: this.config.scale,
      step: this.stepCount,
      maxSteps: this.config.maxSteps,
      linear_person_delay_hrs: Number((this.linearPersonDelay / 3600.0).toFixed(3)),
      quad_person_delay_score: Number((this.quadPersonDelay / 1e6).toFixed(3)),
      co2_kg: Number((this.totalCo2Mg / 1e6).toFixed(2)),
      avg_wait_sec: {
        passenger: this.waitCount.passenger
          ? Number((this.waitSum.passenger / this.waitCount.passenger).toFixed(2))
          : 0,
        bus: this.waitCount.bus
          ? Number((this.waitSum.bus / this.waitCount.bus).toFixed(2))
          : 0,
        tram: this.waitCount.tram
          ? Number((this.waitSum.tram / this.waitCount.tram).toFixed(2))
          : 0,
      },
      activeVehicles: this.vehicles.length,
      haltedVehicles: halted,
      phaseSwitches: this.phaseSwitches,
    };
  }
}
