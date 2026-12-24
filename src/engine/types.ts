export type ControlMode = 'baseline' | 'reactive' | 'trafficflow';

export type VehicleClass = 'passenger' | 'bus' | 'tram';

export const PASSENGER_WEIGHTS: Record<VehicleClass, number> = {
  passenger: 1.4,
  bus: 55.0,
  tram: 260.0,
};

export interface NetworkEdge {
  id: string;
  f: string;
  t: string;
  ty: string;
  sp: number;
  len: number;
  ln: number;
  p: [number, number][];
}

export interface GreenPhaseInfo {
  idx: number;
  duration: number;
  lanes: string[];
  state: string;
}

export interface TlsNode {
  id: string;
  label: string;
  x: number;
  y: number;
  detCount: number;
  phaseCount: number;
  greenPhases: GreenPhaseInfo[];
}

export interface DetectorNode {
  id: string;
  lane: string;
  edge: string;
  tl: string;
  len: number;
  x: number;
  y: number;
}

export interface BostonNetworkData {
  meta: {
    city: string;
    origBoundary: [number, number, number, number];
    width: number;
    height: number;
    totalEdgesInSource: number;
    renderedEdges: number;
    tlsCount: number;
    detectorCount: number;
    sourceTrips: { passenger: number; bus: number; tram: number };
    passengerWeights: { passenger: number; bus: number; tram: number };
  };
  edges: NetworkEdge[];
  tls: TlsNode[];
  detectors: DetectorNode[];
}

export interface ExperimentRecord {
  file: string;
  mode: string;
  seed: number;
  scale: number;
  linear_person_delay_hrs: number;
  quad_person_delay_score: number;
  co2_kg: number;
  avg_wait_sec: {
    passenger: number;
    bus: number;
    tram: number;
  };
}

export interface ExperimentsData {
  seeds: number[];
  records: ExperimentRecord[];
  ablationV1VsV2: {
    seed: number;
    categories: { metric: string; v1: number; v2: number }[];
  };
  hyperparams: {
    decisionIntervalSec: number;
    predictionHorizonSec: number;
    objectiveHorizonSec: number;
    minGreenSec: number;
    maxGreenSec: number;
    yellowDurationSec: number;
    dischargeRatePaxPerSec: number;
    starvationThresholdSec: number;
    lambdaStarve: number;
    switchPenalty: number;
    noiseThresholdPax: number;
    saIterations: number;
    saInitialTemp: number;
    saCoolingRate: number;
  };
}

export interface LaneState {
  passengers: number;
  waitSec: number;
  predPassengers: number;
  transitPresent: boolean;
}

export interface DetectorSnapshot {
  detId: string;
  tlsId: string;
  tlsPhase: number;
  vehCount: number;
  haltingCount: number;
  occupancy: number;
  meanSpeed: number;
  jamLengthM: number;
  busCount: number;
  tramCount: number;
  passengers: number;
}

export interface SimVehicle {
  id: string;
  vclass: VehicleClass;
  edgeIdx: number;
  pos: number; // meters along current edge
  speed: number; // m/s
  waitSec: number;
  pax: number;
  x: number;
  y: number;
}

export interface SimTlsState {
  id: string;
  label: string;
  x: number;
  y: number;
  greenPhases: GreenPhaseInfo[];
  currentGreenPos: number; // index into greenPhases
  targetGreenPos: number;
  timeInPhase: number;
  inYellow: boolean;
  lastCost: number;
  switches: number;
  servedPax: number;
  queuedPax: number;
  transitWaiting: boolean;
}

export interface SimPoint {
  step: number;
  linearDelayHrs: number;
  quadScore: number;
  co2Kg: number;
  carWait: number;
  busWait: number;
  tramWait: number;
  halted: number;
}

export interface SimMetrics {
  mode: ControlMode;
  seed: number;
  scale: number;
  step: number;
  maxSteps: number;
  linear_person_delay_hrs: number;
  quad_person_delay_score: number;
  co2_kg: number;
  avg_wait_sec: {
    passenger: number;
    bus: number;
    tram: number;
  };
  activeVehicles: number;
  haltedVehicles: number;
  phaseSwitches: number;
}
