import { evaluateCandidatePhase, type ObjectiveOptions } from './objective';
import type { LaneState } from './types';

/** Deterministic Mulberry32 PRNG for reproducible multi-seed runs. */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * TypeScript port of src/optimization/solver.py (SimulatedAnnealingController).
 */
export class SimulatedAnnealingController {
  private readonly nIterations: number;
  private readonly initialTemp: number;
  private readonly coolingRate: number;
  private readonly rng: () => number;

  constructor(
    nIterations = 40,
    initialTemp = 500.0,
    coolingRate = 0.9,
    seed = 42,
  ) {
    this.nIterations = nIterations;
    this.initialTemp = initialTemp;
    this.coolingRate = coolingRate;
    this.rng = createSeededRng(seed);
  }

  selectPhase(
    greenPhases: number[],
    currentPhase: number,
    phaseGreenLanes: Map<number, Set<string>>,
    laneStates: Record<string, LaneState>,
    objectiveOptions: Omit<ObjectiveOptions, 'currentPhase'> = {},
  ): { phase: number; cost: number } {
    if (greenPhases.length <= 1) {
      return {
        phase: currentPhase,
        cost: evaluateCandidatePhase(currentPhase, phaseGreenLanes, laneStates, {
          ...objectiveOptions,
          currentPhase,
        }),
      };
    }

    let bestPhase = currentPhase;
    let bestCost = evaluateCandidatePhase(bestPhase, phaseGreenLanes, laneStates, {
      ...objectiveOptions,
      currentPhase,
    });
    let currCost = bestCost;
    let temp = this.initialTemp;

    for (let i = 0; i < this.nIterations; i++) {
      const candidate = greenPhases[Math.floor(this.rng() * greenPhases.length)];
      const candCost = evaluateCandidatePhase(candidate, phaseGreenLanes, laneStates, {
        ...objectiveOptions,
        currentPhase,
      });
      const delta = candCost - currCost;

      if (delta < 0 || this.rng() < Math.exp(-delta / Math.max(temp, 1e-6))) {
        currCost = candCost;
        if (candCost < bestCost) {
          bestPhase = candidate;
          bestCost = candCost;
        }
      }

      temp *= this.coolingRate;
    }

    return { phase: bestPhase, cost: bestCost };
  }
}
