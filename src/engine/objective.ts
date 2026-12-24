import type { LaneState } from './types';

export interface ObjectiveOptions {
  currentPhase?: number;
  horizonSec?: number;
  dischargeRatePaxPerSec?: number;
  starvationThresholdSec?: number;
  lambdaStarve?: number;
  switchPenalty?: number;
}

/**
 * TypeScript port of src/optimization/objective.py (v2).
 * Evaluates quadratic passenger waiting delay cost + starvation penalty + phase-switch hysteresis.
 */
export function evaluateCandidatePhase(
  candidatePhase: number,
  greenLanesByPhase: Map<number, Set<string>>,
  laneState: Record<string, LaneState>,
  options: ObjectiveOptions = {},
): number {
  const {
    currentPhase,
    horizonSec = 20.0,
    dischargeRatePaxPerSec = 1.8,
    starvationThresholdSec = 45.0,
    lambdaStarve = 15.0,
    switchPenalty = 1800.0,
  } = options;

  const activeGreenLanes = greenLanesByPhase.get(candidatePhase) ?? new Set<string>();
  let totalCost = 0.0;

  if (currentPhase !== undefined && candidatePhase !== currentPhase) {
    totalCost += switchPenalty;
  }

  for (const [laneId, state] of Object.entries(laneState)) {
    const currPax = state.passengers ?? 0.0;
    const currWait = state.waitSec ?? 0.0;
    const predPax = state.predPassengers ?? 0.0;

    const incomingPax = Math.max(0.0, predPax - currPax);
    const totalDemand = currPax + 0.75 * incomingPax;

    let remPax: number;
    let projWait: number;

    if (activeGreenLanes.has(laneId)) {
      const discharged = dischargeRatePaxPerSec * horizonSec;
      remPax = Math.max(0.0, totalDemand - discharged);
      projWait = remPax === 0.0 ? Math.max(0.0, currWait * 0.25) : currWait + 5.0;
    } else {
      remPax = totalDemand;
      projWait = currWait + horizonSec;
    }

    totalCost += remPax * projWait * projWait;

    if (projWait > starvationThresholdSec) {
      const excess = projWait - starvationThresholdSec;
      totalCost += lambdaStarve * Math.max(remPax, 1.0) * excess * excess;
    }
  }

  return totalCost;
}
