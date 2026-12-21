from typing import Dict, Optional, Set


def evaluate_candidate_phase(
    candidate_phase: int,
    green_lanes_by_phase: Dict[int, Set[str]],
    lane_state: Dict[str, dict],
    current_phase: Optional[int] = None,
    horizon_sec: float = 20.0,
    discharge_rate_pax_per_sec: float = 1.8,
    starvation_threshold_sec: float = 45.0,
    lambda_starve: float = 15.0,
    switch_penalty: float = 1800.0,
) -> float:
    """Evaluate quadratic passenger waiting delay cost for selecting candidate_phase (v2)."""
    active_green_lanes = green_lanes_by_phase.get(candidate_phase, set())
    total_cost = 0.0

    if current_phase is not None and candidate_phase != current_phase:
        total_cost += switch_penalty

    for lane_id, state in lane_state.items():
        curr_pax = state.get("passengers", 0.0)
        curr_wait = state.get("wait_sec", 0.0)
        pred_pax = state.get("pred_passengers", 0.0)

        incoming_pax = max(0.0, pred_pax - curr_pax)
        total_demand = curr_pax + 0.75 * incoming_pax

        if lane_id in active_green_lanes:
            discharged = discharge_rate_pax_per_sec * horizon_sec
            rem_pax = max(0.0, total_demand - discharged)
            proj_wait = max(0.0, curr_wait * 0.25) if rem_pax == 0.0 else curr_wait + 5.0
        else:
            rem_pax = total_demand
            proj_wait = curr_wait + horizon_sec

        total_cost += rem_pax * (proj_wait ** 2)

        if proj_wait > starvation_threshold_sec:
            excess = proj_wait - starvation_threshold_sec
            total_cost += lambda_starve * max(rem_pax, 1.0) * (excess ** 2)

    return total_cost