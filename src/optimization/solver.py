import math
import random
from src.optimization.objective import evaluate_candidate_phase


class SimulatedAnnealingController:

    def __init__(
        self,
        n_iterations: int = 40,
        initial_temp: float = 500.0,
        cooling_rate: float = 0.90,
        seed: int = 42,
    ):
        self.n_iterations = n_iterations
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.rng = random.Random(seed)

    def select_phase(
        self,
        green_phases: list[int],
        current_phase: int,
        phase_green_lanes: dict[int, set[str]],
        lane_states: dict[str, dict],
    ) -> int:
        if len(green_phases) <= 1:
            return current_phase

        best_phase = current_phase
        best_cost = evaluate_candidate_phase(
            best_phase, phase_green_lanes, lane_states, current_phase=current_phase
        )
        curr_phase = best_phase
        curr_cost = best_cost
        temp = self.initial_temp

        for _ in range(self.n_iterations):
            candidate = self.rng.choice(green_phases)
            cand_cost = evaluate_candidate_phase(
                candidate, phase_green_lanes, lane_states, current_phase=current_phase
            )
            delta = cand_cost - curr_cost

            if delta < 0 or self.rng.random() < math.exp(-delta / max(temp, 1e-6)):
                curr_phase = candidate
                curr_cost = cand_cost
                if cand_cost < best_cost:
                    best_phase = candidate
                    best_cost = cand_cost

            temp *= self.cooling_rate

        return best_phase