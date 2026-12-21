import traci


class TrafficSignalAgent:

    def __init__(
        self,
        tls_id: str,
        min_green: int = 7,
        max_green: int = 60,
        yellow_duration: int = 3,
    ):
        self.tls_id = tls_id
        self.min_green = min_green
        self.max_green = max_green
        self.yellow_duration = yellow_duration

        logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
        self.phases = logic.phases
        self.controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)

        self.green_phases: list[int] = []
        self.phase_green_lanes: dict[int, set[str]] = {}
        self.next_yellow_phase: dict[int, int] = {}

        num_phases = len(self.phases)
        for idx, ph in enumerate(self.phases):
            state = ph.state
            if ("G" in state or "g" in state) and "y" not in state.lower():
                self.green_phases.append(idx)
                green_lanes = {
                    self.controlled_lanes[i]
                    for i, sig in enumerate(state)
                    if sig in ("G", "g") and i < len(self.controlled_lanes)
                }
                self.phase_green_lanes[idx] = green_lanes

                next_idx = (idx + 1) % num_phases
                if "y" in self.phases[next_idx].state.lower():
                    self.next_yellow_phase[idx] = next_idx

        self.current_green_idx = (
            self.green_phases[0] if self.green_phases else 0
        )
        self.target_green_idx = self.current_green_idx
        self.time_in_phase = 0
        self.in_yellow = False

        if self.green_phases:
            traci.trafficlight.setPhase(self.tls_id, self.current_green_idx)
            traci.trafficlight.setPhaseDuration(self.tls_id, self.max_green)

    def can_decide(self) -> bool:
        return (
            len(self.green_phases) >= 2
            and not self.in_yellow
            and self.time_in_phase >= self.min_green
        )

    def set_target_phase(self, desired_green_idx: int) -> None:
        if desired_green_idx not in self.green_phases:
            return

        if (
            desired_green_idx == self.current_green_idx
            and self.time_in_phase >= self.max_green
        ):
            pos = self.green_phases.index(self.current_green_idx)
            desired_green_idx = self.green_phases[(pos + 1) % len(self.green_phases)]

        if desired_green_idx == self.current_green_idx:
            return

        self.target_green_idx = desired_green_idx
        if self.current_green_idx in self.next_yellow_phase:
            yellow_idx = self.next_yellow_phase[self.current_green_idx]
            traci.trafficlight.setPhase(self.tls_id, yellow_idx)
            traci.trafficlight.setPhaseDuration(self.tls_id, self.yellow_duration + 2)
            self.in_yellow = True
            self.time_in_phase = 0
        else:
            traci.trafficlight.setPhase(self.tls_id, desired_green_idx)
            traci.trafficlight.setPhaseDuration(self.tls_id, self.max_green)
            self.current_green_idx = desired_green_idx
            self.time_in_phase = 0

    def step(self) -> None:
        self.time_in_phase += 1
        if self.in_yellow and self.time_in_phase >= self.yellow_duration:
            traci.trafficlight.setPhase(self.tls_id, self.target_green_idx)
            traci.trafficlight.setPhaseDuration(self.tls_id, self.max_green)
            self.current_green_idx = self.target_green_idx
            self.in_yellow = False
            self.time_in_phase = 0