import argparse
import json
import os
import sys

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"
tools_path = os.path.join(os.environ["SUMO_HOME"], "tools")
if tools_path not in sys.path:
    sys.path.append(tools_path)

import traci
from src.ml.predictor import ArrivalPredictor
from src.optimization.signal_manager import TrafficSignalAgent
from src.optimization.solver import SimulatedAnnealingController

PASSENGER_WEIGHTS = {"passenger": 1.4, "bus": 55.0, "tram": 260.0, "rail_urban": 260.0}


def normalize_vclass(vclass: str) -> str:
    return "tram" if vclass == "rail_urban" else vclass


def run_simulation(
    mode: str = "trafficflow",
    sumo_cfg: str = "data/network/osm.sumocfg",
    max_steps: int = 1800,
    decision_interval: int = 5,
    seed: int = 42,
    scale: float = 1.0,
    gui: bool = False,
) -> dict:
    binary = "sumo-gui" if gui else "sumo"
    traci.start([
        binary,
        "-c", sumo_cfg,
        "--seed", str(seed),
        "--scale", str(scale),
        "--no-warnings",
    ])

    tls_ids = traci.trafficlight.getIDList()
    det_ids = traci.lanearea.getIDList()

    agents = {tls_id: TrafficSignalAgent(tls_id) for tls_id in tls_ids}
    det_to_lane = {det_id: traci.lanearea.getLaneID(det_id) for det_id in det_ids}
    lane_to_det = {lane: det for det, lane in det_to_lane.items()}
    lane_to_tls = {
        lane: tls_id
        for tls_id in tls_ids
        for lane in traci.trafficlight.getControlledLanes(tls_id)
    }

    predictor = ArrivalPredictor() if mode == "trafficflow" else None
    solver = SimulatedAnnealingController(seed=seed) if mode == "trafficflow" else None

    linear_person_delay = 0.0
    quad_person_delay = 0.0
    total_co2_mg = 0.0
    mode_waits = {"passenger": [], "bus": [], "tram": []}

    for step in range(max_steps):
        traci.simulationStep()

        for agent in agents.values():
            agent.step()

        # Collect global performance metrics
        for vid in traci.vehicle.getIDList():
            vclass = normalize_vclass(traci.vehicle.getVehicleClass(vid))
            pax = PASSENGER_WEIGHTS.get(vclass, 1.0)
            wait = traci.vehicle.getWaitingTime(vid)
            if traci.vehicle.getSpeed(vid) < 0.1:
                linear_person_delay += pax
                quad_person_delay += pax * (wait ** 2)
                if vclass in mode_waits:
                    mode_waits[vclass].append(wait)
            total_co2_mg += traci.vehicle.getCO2Emission(vid)

        if mode == "baseline" or step % decision_interval != 0:
            continue

        # Build detector & lane state snapshot
        det_states = {}
        lane_states = {}
        for det_id in det_ids:
            lane_id = det_to_lane[det_id]
            tls_id = lane_to_tls.get(lane_id, "unknown")
            vids = traci.lanearea.getLastStepVehicleIDs(det_id)

            pax = 0.0
            bus_cnt = 0
            tram_cnt = 0
            max_wait = 0.0
            for vid in vids:
                vc = normalize_vclass(traci.vehicle.getVehicleClass(vid))
                pax += PASSENGER_WEIGHTS.get(vc, 1.0)
                if vc == "bus":
                    bus_cnt += 1
                elif vc == "tram":
                    tram_cnt += 1
                max_wait = max(max_wait, traci.vehicle.getWaitingTime(vid))

            det_states[det_id] = {
                "tls_id": tls_id,
                "tls_phase": traci.trafficlight.getPhase(tls_id) if tls_id in agents else -1,
                "veh_count": traci.lanearea.getLastStepVehicleNumber(det_id),
                "halting_count": traci.lanearea.getLastStepHaltingNumber(det_id),
                "occupancy": traci.lanearea.getLastStepOccupancy(det_id),
                "mean_speed": traci.lanearea.getLastStepMeanSpeed(det_id),
                "jam_length_m": traci.lanearea.getJamLengthMeters(det_id),
                "bus_count": bus_cnt,
                "tram_count": tram_cnt,
                "passengers": pax,
            }
            lane_states[lane_id] = {
                "passengers": pax,
                "pred_passengers": pax,
                "wait_sec": max_wait,
                "transit_present": (bus_cnt + tram_cnt) > 0,
            }

        if mode == "trafficflow" and predictor is not None:
            preds = predictor.update_and_predict(det_states)
            for det_id, pred_pax in preds.items():
                lane_id = det_to_lane[det_id]
                lane_states[lane_id]["pred_passengers"] = pred_pax

        # Apply control action per intersection
        for tls_id, agent in agents.items():
            if not agent.can_decide():
                continue

            local_lanes = {
                l: lane_states[l]
                for l in agent.controlled_lanes
                if l in lane_states
            }
            if not local_lanes:
                continue

            if mode == "reactive":
                # Reactive rule-based TSP: pick phase serving highest immediate transit/passenger load
                best_ph = max(
                    agent.green_phases,
                    key=lambda ph: sum(
                        local_lanes[l]["passengers"]
                        for l in agent.phase_green_lanes.get(ph, set())
                        if l in local_lanes
                    ),
                )
            elif mode == "trafficflow" and solver is not None:
                best_ph = solver.select_phase(
                    agent.green_phases,
                    agent.current_green_idx,
                    agent.phase_green_lanes,
                    local_lanes,
                )
            else:
                continue

            agent.set_target_phase(best_ph)

    traci.close()

    results = {
        "mode": mode,
        "seed": seed,
        "scale": scale,
        "linear_person_delay_hrs": round(linear_person_delay / 3600.0, 3),
        "quad_person_delay_score": round(quad_person_delay / 1e6, 3),
        "co2_kg": round(total_co2_mg / 1e6, 2),
        "avg_wait_sec": {
            k: round(sum(v) / len(v), 2) if v else 0.0
            for k, v in mode_waits.items()
        },
    }
    os.makedirs("experiments", exist_ok=True)
    out_path = f"experiments/results_{mode}_seed{seed}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== RESULTS ({mode.upper()}) ===")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run trafficflow AI Traffic Simulation")
    parser.add_argument("--mode", choices=["baseline", "reactive", "trafficflow"], default="trafficflow")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    run_simulation(
        mode=args.mode,
        max_steps=args.steps,
        seed=args.seed,
        scale=args.scale,
        gui=args.gui,
    )