import os
import sys
import numpy as np
import pandas as pd

if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = "/usr/share/sumo"
tools_path = os.path.join(os.environ["SUMO_HOME"], "tools")
if tools_path not in sys.path:
    sys.path.append(tools_path)

import traci

PASSENGER_WEIGHTS = {"passenger": 1.4, "bus": 55.0, "tram": 260.0, "rail_urban": 260.0}


def map_detectors_to_tls() -> dict:
    lane_to_tls = {}
    for tls_id in traci.trafficlight.getIDList():
        for lane_id in traci.trafficlight.getControlledLanes(tls_id):
            lane_to_tls[lane_id] = tls_id

    det_meta = {}
    for det_id in traci.lanearea.getIDList():
        lane_id = traci.lanearea.getLaneID(det_id)
        det_meta[det_id] = {
            "lane_id": lane_id,
            "tls_id": lane_to_tls.get(lane_id, "unknown"),
        }
    return det_meta


def collect_episode(
    sumo_cfg: str = "data/network/osm.sumocfg",
    max_steps: int = 3600,
    sample_interval: int = 5,
    seed: int = 42,
    traffic_scale: float = 1.0,) -> pd.DataFrame:
    cmd = [
        "sumo",
        "-c", sumo_cfg,
        "--seed", str(seed),
        "--scale", str(traffic_scale),
        "--no-warnings",
    ]
    traci.start(cmd)
    det_meta = map_detectors_to_tls()
    records = []

    for step in range(max_steps):
        traci.simulationStep()
        if step % sample_interval != 0:
            continue

        tls_phases = {
            tls_id: traci.trafficlight.getPhase(tls_id)
            for tls_id in traci.trafficlight.getIDList()
        }

        for det_id, meta in det_meta.items():
            veh_ids = traci.lanearea.getLastStepVehicleIDs(det_id)
            bus_count = 0
            tram_count = 0
            passengers = 0.0

            for vid in veh_ids:
                raw_vclass = traci.vehicle.getVehicleClass(vid)
                vclass = "tram" if raw_vclass == "rail_urban" else raw_vclass
                passengers += PASSENGER_WEIGHTS.get(vclass, 1.0)
                if vclass == "bus":
                    bus_count += 1
                elif vclass == "tram":
                    tram_count += 1

            records.append({
                "episode_seed": seed,
                "traffic_scale": traffic_scale,
                "step": step,
                "det_id": det_id,
                "tls_id": meta["tls_id"],
                "tls_phase": tls_phases.get(meta["tls_id"], -1),
                "veh_count": traci.lanearea.getLastStepVehicleNumber(det_id),
                "halting_count": traci.lanearea.getLastStepHaltingNumber(det_id),
                "occupancy": traci.lanearea.getLastStepOccupancy(det_id),
                "mean_speed": traci.lanearea.getLastStepMeanSpeed(det_id),
                "jam_length_m": traci.lanearea.getJamLengthMeters(det_id),
                "bus_count": bus_count,
                "tram_count": tram_count,
                "passengers": passengers,
            })

    traci.close()
    return pd.DataFrame(records)


def build_supervised_dataset(df: pd.DataFrame, sample_interval: int = 5) -> pd.DataFrame:
    """Create lag features (t-5s, t-10s, t-15s) and future targets (t+15s, t+30s)."""
    df = df.sort_values(["episode_seed", "det_id", "step"]).copy()
    grouped = df.groupby(["episode_seed", "det_id"])

    for lag in [1, 2, 3]:  # 5s, 10s, 15s ago
        df[f"passengers_lag{lag}"] = grouped["passengers"].shift(lag)
        df[f"halting_lag{lag}"] = grouped["halting_count"].shift(lag)
        df[f"speed_lag{lag}"] = grouped["mean_speed"].shift(lag)

    df["target_passengers_15s"] = grouped["passengers"].shift(-3)
    df["target_passengers_30s"] = grouped["passengers"].shift(-6)
    df["target_transit_arriving_15s"] = (
        (grouped["tram_count"].shift(-3) + grouped["bus_count"].shift(-3)) > 0
    ).astype(int)

    return df.dropna().reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    # Run multiple seeds & demand levels (off-peak 0.7, normal 1.0, peak 1.4) so LightGBM generalizes
    configs = [(42, 0.7), (101, 1.0), (202, 1.0), (303, 1.4)]
    all_episodes = [
        collect_episode(max_steps=3600, sample_interval=5, seed=s, traffic_scale=sc)
        for s, sc in configs
    ]
    raw_df = pd.concat(all_episodes, ignore_index=True)
    dataset = build_supervised_dataset(raw_df, sample_interval=5)
    dataset.to_csv("data/processed/detector_dataset.csv", index=False)
    print(f"Saved {len(dataset)} training rows across {dataset['det_id'].nunique()} detectors.")