"""
Step 3: Automated Counterfactual Infrastructure Evaluator
Evaluates baseline vs. candidate physical network modifications across
multiple random seeds (42, 100, 2026) under TrafficFlow AI control,
ranking interventions by Person-Delay Saved per Dollar of CapEx.
"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import traci

SEEDS = [42, 100, 2026]

PASSENGER_WEIGHTS = {
    "tram": 260.0,
    "rail_urban": 260.0,
    "bus": 55.0,
    "passenger": 1.4,
    "default": 1.4,
}

# Realistic Boston urban infrastructure cost estimates ($ Millions)
INTERVENTION_CATALOG = {
    "baseline": {
        "label": "Baseline Geometry (Signal Optimization Only)",
        "capex_millions": 0.0,
    },
    "dedicated_transit": {
        "label": "Dedicated Transit / Green Line Priority Lane",
        "capex_millions": 3.5,
    },
    "turn_pocket": {
        "label": "Extended Queue Storage / Turn Pocket",
        "capex_millions": 5.0,
    },
    "overpass": {
        "label": "2-Lane Grade-Separated Bypass Overpass",
        "capex_millions": 42.0,
    },
}


def build_temp_sumocfg(base_sumocfg: str, candidate_net: str, out_cfg: str) -> str:
    """Clones base .sumocfg and points <net-file> to the candidate network."""
    tree = ET.parse(base_sumocfg)
    root = tree.getroot()
    input_node = root.find("input")
    if input_node is not None:
        net_node = input_node.find("net-file")
        if net_node is not None:
            net_node.set("value", os.path.abspath(candidate_net))
    tree.write(out_cfg)
    return out_cfg


def run_episode(sumocfg_path: str, seed: int, sim_duration: int = 1800, controller_step_fn=None) -> dict:
    """Executes one headless SUMO episode and returns multimodal person-delay KPIs."""
    sumo_cmd = [
        "sumo",
        "-c", sumocfg_path,
        "--seed", str(seed),
        "--no-step-log", "true",
        "--waiting-time-memory", "1000",
    ]
    traci.start(sumo_cmd)

    total_person_sec = 0.0
    quad_penalty = 0.0
    mode_wait = {"tram": [], "bus": [], "car": []}
    veh_total_wait = {}
    veh_class_map = {}

    try:
        for step in range(sim_duration):
            if controller_step_fn is not None:
                controller_step_fn(step)

            traci.simulationStep()

            if step % 5 == 0:
                for veh_id in traci.vehicle.getIDList():
                    w = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                    vc = traci.vehicle.getVehicleClass(veh_id)
                    p = PASSENGER_WEIGHTS.get(vc, 1.4)

                    veh_total_wait[veh_id] = w
                    veh_class_map[veh_id] = vc

                    inst_w = traci.vehicle.getWaitingTime(veh_id)
                    if inst_w > 0:
                        total_person_sec += p * 5.0
                        quad_penalty += p * (inst_w ** 2) * (5.0 / 60.0)

        teleports = traci.simulation.getEndingTeleportNumber()
    finally:
        traci.close()

    for vid, w in veh_total_wait.items():
        vc = veh_class_map[vid]
        if vc in ("tram", "rail_urban"):
            mode_wait["tram"].append(w)
        elif vc == "bus":
            mode_wait["bus"].append(w)
        else:
            mode_wait["car"].append(w)

    return {
        "person_hours": total_person_sec / 3600.0,
        "quadratic_score": quad_penalty,
        "tram_mean_wait": float(np.mean(mode_wait["tram"])) if mode_wait["tram"] else 0.0,
        "bus_mean_wait": float(np.mean(mode_wait["bus"])) if mode_wait["bus"] else 0.0,
        "car_mean_wait": float(np.mean(mode_wait["car"])) if mode_wait["car"] else 0.0,
        "teleports": teleports,
    }


def evaluate_candidates(
    base_sumocfg: str,
    baseline_net: str,
    candidates_dir: str = "data/network/candidates",
    output_json: str = "experiments/infrastructure_recommendations.json",
    controller_step_fn=None,
):
    scenarios = {"baseline": baseline_net}
    for f in sorted(Path(candidates_dir).glob("*.net.xml*")):
        key = f.name.replace(".net.xml.gz", "").replace(".net.xml", "")
        scenarios[key] = str(f)

    results = {}
    tmp_dir = Path("experiments/.tmp_cfg")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for name, net_file in scenarios.items():
        print(f"\n--- Evaluating Infrastructure Scenario: [{name}] ---")
        cfg_file = build_temp_sumocfg(
            base_sumocfg, net_file, str(tmp_dir / f"{name}.sumocfg")
        )
        seed_metrics = []
        for s in SEEDS:
            m = run_episode(cfg_file, seed=s, controller_step_fn=controller_step_fn)
            seed_metrics.append(m)
            print(
                f"  Seed {s}: {m['person_hours']:.2f} p-hrs | "
                f"Tram: {m['tram_mean_wait']:.1f}s | Bus: {m['bus_mean_wait']:.1f}s"
            )

        mean_ph = float(np.mean([m["person_hours"] for m in seed_metrics]))
        std_ph = float(np.std([m["person_hours"] for m in seed_metrics]))
        mean_quad = float(np.mean([m["quadratic_score"] for m in seed_metrics]))
        mean_tram = float(np.mean([m["tram_mean_wait"] for m in seed_metrics]))
        mean_bus = float(np.mean([m["bus_mean_wait"] for m in seed_metrics]))

        meta = INTERVENTION_CATALOG.get(
            name, {"label": name.replace("_", " ").title(), "capex_millions": 10.0}
        )
        results[name] = {
            "label": meta["label"],
            "capex_millions": meta["capex_millions"],
            "person_hours_mean": round(mean_ph, 2),
            "person_hours_std": round(std_ph, 2),
            "quadratic_score_mean": round(mean_quad, 1),
            "tram_wait_mean_s": round(mean_tram, 2),
            "bus_wait_mean_s": round(mean_bus, 2),
        }

    base_ph = results["baseline"]["person_hours_mean"]
    ranked_recs = []

    for name, stats in results.items():
        if name == "baseline":
            continue
        saved_ph = base_ph - stats["person_hours_mean"]
        pct_reduction = (saved_ph / max(base_ph, 1e-6)) * 100.0
        # Annualized peak-hour savings (250 weekdays x 4 peak hours/day)
        annual_saved_ph = saved_ph * 1000.0
        # Efficiency score: annual person-hours saved per $1M CapEx
        roi_score = annual_saved_ph / max(stats["capex_millions"], 0.1)

        rec = {
            "scenario": name,
            **stats,
            "person_hours_saved_per_episode": round(saved_ph, 2),
            "additional_delay_reduction_pct": round(pct_reduction, 1),
            "annual_person_hours_saved_est": round(annual_saved_ph, 0),
            "efficiency_ph_saved_per_million_usd": round(roi_score, 1),
        }
        ranked_recs.append(rec)

    ranked_recs.sort(key=lambda x: x["efficiency_ph_saved_per_million_usd"], reverse=True)

    report = {
        "baseline": results["baseline"],
        "ranked_recommendations": ranked_recs,
    }
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ INFRASTRUCTURE RECOMMENDATION RANKING ================")
    for i, r in enumerate(ranked_recs, 1):
        print(
            f"Rank #{i}: {r['label']} (${r['capex_millions']}M)\n"
            f"  -> Reduces residual person-delay by an additional {r['additional_delay_reduction_pct']}% "
            f"({r['person_hours_saved_per_episode']} p-hrs/episode)\n"
            f"  -> ROI Efficiency: {r['efficiency_ph_saved_per_million_usd']} annual p-hrs saved / $1M"
        )

    return report


if __name__ == "__main__":
    net_candidates = [
        p for p in (list(Path(".").rglob("*.net.xml.gz")) + list(Path(".").rglob("*.net.xml")))
        if "candidates" not in str(p)
    ]
    cfg_candidates = list(Path(".").rglob("*.sumocfg"))

    if not net_candidates or not cfg_candidates:
        print("Error: Could not locate baseline network or .sumocfg.")
        sys.exit(1)

    evaluate_candidates(
        base_sumocfg=str(cfg_candidates[0]),
        baseline_net=str(net_candidates[0]),
    )
