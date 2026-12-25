"""
Step 1: AI Bottleneck Diagnosis Layer
Identifies signalized junctions where optimal TrafficFlow AI signal control
still exhibits high residual quadratic person-delay and queue spillbacks,
proving physical capacity saturation.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import sumolib
import traci

# Passenger occupancy weights (Boston multimodal corridor)
PASSENGER_WEIGHTS = {
    "tram": 260.0,
    "rail_urban": 260.0,
    "bus": 55.0,
    "passenger": 1.4,
    "default": 1.4,
}


def get_passenger_weight(vclass: str) -> float:
    return PASSENGER_WEIGHTS.get(vclass, PASSENGER_WEIGHTS["default"])


def map_edges_to_junctions(net_path: str) -> dict:
    """Maps incoming approach edges to their downstream signalized TLS / junction ID."""
    net = sumolib.net.readNet(net_path)
    edge_to_tls = {}
    junction_meta = {}

    for tls in net.getTrafficLights():
        tls_id = tls.getID()
        incoming_edges = set()
        for edge in tls.getEdges():
            if not edge.isSpecial():
                incoming_edges.add(edge.getID())
                edge_to_tls[edge.getID()] = tls_id

        # Extract representative node coordinates
        nodes = tls.getNodes() if hasattr(tls, "getNodes") else []
        if nodes:
            x, y = nodes[0].getCoord()
            lon, lat = net.convertXY2LonLat(x, y)
        else:
            lon, lat = 0.0, 0.0

        junction_meta[tls_id] = {
            "tls_id": tls_id,
            "incoming_edges": sorted(incoming_edges),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
        }

    return edge_to_tls, junction_meta


def analyze_bottlenecks(
    sumocfg_path: str,
    net_path: str,
    sim_duration: int = 1800,
    seed: int = 42,
    controller_step_fn=None,
    output_json: str = "experiments/bottleneck_report.json",
):
    """
    Runs a diagnostic episode (with TrafficFlow AI controller if provided,
    or current sumocfg logic) and aggregates residual delay per junction.
    """
    edge_to_tls, junction_meta = map_edges_to_junctions(net_path)

    sumo_cmd = [
        "sumo",
        "-c", sumocfg_path,
        "--seed", str(seed),
        "--no-step-log", "true",
        "--waiting-time-memory", "1000",
    ]

    traci.start(sumo_cmd)

    # Per-junction accumulators
    stats = defaultdict(lambda: {
        "person_delay_sec": 0.0,
        "quadratic_penalty": 0.0,
        "transit_delay_sec": 0.0,
        "car_delay_sec": 0.0,
        "spillback_steps": 0,
        "max_queue_veh": 0,
        "approach_edges": defaultdict(float),
    })

    try:
        for step in range(sim_duration):
            if controller_step_fn is not None:
                controller_step_fn(step)

            traci.simulationStep()

            # Sample every 5 seconds for fast, accurate spatial attribution
            if step % 5 != 0:
                continue

            for veh_id in traci.vehicle.getIDList():
                wait_time = traci.vehicle.getWaitingTime(veh_id)
                if wait_time <= 0.0:
                    continue

                road_id = traci.vehicle.getRoadID(veh_id)
                tls_id = edge_to_tls.get(road_id)
                if tls_id is None:
                    continue

                vclass = traci.vehicle.getVehicleClass(veh_id)
                p_weight = get_passenger_weight(vclass)

                # Accumulate 5-second interval delay & quadratic penalty
                dt = 5.0
                p_delay = p_weight * dt
                quad_pen = p_weight * (wait_time ** 2) * (dt / 60.0)

                j = stats[tls_id]
                j["person_delay_sec"] += p_delay
                j["quadratic_penalty"] += quad_pen
                j["approach_edges"][road_id] += p_delay

                if vclass in ("tram", "rail_urban", "bus"):
                    j["transit_delay_sec"] += p_delay
                else:
                    j["car_delay_sec"] += p_delay

            # Check queue spillbacks (>85% edge occupancy) at signalized approaches
            for edge_id, tls_id in edge_to_tls.items():
                halting = traci.edge.getLastStepHaltingNumber(edge_id)
                occ = traci.edge.getLastStepOccupancy(edge_id)
                if halting > stats[tls_id]["max_queue_veh"]:
                    stats[tls_id]["max_queue_veh"] = halting
                if occ > 0.85:
                    stats[tls_id]["spillback_steps"] += 1

    finally:
        traci.close()

    # Rank intersections by residual quadratic passenger delay
    ranked = []
    for tls_id, data in stats.items():
        meta = junction_meta.get(tls_id, {})
        top_edges = sorted(
            data["approach_edges"].items(), key=lambda x: x[1], reverse=True
        )[:3]

        # Heuristic engineering recommendation based on delay composition
        transit_share = (
            data["transit_delay_sec"] / max(data["person_delay_sec"], 1.0)
        )
        if transit_share > 0.45:
            suggested_fix = "Dedicated Transit / Green Line Priority Lane (disallow passenger cars)"
        elif data["spillback_steps"] > 20:
            suggested_fix = "2-Lane Grade-Separated Overpass / Bypass Edge"
        else:
            suggested_fix = "Extended Left-Turn / Queue Storage Pocket"

        ranked.append({
            "tls_id": tls_id,
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "residual_person_hours": round(data["person_delay_sec"] / 3600.0, 2),
            "quadratic_penalty_score": round(data["quadratic_penalty"], 1),
            "transit_delay_share_pct": round(transit_share * 100.0, 1),
            "spillback_events": data["spillback_steps"],
            "max_halting_vehicles": data["max_queue_veh"],
            "worst_approach_edges": [
                {"edge_id": e, "person_hours": round(v / 3600.0, 2)}
                for e, v in top_edges
            ],
            "recommended_intervention": suggested_fix,
        })

    ranked.sort(key=lambda x: x["quadratic_penalty_score"], reverse=True)

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump({"seed": seed, "ranked_bottlenecks": ranked}, f, indent=2)

    print(f"\n=== Top Physical Bottlenecks (Residual Delay After Signal Control) ===")
    for idx, item in enumerate(ranked[:5], 1):
        print(
            f"#{idx} Junction [{item['tls_id']}] | "
            f"Residual Delay: {item['residual_person_hours']} p-hrs | "
            f"Quad Score: {item['quadratic_penalty_score']} | "
            f"Transit Share: {item['transit_delay_share_pct']}% | "
            f"Spillbacks: {item['spillback_events']}\n"
            f"    Worst Edges: {[e['edge_id'] for e in item['worst_approach_edges']]}\n"
            f"    AI Diagnosis: {item['recommended_intervention']}"
        )

    return ranked


if __name__ == "__main__":
    # Auto-detect network and sumocfg paths in repository
    net_candidates = list(Path(".").rglob("*.net.xml.gz")) + list(Path(".").rglob("*.net.xml"))
    cfg_candidates = list(Path(".").rglob("*.sumocfg"))

    if not net_candidates or not cfg_candidates:
        print("Error: Could not locate .net.xml(.gz) or .sumocfg in repository.")
        sys.exit(1)

    analyze_bottlenecks(
        sumocfg_path=str(cfg_candidates[0]),
        net_path=str(net_candidates[0]),
    )
