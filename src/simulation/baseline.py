import traci

SUMO_CFG = "data/network/osm.sumocfg"

PASSENGER_WEIGHTS = {
    "passenger": 1.4,
    "bus": 55.0,
    "tram": 260.0,
    "rail_urban": 260.0,
}

def run_baseline(max_steps: int = 1800, gui: bool = False) -> dict:
    binary = "sumo-gui" if gui else "sumo"
    traci.start([binary, "-c", SUMO_CFG, "--no-warnings"])

    tls_ids = traci.trafficlight.getIDList()
    det_ids = traci.lanearea.getIDList()
    print(f"Loaded {len(tls_ids)} traffic lights and {len(det_ids)} IoT lane detectors.")

    linear_person_delay = 0.0
    quad_person_delay = 0.0
    total_co2_mg = 0.0
    mode_counts = {"passenger": set(), "bus": set(), "tram": set()}

    for _ in range(max_steps):
        traci.simulationStep()
        for veh_id in traci.vehicle.getIDList():
            raw_vclass = traci.vehicle.getVehicleClass(veh_id)
            vclass = "tram" if raw_vclass == "rail_urban" else raw_vclass
            if vclass in mode_counts:
                mode_counts[vclass].add(veh_id)

            passengers = PASSENGER_WEIGHTS.get(vclass, 1.0)
            wait_sec = traci.vehicle.getWaitingTime(veh_id)
            if traci.vehicle.getSpeed(veh_id) < 0.1:
                linear_person_delay += passengers
                quad_person_delay += passengers * (wait_sec ** 2)

            total_co2_mg += traci.vehicle.getCO2Emission(veh_id)

    traci.close()

    results = {
        "tls_count": len(tls_ids),
        "detector_count": len(det_ids),
        "vehicles_seen": {k: len(v) for k, v in mode_counts.items()},
        "linear_person_delay_hrs": round(linear_person_delay / 3600.0, 3),
        "quad_person_delay_score": round(quad_person_delay / 1e6, 3),
        "co2_kg": round(total_co2_mg / 1e6, 2),
    }
    print("\n=== FIXED-TIME BASELINE RESULTS ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
    return results

if __name__ == "__main__":
    run_baseline()
