import json
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]
MODES = ["baseline", "reactive", "trafficflow"]


def load_metrics(mode: str, seed: int) -> dict:
    path = EXP_DIR / f"results_{mode}_seed{seed}.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    wait = data.get("avg_wait_sec", {})
    return {
        "tram_wait": float(wait.get("tram", 0.0)),
        "bus_wait": float(wait.get("bus", 0.0)),
        "car_wait": float(wait.get("passenger", 0.0)),
        "linear_delay": float(data.get("linear_person_delay_hrs", 0.0)),
        "quad_score": float(data.get("quad_person_delay_score", 0.0)),
        "co2_kg": float(data.get("co2_kg", 0.0)),
    }


def main() -> None:
    stats = {mode: {} for mode in MODES}
    keys = ["tram_wait", "bus_wait", "car_wait", "linear_delay", "quad_score", "co2_kg"]

    for mode in MODES:
        records = [load_metrics(mode, s) for s in SEEDS]
        for k in keys:
            vals = [r[k] for r in records]
            stats[mode][k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))

    labels = [
        ("tram_wait", "Tramway Mean Wait (s)"),
        ("bus_wait", "Bus Mean Wait (s)"),
        ("car_wait", "Car Mean Wait (s)"),
        ("linear_delay", "Total Passenger Delay (hrs)"),
        ("quad_score", "Quadratic Penalty Score"),
        ("co2_kg", "Total CO2 Emissions (kg)"),
    ]

    print("### Multi-Seed Benchmark (Seeds 42, 100, 2026 — Mean ± Std)\n")
    print("| Metric | Baseline (Fixed) | Reactive TSP | TrafficFlow AI (v2) | Gain vs. Baseline |")
    print("| :--- | :---: | :---: | :---: | :---: |")

    for key, label in labels:
        b_m, b_s = stats["baseline"][key]
        r_m, r_s = stats["reactive"][key]
        c_m, c_s = stats["trafficflow"][key]
        gain = ((c_m - b_m) / b_m) * 100.0 if b_m != 0 else 0.0
        print(
            f"| {label} | {b_m:.2f} ± {b_s:.2f} | {r_m:.2f} ± {r_s:.2f} | "
            f"**{c_m:.2f} ± {c_s:.2f}** | **{gain:+.1f}%** |"
        )


if __name__ == "__main__":
    main()