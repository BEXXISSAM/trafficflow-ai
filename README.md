# TrafficFlow AI

Person-weighted multimodal traffic signal optimization and bi-level cyber-physical infrastructure planning on [SUMO](https://eclipse.dev/sumo/) and TraCI. Instead of counting every vehicle equally, the controller weights each one by the number of people it is assumed to carry.

| Vehicle class (SUMO `vClass`) | Persons per vehicle |
| :--- | ---: |
| `passenger` | 1.4 |
| `bus` | 55 |
| `tram`, `rail_urban` (reported as `tram`) | 260 |

The controller's goal is to reduce person-delay. CO₂ is measured but is **not** a term in the objective function.

> **Project status:** research prototype. On the current Boston network, TrafficFlow AI improves on the baseline in total person-delay, but does **not** outperform the simpler Reactive TSP on average, and light rail waiting time gets worse under signal control alone. The `src/planning/` module diagnoses residual physical bottlenecks and evaluates counterfactual infrastructure interventions (dedicated transit lanes and turn pockets). See [Benchmark results](#benchmark-results), [Infrastructure planning](#infrastructure-planning-bottleneck-diagnosis--counterfactuals), and [Known limitations](#known-limitations).

## Problem statement

A bus or a light rail vehicle carries far more people than a car, so a signal plan that treats vehicles equally can be poor for people. TrafficFlow AI chooses green phases using estimated passengers, waiting time and a short-term arrival forecast. Furthermore, when signal timing reaches physical capacity limits, the bi-level planning layer identifies saturated junctions and evaluates physical geometry modifications.

The current network covers a part of Boston that includes Commonwealth Avenue and Beacon Street, with cars, buses and Green Line light rail. Traffic demand is synthetic (SUMO `randomTrips`), not MBTA schedules or observed counts.

Nothing in the control loop is specific to one city, but transfer has not been validated. Earlier work used a Casablanca network, which is not part of the current tree.

## Architecture

```mermaid
flowchart LR
    SUMO["SUMO simulation"] -- "TraCI: E2 detectors, vehicles" --> MAIN["main.py<br/>control loop"]
    MAIN -- "detector snapshots" --> PRED["ArrivalPredictor<br/>LightGBM, 15 s ahead"]
    PRED -- "predicted passengers" --> SA["SimulatedAnnealingController"]
    MAIN -- "lane state" --> SA
    SA <--> OBJ["evaluate_candidate_phase<br/>quadratic delay cost"]
    SA -- "target phase" --> AGENT["TrafficSignalAgent<br/>min/max green, yellow"]
    AGENT -- "set phase" --> SUMO
    SUMO -- "residual delay & spillbacks" --> DIAG["src/planning/<br/>Bottleneck & Counterfactual ROI"]
```

### Control modes

| Mode | Behavior |
| :--- | :--- |
| `baseline` | No adaptive decisions; the network's static signal programs run. |
| `reactive` | Greedy transit signal priority: picks the green phase whose lanes currently hold the most passengers. |
| `trafficflow` | LightGBM forecast, quadratic delay cost and Simulated Annealing. |

Adaptive modes make decisions every 5 simulation steps.

### Core modules

**`main.py`** runs the simulation, builds lane states from the lane-area detectors, applies the control mode and records metrics.

**`src/ml/predictor.py`** (`ArrivalPredictor`) keeps a 4-sample history per detector and predicts passengers 15 s ahead. Predictions below 2 passengers are set to zero.

**`src/ml/train_predictor.py`** trains an `LGBMRegressor` with L1 loss and early stopping from `data/processed/detector_dataset.csv`.

**`src/optimization/objective.py`** (`evaluate_candidate_phase`) scores a candidate phase. For each lane, the cost is the remaining passengers × projected wait², plus a starvation penalty beyond 45 s. A fixed penalty applies to switching phase.

| Parameter | Value |
| :--- | ---: |
| Horizon | 20 s |
| Discharge rate | 1.8 passengers/s |
| Weight on predicted incoming passengers | 0.75 |
| Starvation threshold / multiplier | 45 s / 15 |
| Switch penalty | 1800 |

**`src/optimization/solver.py`** (`SimulatedAnnealingController`) searches the green phases of one intersection: 40 iterations, initial temperature 500, cooling rate 0.90, seeded.

**`src/optimization/signal_manager.py`** (`TrafficSignalAgent`) enforces a 7 s minimum green, a 60 s maximum green (applied when a decision is made) and a 3 s yellow where the program defines one.

**`src/simulation/`** contains `data_collector.py` (training data generation) and `baseline.py` (standalone fixed-time run).

**`src/planning/`** implements Bi-Level Cyber-Physical Infrastructure Planning:
- `bottleneck_analyzer.py`: ranks signalized junctions by residual quadratic passenger delay ($\sum P_v \cdot W_v^2$), transit delay share, and queue spillbacks, exporting `experiments/bottleneck_report.json`.
- `generate_candidates.py`: uses SUMO `netconvert` to generate candidate `.net.xml.gz` geometries in `data/network/candidates/` (`dedicated_transit.net.xml.gz` and `turn_pocket.net.xml.gz`).
- `counterfactual_evaluator.py`: runs multi-seed evaluations (seeds `42`, `100`, `2026`) comparing baseline geometry against candidate physical interventions by person-hours saved per $1M CapEx, exporting `experiments/infrastructure_recommendations.json`.

## Repository structure

```text
trafficflow-ai/
├── main.py
├── requirements.txt
├── config/
│   └── osm.netccfg                  # Older network build configuration
├── models/
│   └── lgbm_passengers_15s.joblib
├── src/
│   ├── ml/                          # predictor.py, train_predictor.py
│   ├── optimization/                # objective.py, solver.py, signal_manager.py
│   ├── planning/                    # bottleneck_analyzer.py, generate_candidates.py, counterfactual_evaluator.py
│   ├── simulation/                  # data_collector.py, baseline.py
│   ├── engine/                      # TypeScript simulator for the web dashboard
│   ├── data/                        # bostonNetwork.json, experiments.json
|   ├── planning/
│   ├── main.tsx
│   └── index.css
├── experiments/
│   ├── run_multiseed.py
│   ├── aggregate_results.py
│   ├── plot_results.py
│   ├── bottleneck_report.json
│   ├── infrastructure_recommendations.json
│   ├── results_<mode>_seed<seed>.json
│   └── figures/
├── data/
│   ├── network/
│   │   ├── candidates/              # Counterfactual networks (dedicated_transit, turn_pocket)
│   │   ├── osm.sumocfg              # Simulation entry point
│   │   ├── osm.net.xml.gz           # Network used by osm.sumocfg
│   │   ├── boston.rou.xml           # Car routes
│   │   ├── boston.bus.trips.xml
│   │   ├── boston.tram.trips.xml    # rail_urban trips
│   │   ├── detectors.add.xml        # E2 lane-area detectors
│   │   ├── boston_bbox.osm.xml      # OpenStreetMap extract
│   │   ├── boston.net.xml, boston.netccfg
│   │   └── trips.trips.xml, e2output.xml
│   └── processed/
│       └── detector_dataset.csv
└── index.html, package.json, tsconfig.json, vite.config.ts, metadata.json
```

## Installation

**Prerequisites:** Python 3.9 or later and SUMO with TraCI. The results below were produced with Python 3.12.3 and SUMO 1.29.0.

```bash
git clone https://github.com/BEXXISSAM/trafficflow-ai.git
cd trafficflow-ai

# Point to your SUMO installation (main.py defaults to /usr/share/sumo)
export SUMO_HOME=/usr/share/sumo

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

Run all commands from the repository root with `.venv` activated.

```bash
python main.py --mode baseline --seed 42
python main.py --mode reactive --seed 42
python main.py --mode trafficflow --seed 42
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `trafficflow` | `baseline`, `reactive` or `trafficflow` |
| `--steps` | `1800` | Number of simulation steps |
| `--seed` | `42` | SUMO and solver seed |
| `--scale` | `1.0` | SUMO demand scaling factor |
| `--gui` | off | Use `sumo-gui` |

Each run writes `experiments/results_<mode>_seed<seed>.json`, **overwriting** any existing file. The name does not include `--scale` or `--steps`.

### Infrastructure planning (bottleneck diagnosis & counterfactuals)

```bash
# 1. Rank signalized junctions by residual person-delay and spillbacks
python src/planning/bottleneck_analyzer.py

# 2. Generate counterfactual candidate geometries via netconvert
python src/planning/generate_candidates.py

# 3. Evaluate baseline vs. candidate geometries across seeds 42, 100, and 2026
python src/planning/counterfactual_evaluator.py
```

### Multi-seed benchmark

`run_multiseed.py` runs the three modes with seeds 42, 100 and 2026. It **skips any result file that already exists**, so remove old results first to regenerate them.

```bash
rm -f experiments/results_{baseline,reactive,trafficflow}_seed*.json
python experiments/run_multiseed.py
python experiments/aggregate_results.py
```

### Training the predictor

```bash
python -m src.simulation.data_collector   # overwrites the dataset
python -m src.ml.train_predictor          # overwrites the model
```

### Figures

```bash
pip install matplotlib
python experiments/plot_results.py
```

The axis limits and the v1/v2 ablation values in `plot_results.py` are hard-coded from earlier experiments and do not suit the current Boston results.

## Benchmark results

Reproduced from commit `24756f3`: 1800 steps, scale 1.0, seeds 42, 100 and 2026, mean ± sample standard deviation. Lower is better.

| Metric | Baseline | Reactive TSP | TrafficFlow AI | TrafficFlow vs. Baseline |
| :--- | ---: | ---: | ---: | ---: |
| Person-delay (hours) | 580.23 ± 29.29 | **264.05 ± 54.96** | 340.78 ± 113.73 | -41.3% |
| Quadratic penalty score | 36072 ± 5498 | **14653 ± 4246** | 18397 ± 8126 | -49.0% |
| CO₂ (kg) | 1548.54 ± 36.27 | **1037.07 ± 75.04** | 1092.06 ± 149.16 | -29.5% |
| Car wait (s) | 105.67 ± 5.54 | 74.63 ± 17.60 | **65.47 ± 22.69** | -38.0% |
| Bus wait (s) | 104.12 ± 6.35 | **68.72 ± 17.19** | 70.08 ± 21.29 | -32.7% |
| Light rail / tram wait (s) | **81.37 ± 0.09** | 118.99 ± 2.27 | 119.36 ± 4.15 | +46.7% |

Metric definitions:

- **Person-delay:** persons on board summed over every step in which a vehicle moves slower than 0.1 m/s.
- **Quadratic penalty score:** the sum of persons × (current waiting time)² over the same steps, divided by 10⁶.
- **Wait:** the mean of the current waiting time over all halted vehicle-steps. It is not an average per trip.

With three seeds and large variance, the differences between Reactive TSP and TrafficFlow AI are not conclusive.

## Known limitations

- **The committed predictor does not match the network.** None of the 73 detector IDs it was trained on appear among the 251 detectors of the Boston network. Collect new data and retrain before drawing conclusions about the forecasting component.
- **Committed result files may not match the table above.** At commit `24756f3`, some are identical to results from other modes or predate `rail_urban` support. Regenerate them.
- **Synthetic demand.** Random trips do not represent real traffic or transit service.
- **Local decisions only.** Each intersection is optimized independently.
- **Teleporting is enabled** after 300 s and warnings are suppressed, which can hide gridlock.
- **The web dashboard is incomplete.** `src/main.tsx` imports `./App`, which is not in the repository.

## Roadmap

- Wire `TrafficFlow AI` (`ArrivalPredictor` + `SimulatedAnnealingController`) step callbacks directly into `src/planning/bottleneck_analyzer.py` and `src/planning/counterfactual_evaluator.py` alongside the static-signal counterfactual baseline.
- Retrain the predictor on Boston data and repeat the benchmark with more seeds.
- Improve light rail priority and add coordination between intersections.
- Use real transit routes and schedules.
- **AI Infrastructure Bottleneck & Counterfactual Evaluator** (implemented in `src/planning/`): identifies residual bottlenecks and compares physical interventions such as dedicated transit lanes and turn pockets via `netconvert` and multi-seed simulation.
