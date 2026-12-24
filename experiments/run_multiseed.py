import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAIN_PY = PROJECT_ROOT / "main.py"
EXP_DIR = PROJECT_ROOT / "experiments"

SEEDS = [42, 100, 2026]
MODES = ["baseline", "reactive", "trafficflow"]


def main() -> None:
    for seed in SEEDS:
        for mode in MODES:
            out_file = EXP_DIR / f"results_{mode}_seed{seed}.json"
            if out_file.exists():
                print(f"[SKIP] {out_file.name} already exists.")
                continue

            print(f"[RUN] python3 main.py --mode {mode} --seed {seed}")
            subprocess.run(
                [sys.executable, str(MAIN_PY), "--mode", mode, "--seed", str(seed)],
                cwd=str(PROJECT_ROOT),
                check=True,
            )


if __name__ == "__main__":
    main()