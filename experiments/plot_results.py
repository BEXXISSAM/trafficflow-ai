import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 100, 2026]
MODES = ["baseline", "reactive", "trafficflow"]
MODE_LABELS = ["Baseline\n(Fixed-Time)", "Reactive TSP\n(Greedy)", "trafficflow AI\n(Predictive SA)"]
COLORS = ["#6c757d", "#e07a5f", "#2a9d8f"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 300,
})


def load_all_seeds():
    data = {m: [] for m in MODES}
    for m in MODES:
        for s in SEEDS:
            with open(EXP_DIR / f"results_{m}_seed{s}.json", "r", encoding="utf-8") as f:
                data[m].append(json.load(f))
    return data


def plot_modal_wait(data):
    modes_veh = [("tram", "tramway\n(260 pax)"), ("bus", "Urban bus / Bus\n(55 pax)"), ("passenger", "Private Car\n(1.4 pax)")]
    x = np.arange(len(modes_veh))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, (m, label, color) in enumerate(zip(MODES, MODE_LABELS, COLORS)):
        means = [np.mean([r["avg_wait_sec"][vk] for r in data[m]]) for vk, _ in modes_veh]
        stds = [np.std([r["avg_wait_sec"][vk] for r in data[m]], ddof=1) for vk, _ in modes_veh]
        bars = ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=label.replace("\n", " "),
            color=color,
            edgecolor="black",
            linewidth=0.7,
            alpha=0.92,
        )
        for bar, mean_val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{mean_val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("Mean Waiting Time (seconds)")
    ax.set_title("Multimodal Waiting Time Comparison Across 3 Seeds (Mean ± SD)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in modes_veh])
    ax.set_ylim(0, 125)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_modal_wait.png", dpi=300)
    plt.close(fig)


def plot_delay_metrics(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    metrics = [
        ("linear_person_delay_hrs", "Total Person-Delay (Hours)", 230),
        ("quad_person_delay_score", "Quadratic Delay Penalty Score", 13500),
    ]

    for ax, (key, ylabel, ylim) in zip(axes, metrics):
        means = [np.mean([r[key] for r in data[m]]) for m in MODES]
        stds = [np.std([r[key] for r in data[m]], ddof=1) for m in MODES]

        bars = ax.bar(
            MODE_LABELS,
            means,
            yerr=stds,
            capsize=5,
            color=COLORS,
            edgecolor="black",
            linewidth=0.8,
            width=0.52,
            alpha=0.88,
        )

        # Overlay individual seed scatter points
        for idx, m in enumerate(MODES):
            vals = [r[key] for r in data[m]]
            ax.scatter(
                [idx] * len(vals),
                vals,
                color="#1d3557",
                zorder=5,
                s=32,
                label="Individual Seeds (42, 100, 2026)" if idx == 0 else "",
            )

        for bar, mean_val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (ylim * 0.02),
                f"{mean_val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_title("(a) Cumulative Person-Delay")
    axes[1].set_title("(b) Quadratic Fairness Penalty")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_person_delay.png", dpi=300)
    plt.close(fig)


def plot_v1_vs_v2_ablation():
    # Seed = 42 ablation logged in experimental protocol (v1 L2 uncalibrated vs v2 L1 + hysteresis)
    categories = ["Tramway Wait (s)", "Bus Wait (s)", "Car Wait (s)", "Person-Delay (hrs)"]
    v1_vals = [21.71, 113.92, 101.73, 124.02]
    v2_vals = [21.46, 37.98, 46.42, 28.05]

    x = np.arange(len(categories))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    b1 = ax.bar(x - width / 2, v1_vals, width, label="trafficflow v1 (L2 Loss, No Switch Penalty)", color="#f4a261", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x + width / 2, v2_vals, width, label="trafficflow v2 (L1 Noise Filter + Switch Penalty)", color="#2a9d8f", edgecolor="black", linewidth=0.7)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Metric Value (Lower is Better)")
    ax.set_title("Ablation Study: Impact of L1 Noise Thresholding & Phase-Switch Hysteresis (Seed 42)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 140)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_v1_vs_v2_ablation.png", dpi=300)
    plt.close(fig)


def main():
    data = load_all_seeds()
    plot_modal_wait(data)
    plot_delay_metrics(data)
    plot_v1_vs_v2_ablation()
    print(f"Saved 3 publication figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()