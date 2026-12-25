"""
Step 2: Automated Candidate Infrastructure Generator (via SUMO netconvert)
Reads top bottlenecks from experiments/bottleneck_report.json and produces
valid, signal-consistent counterfactual .net.xml.gz networks in data/network/candidates/.
"""

import json
import subprocess
from pathlib import Path
import sumolib


def generate_candidate_networks(
    baseline_net: str,
    report_path: str = "experiments/bottleneck_report.json",
    out_dir: str = "data/network/candidates",
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("experiments/.tmp_net")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with open(report_path) as f:
        report = json.load(f)

    bottlenecks = report["ranked_bottlenecks"]
    net = sumolib.net.readNet(baseline_net)

    # Collect top transit-heavy bottleneck edges and top overall bottleneck edges
    transit_edges = []
    capacity_edges = []
    for b in bottlenecks[:5]:
        for e_info in b["worst_approach_edges"]:
            eid = e_info["edge_id"]
            if net.hasEdge(eid):
                capacity_edges.append(eid)
                if b["transit_delay_share_pct"] >= 50.0:
                    transit_edges.append(eid)

    transit_edges = list(dict.fromkeys(transit_edges))
    capacity_edges = list(dict.fromkeys(capacity_edges))

    # --- Candidate 1: Dedicated Transit / Green Line Priority Lanes ---
    edg_transit = tmp_dir / "dedicated_transit.edg.xml"
    with open(edg_transit, "w") as f:
        f.write("<edges>\n")
        for eid in transit_edges:
            edge = net.getEdge(eid)
            n_lanes = edge.getLaneNumber()
            # Only restrict lane 0 to transit if multi-lane, or add a dedicated transit lane if 1-lane
            if n_lanes >= 2:
                f.write(f'    <edge id="{eid}">\n')
                f.write('        <lane index="0" allow="bus tram rail_urban emergency"/>\n')
                f.write("    </edge>\n")
            else:
                f.write(f'    <edge id="{eid}" numLanes="2">\n')
                f.write('        <lane index="0" allow="bus tram rail_urban emergency"/>\n')
                f.write('        <lane index="1" disallow="tram rail_urban"/>\n')
                f.write("    </edge>\n")
        f.write("</edges>\n")

    out_transit = Path(out_dir) / "dedicated_transit.net.xml.gz"
    subprocess.run(
        [
            "netconvert",
            "-s", baseline_net,
            "-e", str(edg_transit),
            "-o", str(out_transit),
            "--ignore-errors.edge-type",
        ],
        check=True,
    )
    print(f"Generated: {out_transit} (modified {len(transit_edges)} transit bottleneck edges)")

    # --- Candidate 2: Extended Queue Storage / Turn Pockets ---
    edg_pocket = tmp_dir / "turn_pocket.edg.xml"
    with open(edg_pocket, "w") as f:
        f.write("<edges>\n")
        for eid in capacity_edges:
            edge = net.getEdge(eid)
            new_lanes = edge.getLaneNumber() + 1
            f.write(f'    <edge id="{eid}" numLanes="{new_lanes}"/>\n')
        f.write("</edges>\n")

    out_pocket = Path(out_dir) / "turn_pocket.net.xml.gz"
    subprocess.run(
        [
            "netconvert",
            "-s", baseline_net,
            "-e", str(edg_pocket),
            "-o", str(out_pocket),
            "--ignore-errors.edge-type",
        ],
        check=True,
    )
    print(f"Generated: {out_pocket} (widened {len(capacity_edges)} bottleneck approach edges)")


if __name__ == "__main__":
    nets = [
        p for p in (list(Path(".").rglob("*.net.xml.gz")) + list(Path(".").rglob("*.net.xml")))
        if "candidates" not in str(p)
    ]
    generate_candidate_networks(str(nets[0]))
