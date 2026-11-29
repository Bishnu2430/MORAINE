"""P2 step 1: the flood solver's new physics against answers known exactly.

    .venv\\Scripts\\python pipeline\\scripts\\p2_solver.py

Checks friction, a breach inflow, open sides, rain and the height datum added to
pipeline/moraine/swe.py, then reruns the P0 checks (pipeline/scripts/p0_solver.py) to show nothing
broke. The checks were fixed in docs/p2/plan.md before the code was written. About ten minutes on
this laptop's CPU. Writes docs/p2/solver-checks.csv and docs/p2/solver-step1.png.

"gate" checks decide the exit code (0 only if all pass). "info" lines are measured and reported but
do not pass or fail.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))

from moraine import benchmarks as b  # noqa: E402
from moraine import plot  # noqa: E402

DOCS = PIPELINE.parent / "docs" / "p2"
ISLANDS = 4.0  # m: P0's still lake with islands
P0_FLOAT32_ISLANDS = 1.7e-2  # m/s: P0's fastest water in that lake at 5,200 m in float32, before the datum
SOUTH_LHONAK_ABOVE_CHUNGTHANG = 3700.0  # m, roughly: the lake at 5,200 m, Chungthang at about 1,500 m


@dataclass
class Check:
    name: str
    role: str  # "gate" or "info"
    passed: bool | None
    value: str
    limit: str
    detail: str


def gate(name, ok, value, limit, detail=""):
    return Check(name, "gate", bool(ok), value, limit, detail)


def info(name, value, detail=""):
    return Check(name, "info", None, value, "", detail)


def p0_checks(device: str) -> tuple[int, int]:
    """Rerun the P0 solver checks; returns (passed, total) of its gate checks."""
    out = PIPELINE / "out" / "p0_solver"
    subprocess.run([sys.executable, str(PIPELINE / "scripts" / "p0_solver.py"), "--device", device], check=False,
                   stdout=subprocess.DEVNULL)
    with open(out / "checks.csv", encoding="utf-8") as f:
        gates = [r for r in csv.DictReader(f) if r["role"] == "gate"]
    return sum(r["passed"] == "True" for r in gates), len(gates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="torch device: cpu here, cuda on a Colab GPU")
    parser.add_argument("--out", type=Path, default=DOCS, help="folder for the checks and chart")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = args.device

    print("Rain on a flat sealed basin, and on a basin with hills and islands ...", flush=True)
    flat = b.rain_on_flat_basin(device=dev)
    hills = b.rain_on_hills(device=dev)
    print("A breach hydrograph poured into a sealed basin ...", flush=True)
    poured = b.inflow_into_basin(device=dev)
    print("A dam break leaving through an open end ...", flush=True)
    leaving = b.ritter_1d(5.0, downstream=150.0, open_end=True, device=dev)
    walled = b.ritter_1d(5.0, downstream=150.0, device=dev)  # the same channel with a wall at the end
    print("Steady flow with Manning friction down a 1% slope ...", flush=True)
    channel = b.manning_channel(device=dev)
    print("Still lakes in float32, at 5,200 m and 3,700 m above the grid's lowest point ...", flush=True)
    high = b.lake_at_rest(ISLANDS, dtype=torch.float32, offset=b.LAKE_ELEVATION, device=dev)
    far = b.lake_at_rest(ISLANDS, dtype=torch.float32, offset=SOUTH_LHONAK_ABOVE_CHUNGTHANG, datum=0.0, device=dev)
    print("Speed with friction, an inflow and an open side ...", flush=True)
    speed = {}
    for name, dtype in (("float64", torch.float64), ("float32", torch.float32)):
        r = b.manning_channel(length=6400.0, width_cells=320, t_end=60.0, dtype=dtype, device=dev)
        speed[name] = r["cells"] * r["steps"] / r["seconds"]  # the solver's own time, not the set-up
    print("The P0 checks, rerun ...", flush=True)
    p0_passed, p0_total = p0_checks(dev)

    balances = {"flat rain": flat["balance"], "rain on hills": hills["balance"], "inflow": poured["balance"],
                "open end": leaving["balance"], "friction": channel["balance"]}
    worst = max(balances, key=balances.get)
    carried = channel["discharge"]
    checks = [
        gate("Rain on a flat sealed basin raises the water by exactly the rain", flat["max_error"] <= 1e-9,
             f"{flat['max_error']:.1e} m", "at most 1e-9 m",
             f"20 mm/h for 30 min, 60 mm/h for 30 min, onto dry ground: 40 mm everywhere; fastest water "
             f"{flat['max_speed']:.1e} m/s"),
        gate("Rain on a basin with hills and islands: water gained equals rain fallen", hills["gain_error"] <= 1e-10,
             f"{hills['gain_error']:.1e}", "at most 1e-10",
             f"{hills['fallen']:,.0f} m³ fell: a field from 0 to 100 mm/h for 20 min, then 30 mm/h for 10 min"),
        gate("A breach hydrograph poured into a sealed basin keeps its volume", poured["volume_error"] <= 1e-10,
             f"{poured['volume_error']:.1e}", "at most 1e-10",
             f"rising to 50 m³/s at 5 min, ending at 20 min: {poured['poured']:,.0f} m³ into 9 cells of dry ground"),
        gate("A dam break leaving through an open end matches Ritter's exact solution", leaving["error"] <= 0.03,
             f"{100 * leaving['error']:.2f}%", "at most 3%",
             f"5 m cells, open end 150 m downstream, 20 s after the dam fails: {100 * leaving['outflow_share']:.1f}% "
             f"of the water has left; a wall there instead gives {100 * walled['error']:.1f}%, as the wave reflects"),
        gate("Water in the grid plus water let out equals the start", leaving["balance"] <= 1e-10,
             f"{leaving['balance']:.1e}", "at most 1e-10", "the open-end dam break"),
        gate("Friction gives Manning's normal depth", channel["error"] <= 0.01, f"{channel['depth']:.4f} m",
             f"within 1% of {channel['normal']:.4f} m",
             f"10 m²/s down a 1% slope, n = 0.05, 3 km channel open at the foot, after 1 hour; mean over the middle "
             f"third, {100 * channel['error']:.3f}% off, cells within {100 * channel['spread']:.2f}% of each other"),
        gate("Every run accounts for its water", balances[worst] <= 1e-10, f"{balances[worst]:.1e}", "at most 1e-10",
             f"start + poured + rained + clamp - let out, against the water there; worst: {worst}"),
        gate("float32 at 5,200 m: a still lake with islands stays still", high["max_speed"] <= 1e-3,
             f"{high['max_speed']:.1e} m/s", "at most 1e-3 m/s",
             f"fastest water after 120 s; P0 measured {P0_FLOAT32_ISLANDS:.1e} m/s before elevations were held "
             f"above the grid's lowest point"),
        gate("Nothing from P0 breaks", p0_passed == p0_total, f"{p0_passed} of {p0_total}", "all",
             "pipeline/scripts/p0_solver.py rerun with the new solver"),
        info("Discharge stored in the friction channel", f"{carried:.3f} m²/s",
             f"{100 * (1 - carried / 10):.1f}% under the 10 m²/s poured in: friction acts after each step's pull "
             "of gravity, so the stored value sits just under what each step carries, which averages 10 and sets "
             "the depth"),
        info("float32, a still lake 3,700 m above the grid's lowest point", f"{far['max_speed']:.1e} m/s",
             "South Lhonak above Chungthang: here the datum cannot help; P2 step 2 compares float32 with float64 "
             "on the real valley"),
        info("Speed on this laptop's CPU", f"{speed['float64'] / 1e6:.2f} M cell-steps/s float64, "
             f"{speed['float32'] / 1e6:.2f} M float32",
             "102,400 cells with friction, an inflow and an open side; P0 measured 0.54 and 0.83 without them"),
    ]

    with open(args.out / "solver-checks.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["check", "role", "passed", "value", "limit", "detail"])
        for c in checks:
            writer.writerow([c.name, c.role, "" if c.passed is None else c.passed, c.value, c.limit, c.detail])
    chart = args.out / "solver-step1.png"
    plot.plot_solver_step1(leaving, 150.0, b.T_END, b.H0, channel, chart)

    print("\nChecks against exact answers:")
    for c in checks:
        mark = "INFO" if c.role == "info" else ("PASS" if c.passed else "FAIL")
        limit = f"  (limit: {c.limit})" if c.limit else ""
        print(f"  {mark}  {c.name}: {c.value}{limit}")
        if c.detail:
            print(f"        {c.detail}")
    gates = [c for c in checks if c.role == "gate"]
    passed = sum(c.passed for c in gates)
    print(f"\n{passed} of {len(gates)} gate checks passed. Chart: {chart}")
    return 0 if passed == len(gates) else 1


if __name__ == "__main__":
    sys.exit(main())
