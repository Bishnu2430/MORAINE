"""Fast checks of the flood solver on small grids. The full P0 run is pipeline/scripts/p0_solver.py."""

import numpy as np
import torch

from moraine import benchmarks as b
from moraine.swe import G, Solver


def test_ritter_exact_solution_conserves_water():
    # The water that left the reservoir (h0 * c0 * t) is exactly the water in the moving wave
    t, dx = 20.0, 0.05
    x = np.arange(-600, 600, dx) + dx / 2
    released = b.H0 * np.sqrt(G * b.H0) * t
    in_wave = b.ritter_depth(x, t)[x > -np.sqrt(G * b.H0) * t].sum() * dx
    assert abs(in_wave - released) / released < 1e-4


def test_order_of_accuracy_reads_a_slope():
    assert abs(b.order_of_accuracy([10, 5, 2.5], [0.04, 0.01, 0.0025]) - 2.0) < 1e-12


def test_small_dam_break_matches_ritter_and_keeps_its_water():
    r = b.ritter_1d(10.0)
    assert r["error"] < 0.03
    assert r["volume_change"] < 1e-12
    assert r["clamped_share"] == 0.0
    assert abs(b.ritter_front(b.T_END) - r["front"]) < 6 * 10.0


def test_dam_break_along_y_is_the_transpose_of_along_x():
    along_x = b.ritter_1d(20.0)
    along_y = b.ritter_1d(20.0, axis="y")
    assert np.array_equal(along_x["full"], along_y["full"].T)


def test_dam_break_down_a_slope_follows_the_moving_frame_solution():
    r = b.ritter_1d(10.0, slope=0.3, upstream=300.0, downstream=450.0, t_end=10.0)
    assert r["error"] < 0.05


def test_lake_at_rest_over_a_covered_bed_stays_still():
    r = b.lake_at_rest(12.0, n=20, dx=50.0, t_end=30.0)
    assert r["dry_share"] == 0.0
    assert r["max_speed"] < 1e-10
    assert r["max_surface_change"] < 1e-10


def test_lake_at_rest_with_islands_stays_still_only_with_pools():
    pools = b.lake_at_rest(4.0, n=40, dx=25.0, t_end=30.0)
    tilted = b.lake_at_rest(4.0, n=40, dx=25.0, t_end=30.0, shoreline="kp07")
    assert pools["dry_share"] > 0.01
    assert pools["max_speed"] < 1e-10
    assert tilted["max_speed_deep"] > 0.01  # the 2007 surface sets shoreline water moving


def test_still_water_depths_give_back_their_level():
    solver = Solver(b.lake_bed(20, 50.0), 50.0)
    depth = solver.still_water(4.0)
    padded = torch.nn.functional.pad(depth, (2, 2, 2, 2))  # interior of a padded grid; ghosts unused here
    level = solver._pool_level(padded)[2:-2, 2:-2] + solver.datum  # held above the datum (the lowest corner)
    wet = depth > 0
    assert torch.allclose(level[wet], torch.full_like(level[wet], 4.0), atol=1e-12)


def test_sloshing_bowl_keeps_its_shoreline():
    r = b.thacker_bowl(dx=100.0, orbits=0.5)
    assert r["error"] < 0.05
    assert r["iou"] > 0.9
    assert r["volume_change"] < 1e-12


def test_dry_bed_stays_dry_and_time_steps_stop_on_time():
    solver = Solver(np.zeros((5, 9)), 10.0)
    s = solver.state(np.zeros((4, 8)))
    s.w[1, 3] += 1.0  # a single wet cell in a dry basin
    s.w = s.w.clone()
    solver.run(s, 2.5)
    assert abs(s.t - 2.5) < 1e-12
    assert float(solver.depth(s).min()) >= 0.0
    assert abs(solver.volume(s) - 100.0) < 1e-9


def test_float32_runs():
    r = b.ritter_1d(20.0, dtype=torch.float32)
    assert r["error"] < 0.05


# --- P2 step 1 ---------------------------------------------------------------------------------------

def test_rain_on_a_flat_sealed_basin_adds_exactly_the_rain():
    from moraine.swe import Rain
    solver = Solver(np.zeros((5, 5)), 50.0, rain=Rain([0.0, 600.0, 1200.0], [20.0, 60.0]), max_dt=60.0)
    s = solver.run(solver.state(np.zeros((4, 4))), 1500.0)
    expected = (20.0 * 600 + 60.0 * 600) / 1000 / 3600  # 13.3 mm
    assert float((solver.depth(s) - expected).abs().max()) < 1e-12
    assert solver.balance(s) < 1e-12


def test_a_breach_hydrograph_keeps_its_volume_and_steps_stop_at_its_corners():
    from moraine.swe import Inflow
    weights = np.zeros((10, 10))
    weights[2, 2] = 1.0
    inflow = Inflow([10.0, 70.0, 200.0], [0.0, 30.0, 0.0], weights)
    assert abs(inflow.volume() - 0.5 * 30.0 * 190.0) < 1e-9
    assert abs(inflow.volume(70.0) - 0.5 * 30.0 * 60.0) < 1e-9
    solver = Solver(b.lake_bed(10, 20.0), 20.0, inflow=inflow)
    s = solver.run(solver.state(np.zeros((10, 10))), 250.0)
    assert abs(solver.volume(s) - inflow.volume()) / inflow.volume() < 1e-12
    assert solver.balance(s) < 1e-12


def test_an_open_end_lets_the_dam_break_out_without_disturbing_it():
    r = b.ritter_1d(20.0, downstream=150.0, open_end=True)
    assert r["outflow_share"] > 0.01  # the front has gone out
    walled = b.ritter_1d(20.0, downstream=150.0)
    assert walled["error"] > 2 * r["error"]  # a wall there instead reflects the wave
    assert r["error"] < 0.05
    assert r["balance"] < 1e-12


def test_friction_settles_to_manning_normal_depth():
    r = b.manning_channel(length=900.0, dx=30.0, width_cells=2, t_end=900.0)
    assert r["error"] < 0.01
    assert r["balance"] < 1e-12


def test_friction_slows_shallow_fast_water_but_never_reverses_it():
    solver = Solver(np.zeros((3, 4)), 10.0, manning=0.5)
    s = solver.state(np.full((2, 3), 0.01), hu=np.full((2, 3), 0.05))  # 1 cm deep at 5 m/s
    solver._friction(s, 1.0)
    assert bool((s.hu > 0).all()) and bool((s.hu < 0.05).all())


def test_the_datum_keeps_float32_still_at_altitude():
    r = b.lake_at_rest(4.0, n=40, dx=25.0, t_end=30.0, offset=5200.0, dtype=torch.float32)
    assert r["max_speed"] < 1e-3


def test_open_sides_and_sources_are_checked():
    import pytest
    from moraine.swe import Inflow
    with pytest.raises(ValueError):
        Solver(np.zeros((3, 3)), 10.0, open_sides=("north",))
    with pytest.raises(ValueError):
        Solver(np.zeros((3, 3)), 10.0, inflow=Inflow([0.0, 1.0], [1.0, 1.0], np.full((2, 2), 0.3)))
