"""Receptor depletion (L133): availability masks, the state bookkeeping, and the kernel gate."""

import dataclasses

import numpy as np
import pytest

from fpsim import depletion, make_cluster
from fpsim.config import from_dict
from fpsim.jobs import config_hash
from fpsim.simulate import simulate

SMALL3 = from_dict({
    "name": "small3_depletion",
    "geometry": {"dim": 3, "cell_radius": 2.0, "gap": 0.5, "target_ring": 1, "rings_beyond_target": 1},
    "receptors": {"n_per_cell": 50},
    "sweeps": {"a": {"free_fraction": 0.05, "bound_dwell": [0.005, 1.0]}},
})
N_SITES = make_cluster(SMALL3.geometry).n_sites
N_PER = SMALL3.receptors.n_per_cell


def run(cfg=SMALL3, availability=None, n=300, t_max=30.0):
    return simulate(cfg, 1, n_molecules=n, t_max=t_max, availability=availability).molecules


def test_default_is_absent_from_to_dict_but_changes_the_hash():
    """A run with nothing depleted must keep the config hash every earlier run has."""
    assert "availability_hash" not in SMALL3.to_dict()["receptors"]
    depleted = dataclasses.replace(
        SMALL3, receptors=dataclasses.replace(SMALL3.receptors, availability_hash="deadbeef"))
    assert "availability_hash" in depleted.to_dict()["receptors"]
    assert config_hash(depleted) != config_hash(SMALL3)


def test_state_hash_roundtrip(tmp_path):
    state = depletion.new_state(N_SITES, N_PER)
    assert depletion.state_hash(state) == ""  # all available = the no-depletion sentinel
    state[3, 7] = False
    h = depletion.state_hash(state)
    assert h and len(h) == 12
    path = tmp_path / "state.npz"
    depletion.save_state(path, state)
    back = depletion.load_state(path)
    assert back.dtype == np.bool_ and np.array_equal(back, state)
    assert depletion.state_hash(back) == h


def test_all_available_reproduces_an_undepleted_run_exactly():
    """The project rule: a change with default settings reproduces a stored run bit-for-bit."""
    base = run()
    masked = run(availability=depletion.new_state(N_SITES, N_PER))
    for col in ("outcome", "t_end", "final_cell", "receptor_id", "n_steps", "time_free"):
        assert (base[col].to_numpy() == masked[col].to_numpy()).all(), col


def test_fully_depleted_receptors_never_capture():
    m = run(availability=np.zeros((N_SITES, N_PER), dtype=np.bool_))
    assert (m.outcome != "captured").all()
    assert (m.receptor_id == -1).all()
    assert m.outcome.value_counts().get("escaped", 0) > 0  # they leave instead


def test_half_depleted_matches_half_the_receptors():
    """A mask at fraction f should behave like f times as many receptors."""
    rng = np.random.default_rng(0)
    mask = rng.random((N_SITES, N_PER)) < 0.5
    masked = (run(availability=mask, n=600).outcome == "captured").mean()
    thinned = dataclasses.replace(SMALL3, receptors=dataclasses.replace(SMALL3.receptors, n_per_cell=N_PER // 2))
    thin = (run(thinned, n=600).outcome == "captured").mean()
    full = (run(n=600).outcome == "captured").mean()
    assert masked < full and thin < full
    assert masked == pytest.approx(thin, rel=0.35)


def test_consume_takes_the_capturing_receptor_first():
    state = depletion.new_state(N_SITES, N_PER)
    rng = np.random.default_rng(1)
    consumed = depletion.consume(state, np.array([4, 4, 9]), np.array([2, 2, 5]), 1.0, rng)
    assert consumed == {4: 2, 9: 1}
    assert not state[4, 2] and not state[9, 5]
    assert state[4].sum() == N_PER - 2  # one extra, drawn at random, for the repeat capture
    assert state[9].sum() == N_PER - 1


def test_consume_scales_with_weight_and_stops_when_a_cell_runs_out():
    state = depletion.new_state(N_SITES, N_PER)
    rng = np.random.default_rng(2)
    depletion.consume(state, np.array([4]), np.array([0]), 10.0, rng)
    assert state[4].sum() == N_PER - 10
    depletion.consume(state, np.array([4]), np.array([1]), 1000.0, rng)
    assert state[4].sum() == 0  # cannot consume more than the cell has


def test_consume_weight_is_right_on_average():
    rng = np.random.default_rng(3)
    totals = []
    for _ in range(200):
        state = depletion.new_state(4, N_PER)
        depletion.consume(state, np.array([1]), np.array([0]), 2.5, rng)
        totals.append(N_PER - state[1].sum())
    assert np.mean(totals) == pytest.approx(2.5, abs=0.15)  # stochastic rounding, unbiased


def test_recycle_is_a_no_op_at_zero_rate_and_restores_everything_when_fast():
    cells = np.arange(5)
    state = depletion.new_state(5, N_PER)
    state[:, :10] = False
    assert depletion.recycle(state, 0.0, 100.0, cells, np.random.default_rng(4)) == 0
    assert state[:, :10].sum() == 0
    assert depletion.recycle(state, 10.0, 100.0, cells, np.random.default_rng(5)) == 50
    assert state.all()


def test_by_ring_reports_each_ring():
    cluster = make_cluster(SMALL3.geometry)
    cells = cluster.cells_in_ring(1)
    state = depletion.new_state(N_SITES, N_PER)
    state[cells[0], :25] = False
    frac = depletion.by_ring(state, cells, cluster.ring)
    assert set(frac) == {1}
    assert frac[1] == pytest.approx(1 - 0.5 / len(cells), rel=1e-9)


def test_availability_shape_is_checked():
    with pytest.raises(ValueError, match="availability must be"):
        run(availability=np.ones((3, N_PER), dtype=np.bool_))
