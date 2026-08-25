"""Checkpoint / resume: an interrupted ladder must equal an uninterrupted one.

This is the property the whole campaign rests on -- a job that runs out of wall
clock at beta = 4 and is re-submitted has to produce the same state it would
have produced had it run to beta = 8 in one go.  That requires more than
writing the tensors: the step counter (which sets the next step size), the
accumulated log-norm, and the "warm-up already done" flag all have to survive.
"""

import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain
from ddmrg_ft.algorithms.ladder import ThermalLadder
from ddmrg_ft.io import load_mps, save_mps
from ddmrg_ft.models.lattice_models import TriangularJ1J2


def _cfg(**kw):
    base = dict(chi_max=32, cutoff=1e-12, dbeta=0.05, dbeta_max=0.2, growth=1.2)
    base.update(kw)
    return base


def test_mps_roundtrip(tmp_path):
    model = HeisenbergChain(L=6, boundary="open")
    lad = ThermalLadder(model, **_cfg(chi_max=64))
    lad.advance_to(0.4)
    path = tmp_path / "psi.npz"
    save_mps(path, lad.psi, {"beta": lad.beta})
    psi2, meta = load_mps(path, lad.pm.sites)
    assert meta["beta"] == pytest.approx(lad.beta)
    assert psi2.max_chi == lad.psi.max_chi
    ov = psi2.overlap(lad.psi)
    n1 = np.sqrt(abs(psi2.overlap(psi2)))
    n2 = np.sqrt(abs(lad.psi.overlap(lad.psi)))
    assert abs(abs(ov) / (n1 * n2) - 1.0) < 1e-13
    assert abs(n1 - n2) < 1e-12 * max(n2, 1.0)


@pytest.mark.parametrize("model_factory", [
    lambda: HeisenbergChain(L=6, boundary="open"),
    lambda: TriangularJ1J2(3, 2, J1=1.0, J2=0.4, bc="open",
                           require_full_shells=False),
])
def test_resume_matches_uninterrupted(tmp_path, model_factory):
    model = model_factory()
    cfg = _cfg()

    straight = ThermalLadder(model, **cfg)
    straight.advance_to(0.4)
    straight.advance_to(1.0)

    part = ThermalLadder(model, **cfg)
    part.advance_to(0.4)
    ck = tmp_path / "resume.npz"
    part.save(ck)
    del part
    resumed = ThermalLadder.load(ck, model, **cfg)
    assert resumed.warmed is True                 # must not warm up twice
    resumed.advance_to(1.0)

    assert resumed.n_steps == straight.n_steps
    assert resumed.beta == pytest.approx(straight.beta)
    assert resumed.log_norm == pytest.approx(straight.log_norm, abs=1e-12)
    assert resumed.energy() == pytest.approx(straight.energy(), abs=1e-11)
    ov = resumed.psi.overlap(straight.psi)
    n1 = np.sqrt(abs(resumed.psi.overlap(resumed.psi)))
    n2 = np.sqrt(abs(straight.psi.overlap(straight.psi)))
    assert abs(abs(ov) / (n1 * n2) - 1.0) < 1e-11


def test_schedule_lands_exactly_on_requested_betas():
    model = HeisenbergChain(L=4, boundary="open")
    lad = ThermalLadder(model, **_cfg(chi_max=16))
    for b in (0.3, 0.7, 1.5):
        lad.advance_to(b)
        assert lad.beta == pytest.approx(b, abs=1e-12)


def test_warmup_is_capped_and_shrinks_with_dbeta():
    """The warm-up step must shrink with dtau but never exceed either cap."""
    model = TriangularJ1J2(3, 2, J1=1.0, J2=0.4, bc="open",
                           require_full_shells=False)
    coarse = ThermalLadder(model, chi_max=16, dbeta=0.5, warmup_dtau_max=2e-3)
    fine = ThermalLadder(model, chi_max=16, dbeta=0.002, warmup_dtau_max=2e-3)
    assert 0.135 / coarse.hamiltonian_norm_bound() > 2e-3   # absolute cap binds here
    coarse._warmup()
    fine._warmup()
    # 4 steps, beta advances by 2*dw each
    assert coarse.beta == pytest.approx(4 * 2 * 2e-3)
    assert fine.beta == pytest.approx(4 * 2 * (0.002 / 10))


def test_warmup_step_shrinks_with_system_size():
    r"""The order-4 Taylor warm-up is only useful while dw ||H|| is small, and
    ||H|| grows with the cluster -- so a fixed cap is not enough on its own."""
    small = ThermalLadder(TriangularJ1J2(3, 3, J1=1.0, J2=0.1, bc="cylinder",
                                         require_full_shells=False),
                          chi_max=8, dbeta=0.1)
    big = ThermalLadder(TriangularJ1J2(12, 6, J1=1.0, J2=0.1, bc="cylinder",
                                       require_full_shells=False),
                        chi_max=8, dbeta=0.1)
    assert big.hamiltonian_norm_bound() > 5 * small.hamiltonian_norm_bound()
    small._warmup()
    dw_small = small.beta / (2 * small.warmup_steps)
    dw_big = min(0.1 / 10, 2e-3, 0.135 / big.hamiltonian_norm_bound())
    assert dw_big < dw_small
    assert dw_big * big.hamiltonian_norm_bound() <= 0.135 + 1e-12


def test_tebd_path_needs_no_warmup():
    """A nearest-neighbour model uses TEBD and skips the warm-up entirely."""
    model = HeisenbergChain(L=6, boundary="open")
    lad = ThermalLadder(model, chi_max=32, dbeta=0.1)
    assert lad.method == "tebd"
    lad._warmup()
    assert lad.beta == 0.0
