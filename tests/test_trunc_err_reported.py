r"""Imaginary-time evolution must report the weight it threw away.

``ThermalLadder`` accumulates ``info.get("trunc_err", 0.0)`` and writes it into
every rung of ``ladder.json``.  ``tdvp_imaginary_time`` did not put that key in
its returned dict, so the ``.get`` default fired and **every rung of every 2D
run recorded exactly 0.0** -- while ``chi`` sat pinned at ``chi_max``, i.e.
while it was certainly truncating.

That combination is worse than having no diagnostic.  A blank field invites a
check; a hard zero next to a saturated bond dimension reads as "converged", and
it read that way for the whole first day of the J1-J2 campaign.  What it was
hiding: on the 6x6 cylinder at :math:`J_2 = 0`, :math:`S(\mathbf b_2/2)` at
:math:`\chi = 256` came out 77% above the :math:`\chi = 512` answer below
:math:`T \approx 0.1`, which inverted the low-temperature trend of
:math:`S_K/S_M` -- the quantity the phase diagram is read from.

2D is *always* the TDVP path, because a lattice mapped onto a chain is
long-ranged and no Trotter splitting exists for it, so this affected every
production number.

The reported value is a **lower bound**: ``canonical_form`` and
``move_center_to`` also truncate and do not report.  These tests pin the two
things that matter -- the key exists, and it is nonzero exactly when the run is
actually discarding weight.
"""

import numpy as np
import pytest

from ddmrg_ft.algorithms.tebd import tdvp_imaginary_time
from ddmrg_ft import HeisenbergChain


def _model(L=8):
    return HeisenbergChain(L=L, boundary="open")


def _start(model, chi):
    """A state with real entanglement, so a small chi_max has something to cut."""
    pm = model.purify("diff")
    psi = pm.infinite_temperature_state(None)
    psi, _ = tdvp_imaginary_time(psi, pm.H_P, 0.25, dtau=0.05, chi_max=chi,
                                 cutoff=1e-12, warmup_steps=2)
    return pm, psi


def test_the_key_is_present():
    """The absence of the key is the whole bug: ``.get`` then defaults to zero."""
    model = _model()
    pm, psi = _start(model, 64)
    _, info = tdvp_imaginary_time(psi, pm.H_P, 0.1, dtau=0.05, chi_max=64,
                                  cutoff=1e-12, warmup_steps=0)
    assert "trunc_err" in info, "tdvp_imaginary_time must report discarded weight"
    assert info["trunc_err"] >= 0.0


def test_a_tight_chi_reports_more_than_a_loose_one():
    """The number has to *mean* something, not just exist."""
    model = _model()
    pm, psi = _start(model, 64)

    _, tight = tdvp_imaginary_time(psi.copy(), pm.H_P, 0.2, dtau=0.05,
                                   chi_max=4, cutoff=1e-14, warmup_steps=0)
    _, loose = tdvp_imaginary_time(psi.copy(), pm.H_P, 0.2, dtau=0.05,
                                   chi_max=256, cutoff=1e-14, warmup_steps=0)

    assert tight["trunc_err"] > 0.0, "chi_max=4 must discard weight"
    assert tight["trunc_err"] > loose["trunc_err"]


def test_the_ladder_records_it_per_rung():
    """End to end: what lands in ladder.json is what the evolution reported."""
    from ddmrg_ft.algorithms.ladder import ThermalLadder

    lad = ThermalLadder(_model(), chi_max=8, cutoff=1e-14, dbeta=0.05,
                        dbeta_max=0.05, warmup_steps=1)
    lad.advance_to(0.4)
    assert lad.trunc_err > 0.0, (
        "a ladder pinned at chi_max=8 that reports zero discarded weight is "
        "not measuring anything")
