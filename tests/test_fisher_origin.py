r"""The QFI integral must include the interval from zero to the first grid point.

A frequency grid produced for a broadened spectrum naturally starts one spacing
in -- there is no reason to solve at :math:`\omega = 0` if you are only ever
going to plot the result.  But the QFI is an *integral*, and a trapezoid over
the sampled points alone silently omits :math:`[0, \omega_1]`.  At a broadening
comparable to that spacing, that slice is a real piece of the quasi-elastic
peak: on a production spectrum it was worth 1.9% of :math:`f_Q`, and it made the
detailed-balance sum rule come out at 71% of :math:`\langle A^\dagger
A\rangle_T` instead of ~100%.

The kernel vanishes identically at the origin, so including :math:`\omega = 0`
cannot change the integrand there -- it only extends the range.  These tests pin
both halves of that statement.
"""

import numpy as np
import pytest

from ddmrg_ft.observables import qfi_from_spectrum, qfi_weight


def test_kernel_vanishes_at_the_origin():
    """Nothing else here is safe unless this is exactly zero."""
    for beta in (0.1, 1.0, 10.0):
        assert qfi_weight(np.array([0.0]), beta)[0] == 0.0


def test_including_the_origin_extends_the_range_and_raises_f_Q():
    r"""A Lorentzian centred at finite omega, on a grid starting one spacing in."""
    eta, w0, beta = 0.8, 1.5, 1.0
    dw = eta / 1.5
    w = w0 * 0 + np.arange(1, 16) * dw                    # starts at dw, not 0
    S = (eta / np.pi) / ((w - w0) ** 2 + eta ** 2)

    without = qfi_from_spectrum(w, S, beta, eta=eta).f_Q
    S0 = (eta / np.pi) / (w0 ** 2 + eta ** 2)
    with_ = qfi_from_spectrum(np.concatenate([[0.0], w]),
                              np.concatenate([[S0], S]), beta, eta=eta).f_Q

    # the omitted slice carries real weight, and omitting it can only lose
    assert with_ > without
    assert (with_ - without) / with_ > 1e-3
    # ...and it is exactly the trapezoid over [0, dw], whose left end is zero
    expected = 0.5 * dw * qfi_weight(np.array([dw]), beta)[0] * S[0]
    assert with_ - without == pytest.approx(expected, rel=1e-12)


def test_a_grid_that_already_contains_the_origin_is_unchanged_by_adding_it():
    eta, beta = 0.4, 2.0
    w = np.arange(0, 20) * (eta / 2.0)
    S = (eta / np.pi) / ((w - 1.0) ** 2 + eta ** 2)
    a = qfi_from_spectrum(w, S, beta, eta=eta).f_Q
    b = qfi_from_spectrum(np.concatenate([[0.0], w]),
                          np.concatenate([[S[0]], S]), beta, eta=eta).f_Q
    assert a == pytest.approx(b, rel=1e-12)


def test_all_nonpositive_grid_still_raises():
    with pytest.raises(ValueError):
        qfi_from_spectrum(np.array([-1.0, 0.0]), np.array([1.0, 1.0]), 1.0)
