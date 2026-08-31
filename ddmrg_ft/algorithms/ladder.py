r"""A resumable imaginary-time ladder.

:meth:`ThermalDDMRG.thermalize` cools from :math:`\beta = 0` in one call, which
is the right interface for a benchmark and the wrong one for a campaign: a
temperature sweep is a single long chain of steps whose *end* is not known in
advance -- "how low do we have to go" is only answerable after looking at the
data -- and it has to survive a wall clock running out somewhere in the middle.

:class:`ThermalLadder` is that chain made explicit.  It owns
:math:`(|\Psi\rangle, \log\lVert\cdot\rVert, \tau)`, takes steps, writes a
checkpoint whenever asked, and can be reconstructed from the last one.  Two
things follow that the one-shot interface cannot express:

* **the warm-up happens once**, at :math:`\tau = 0`, not again on every resume
  (the Taylor steps exist only to open bond directions from a product state);
* **the step size may grow**.  The local error of one two-site TDVP step is set
  by :math:`\delta\tau` times the spread of the *remaining* thermal weight,
  and that spread collapses as :math:`\beta` grows -- the state stops moving.
  A schedule that keeps :math:`\delta\tau` at its :math:`\beta\to0` value all
  the way down spends most of its steps re-converging a state that is not
  changing.  ``growth`` ramps :math:`\delta\tau` geometrically to
  ``dbeta_max``; set ``growth=1.0`` for a fixed step.

The step size is always clipped so that the ladder lands *exactly* on a
requested :math:`\beta`, which keeps the rungs comparable across runs.
"""

from __future__ import annotations

import time

import numpy as np

from .spectral import ThermalState
from .tebd import (bond_hamiltonians, taylor_imaginary_step, tebd_imaginary_time,
                   tdvp_imaginary_time)

__all__ = ["ThermalLadder"]


class ThermalLadder:
    r"""Imaginary-time evolution of a purification, one resumable chain.

    Parameters
    ----------
    model : SpinChain
        The *physical* model; the purification is built internally.
    mode, sector
        Purification charge convention, as in :class:`ThermalDDMRG`.
    chi_max, cutoff
        Truncation control for the evolution.
    dbeta, dbeta_max, growth
        Step schedule in :math:`\beta` (note: the state is evolved to
        :math:`\beta/2`, so one step advances imaginary time by
        ``dbeta/2``).  Step :math:`n` uses
        ``min(dbeta_max, dbeta * growth**n)``.
    method : {'auto', 'tdvp', 'tebd'}
        ``'auto'`` picks TEBD only if every term is nearest-neighbour in the
        MPS ordering, which no 2D lattice is.
    warmup_steps, warmup_dtau_max : int, float
        Taylor warm-up taken once at :math:`\tau = 0` (long-range models only):
        ``warmup_steps`` steps of ``min(dbeta/10, warmup_dtau_max)``.  The cap
        is not cosmetic -- see :meth:`_warmup`.
    one_site_after : int or None
        Switch to the single-site TDVP integrator once the state has been at
        ``chi_max`` for this many consecutive steps -- see
        :meth:`_use_one_site`.  **Default ``None``: two-site throughout.**
        The single-site path is roughly a factor :math:`d` cheaper per bond and
        is the obvious way to extend a ladder to lower temperature, but it is
        not yet trusted: in imaginary time its backward bond step
        :math:`e^{+\delta\tau H_0/2}` is unbounded, so it amplifies any
        direction the state carries with negligible weight and a large
        effective energy.  Splitting with a truncating SVD removes the ones the
        warm-up leaves behind, but on a six-site test the effective bond energy
        still ran outside the spectrum of :math:`H`, which the two-site
        integrator never does.  Treat it as experimental until that is
        understood; ``tests/test_tdvp1.py`` records the state of play.
    """

    def __init__(self, model, mode: str = "diff", sector=None, chi_max: int = 256,
                 cutoff: float = 1e-10, dbeta: float = 0.02, dbeta_max: float = None,
                 growth: float = 1.0, method: str = "auto", warmup_steps: int = 4,
                 warmup_dtau_max: float = 2e-3, one_site_after: int | None = None,
                 trotter_order: int = 4,
                 verbose: bool = False):
        self.model = model
        self.pm = model.purify(mode)
        self.mode, self.sector = mode, sector
        self.chi_max, self.cutoff = int(chi_max), float(cutoff)
        self.dbeta = float(dbeta)
        self.dbeta_max = float(dbeta if dbeta_max is None else dbeta_max)
        self.growth = float(growth)
        self.trotter_order = int(trotter_order)
        self.warmup_steps = int(warmup_steps)
        self.warmup_dtau_max = float(warmup_dtau_max)
        self.one_site_after = one_site_after
        self._at_cap = 0
        self.verbose = verbose
        if method == "auto":
            method = "tebd" if (model.is_nearest_neighbour and not _is_su2_site(model.sites[0])) else "tdvp"
        self.method = method
        self._h_bonds = None
        self._hnorm = None

        self.psi = self.pm.infinite_temperature_state(sector)
        self.log_norm = 0.0
        self.beta = 0.0
        self.n_steps = 0
        self.warmed = False
        self.trunc_err = 0.0

    # ------------------------------------------------------------------
    @property
    def L(self) -> int:
        return self.pm.L

    @property
    def d(self) -> int:
        return self.pm.sites[0].phys.dim

    def state_dict(self) -> dict:
        return {"beta": self.beta, "log_norm": self.log_norm,
                "n_steps": self.n_steps, "warmed": self.warmed,
                "chi_max": self.chi_max, "cutoff": self.cutoff,
                "dbeta": self.dbeta, "dbeta_max": self.dbeta_max,
                "growth": self.growth, "method": self.method,
                "mode": self.mode, "trunc_err": self.trunc_err,
                "at_cap": self._at_cap, "L": self.L, "d": self.d}

    def load_state_dict(self, d: dict) -> "ThermalLadder":
        self.beta = float(d["beta"])
        self.log_norm = float(d["log_norm"])
        self.n_steps = int(d.get("n_steps", 0))
        self.warmed = bool(d.get("warmed", True))
        self.trunc_err = float(d.get("trunc_err", 0.0))
        self._at_cap = int(d.get("at_cap", 0))
        return self

    # ------------------------------------------------------------------
    def next_dbeta(self, beta_target: float) -> float:
        """Step size for the next step, clipped to land exactly on the target."""
        db = min(self.dbeta_max, self.dbeta * self.growth ** self.n_steps)
        return min(db, beta_target - self.beta)

    def energy(self) -> float:
        r""":math:`\langle H_P\rangle_T` on the current state."""
        return float(self.pm.H_P.expectation_value(self.psi).real)

    def logZ(self) -> float:
        return 2.0 * self.log_norm + self.L * np.log(self.d)

    def snapshot(self) -> ThermalState:
        """A :class:`ThermalState` for the current rung (state is *not* copied)."""
        return ThermalState(beta=self.beta, psi=self.psi, log_norm=self.log_norm,
                            L=self.L, d=self.d, energy=self.energy(),
                            chi=self.psi.max_chi, trunc_err=self.trunc_err)

    # ------------------------------------------------------------------
    def _bonds(self):
        if self._h_bonds is None:
            pterms = [(c, [(i, "P:" + op) for i, op in ops])
                      for c, ops in self.model.terms]
            self._h_bonds = bond_hamiltonians(self.pm.sites, pterms, self.L)
        return self._h_bonds

    def hamiltonian_norm_bound(self) -> float:
        r"""Triangle-inequality bound on :math:`\lVert H\rVert`.

        :math:`\sum_t |c_t| \prod_k \lVert O_k\rVert_2` -- loose (it ignores all
        cancellation between terms) but cheap, deterministic, and on the right
        side: it can only make the warm-up step smaller than necessary.  Used to
        keep the Taylor series of :math:`e^{-\delta\tau H}` inside its radius of
        usefulness on large clusters, where the naive step size does not.
        """
        if self._hnorm is None:
            total = 0.0
            for strength, ops in self.model.terms:
                p = abs(complex(strength))
                for j, name in ops:
                    p *= _op_norm(self.model.sites[j], name)
                total += p
            self._hnorm = float(total)
        return self._hnorm

    def _warmup(self) -> None:
        r"""Open the bond directions two-site TDVP cannot reach from a product state.

        Done *here* rather than inside :func:`tdvp_imaginary_time` because the
        ladder takes one step per call: that function splits a single
        ``tau``-long request between warm-up and sweeps, and with
        ``tau == dtau`` the split leaves nothing for the sweeps.  Taking the
        warm-up explicitly also means it happens once per chain instead of once
        per rung, which is what it is for.
        """
        if self.warmed:
            return
        self.warmed = True
        if self.method == "tebd" or self.warmup_steps <= 0:
            return
        # A fifth of the first dtau, capped absolutely and again by the norm of
        # H.  Both caps were put there by measurements, not by taste.
        #
        # *Absolute cap.*  On the 4x3 cylinder against ED, with the warm-up
        # pinned to dtau/5, going from dbeta = 0.02 to dbeta = 0.10 took the
        # error in <H>_T at beta = 0.5 from 2.1e-5 to 5.5e-4 -- a factor 26,
        # far more than the 3.4 a second-order step-size effect would give, and
        # exactly the 25 expected from the warm-up step alone growing
        # five-fold.  The warm-up is a *fixed number of steps*, so a smaller dw
        # costs nothing at all; it just advances less imaginary time.
        #
        # *Norm cap.*  The warm-up is an order-4 Taylor series, whose error per
        # step is (dw ||H||)^5 / 120.  ||H|| grows with the system: on the
        # 12x6 cylinder the bound below is about 170, so a step of 2e-3 already
        # gives dw||H|| = 0.34 and an error near 1e-4 -- the same order as the
        # thing it is supposed to be negligible against.  Holding dw||H|| below
        # 0.135 keeps that term under 1e-8 on any cluster size.
        dw = min((self.dbeta / 2.0) / 5.0, self.warmup_dtau_max,
                 0.135 / max(self.hamiltonian_norm_bound(), 1e-12))
        for _ in range(self.warmup_steps):
            self.psi = taylor_imaginary_step(self.psi, self.pm.H_P, dw, order=4,
                                             chi_max=self.chi_max, cutoff=self.cutoff)
            self.psi.canonical_form(chi_max=self.chi_max, cutoff=self.cutoff,
                                    normalize=False)
            self.psi.move_center_to(0, chi_max=self.chi_max, cutoff=self.cutoff)
            n = self.psi.get_T(0).norm()
            self.psi.set_T(0, self.psi.get_T(0) / n)
            self.log_norm += float(np.log(n))
            if self.psi.norm != 1.0:
                # taylor_imaginary_step goes through MPS.add, whose
                # canonical_form(normalize=True) parks a factor in the norm
                # attribute; fold it into log_norm so <psi|psi> == 1 exactly
                self.log_norm += float(np.log(self.psi.norm))
                self.psi.norm = 1.0
            self.beta += 2.0 * dw
        if self.verbose:
            print(f"[ladder] warm-up: {self.warmup_steps} Taylor steps of "
                  f"dtau={dw:.5g} -> beta={self.beta:.6g}, chi={self.psi.max_chi}",
                  flush=True)

    def _use_one_site(self) -> bool:
        r"""Whether the next step may use the cheap single-site integrator.

        Single-site TDVP cannot change the bond dimension, so it is wrong while
        the state is still growing into ``chi_max`` -- but once the state has
        been sitting at the cap for ``one_site_after`` consecutive steps, the
        two-site algorithm is spending a factor of :math:`d` per matvec, plus an
        SVD per bond, to re-discover a truncation it will make again anyway.

        That regime is exactly the low-temperature tail, which is the part of
        the ladder that costs and the part the campaign wants to extend.  Set
        ``one_site_after=None`` to stay two-site throughout.
        """
        if self.one_site_after is None or self.method == "tebd":
            return False
        return self._at_cap >= int(self.one_site_after)

    def _evolve(self, dtau_total: float) -> None:
        """Advance imaginary time by ``dtau_total`` (i.e. beta by 2*dtau_total)."""
        if self.method == "tebd":
            self.psi, info = tebd_imaginary_time(
                self.psi, self._bonds(), dtau_total, dtau=dtau_total,
                chi_max=self.chi_max, cutoff=self.cutoff, order=self.trotter_order)
        else:
            self.psi, info = tdvp_imaginary_time(
                self.psi, self.pm.H_P, dtau_total, dtau=dtau_total,
                chi_max=self.chi_max, cutoff=self.cutoff, warmup_steps=0,
                one_site=self._use_one_site())
        self.log_norm += info["log_norm"]
        self.trunc_err += float(info.get("trunc_err", 0.0))
        self._at_cap = (self._at_cap + 1) if self.psi.max_chi >= self.chi_max else 0

    def advance_to(self, beta_target: float, deadline: float = None,
                   on_step=None) -> bool:
        r"""Step until :math:`\beta` reaches ``beta_target``.

        ``deadline`` is an absolute ``time.time()`` value; the ladder stops
        cleanly *between* steps if the next step is not expected to finish
        before it, leaving a consistent state to checkpoint.  Returns ``True``
        if the target was reached.
        """
        beta_target = float(beta_target)
        last_step_time = 0.0
        if not self.warmed:
            self._warmup()
        while self.beta < beta_target - 1e-12:
            if deadline is not None and time.time() + 1.5 * last_step_time > deadline:
                if self.verbose:
                    print(f"[ladder] stopping at beta={self.beta:.6g}: "
                          f"{deadline - time.time():.0f}s left, last step took "
                          f"{last_step_time:.0f}s", flush=True)
                return False
            db = self.next_dbeta(beta_target)
            if db <= 1e-14:
                break
            t0 = time.time()
            self._evolve(db / 2.0)
            self.beta += db
            self.n_steps += 1
            last_step_time = time.time() - t0
            if self.verbose:
                print(f"[ladder] step {self.n_steps:4d}  beta={self.beta:9.5f}  "
                      f"dbeta={db:.5f}  chi={self.psi.max_chi:5d}  "
                      f"{last_step_time:7.2f}s", flush=True)
            if on_step is not None:
                on_step(self)
        return True

    # ------------------------------------------------------------------
    def save(self, path, extra: dict | None = None) -> str:
        """Write the checkpoint.  ``extra`` is merged into its metadata -- pass
        ``{'energy': ...}`` on a rung so that a later run can read it back
        without re-contracting."""
        from ..io import save_mps
        meta = self.state_dict()
        if extra:
            meta.update(extra)
        return save_mps(path, self.psi, meta)

    @classmethod
    def load(cls, path, model, **kw) -> "ThermalLadder":
        """Rebuild a ladder from a checkpoint written by :meth:`save`.

        Keyword arguments override the stored configuration -- which is the
        point of the schedule fields being on the object: a chain interrupted
        at :math:`\\beta = 4` can be continued at a larger ``chi_max`` or a
        different ``dbeta_max`` without starting over.  ``mode`` is taken from
        the checkpoint unless given, because it fixes the charge structure of
        the stored tensors.
        """
        import numpy as _np

        from ..io import load_mps
        with _np.load(str(path), allow_pickle=False) as z:
            import json as _json
            meta_peek = _json.loads(str(z["meta"]))
        kw.setdefault("mode", meta_peek.get("mode", "diff"))
        lad = cls(model, **kw)
        psi, meta = load_mps(path, lad.pm.sites)
        lad.psi = psi
        lad.load_state_dict(meta)
        return lad

    def __repr__(self):
        return (f"ThermalLadder(beta={self.beta:.6g}, chi={self.psi.max_chi}, "
                f"steps={self.n_steps}, method={self.method!r})")


def _op_norm(site, name: str) -> float:
    """Spectral norm of a site operator; SU(2) sites know theirs directly."""
    f = getattr(site, "op_norm", None)
    if f is not None:
        return float(f(name))
    return float(np.linalg.norm(site.get_dense(name), 2))


def _is_su2_site(site) -> bool:
    from ..mps.su2_site import is_su2_site
    return is_su2_site(site)
