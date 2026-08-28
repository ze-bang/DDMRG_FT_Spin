r"""Persistence: write an MPS (or a whole thermal ladder) to disk and pick it up again.

A finite-temperature sweep is a *ladder*: :math:`|\Psi_{\beta}\rangle` is
produced by evolving :math:`|\Psi_{\beta'}\rangle` for the remaining
imaginary time, so the expensive object at every rung is worth keeping.  Being
able to resume matters twice over on a batch system -- once because a wall
clock runs out mid-run, and once because "how low in temperature do we need to
go" is only answerable after looking at the data.

Everything is stored as plain arrays in a ``.npz`` (no pickle), so a file
written by one version stays readable.  The *sites* are not stored: they come
from the model, and a state is only ever loaded back into the model it was
computed for.  ``load_mps`` checks the leg charges against the sites it is
given and refuses a mismatch rather than producing silent nonsense.

Writes go through a temporary file plus ``os.replace``, so a job killed
mid-write leaves the previous checkpoint intact instead of a truncated one.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from .linalg.charges import QTYPE, ChargeInfo, LegCharge
from .linalg.symtensor import SymTensor, is_su2
from .linalg import su2 as _su2
from .mps.mps import MPS

__all__ = ["save_mps", "load_mps", "save_thermal_state", "load_thermal_state",
           "atomic_savez", "atomic_write_json", "read_json"]

FORMAT_VERSION = 1


# ----------------------------------------------------------------------
# atomic primitives
# ----------------------------------------------------------------------
def _atomic(path, write):
    path = str(path)
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=os.path.basename(path))
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def atomic_savez(path, **arrays):
    """``np.savez`` that either leaves the old file or writes a complete new one."""
    return _atomic(path, lambda tmp: np.savez(tmp, **arrays))


def atomic_write_json(path, obj):
    def w(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=True, default=_json_default)
    return _atomic(path, w)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ----------------------------------------------------------------------
# SymTensor <-> flat arrays
# ----------------------------------------------------------------------
def _tensor_to_arrays(t: SymTensor, prefix: str, out: dict) -> None:
    if is_su2(t):
        return _su2_tensor_to_arrays(t, prefix, out)
    nb = len(t._blocks)
    rank = t.rank
    shapes = np.array([b.shape for b in t._blocks], dtype=np.int64).reshape(nb, rank)
    flat = (np.concatenate([np.ascontiguousarray(b).reshape(-1) for b in t._blocks])
            if nb else np.zeros(0, dtype=t.dtype))
    out[f"{prefix}/flat"] = flat.astype(t.dtype, copy=False)
    out[f"{prefix}/shapes"] = shapes
    out[f"{prefix}/qdata"] = np.asarray(t._qdata, dtype=np.int64).reshape(nb, rank)
    out[f"{prefix}/qtotal"] = np.asarray(t.qtotal, dtype=QTYPE)
    for k, leg in enumerate(t.legs):
        out[f"{prefix}/leg{k}/slices"] = np.asarray(leg.slices, dtype=np.int64)
        out[f"{prefix}/leg{k}/charges"] = np.asarray(leg.charges, dtype=QTYPE)
        out[f"{prefix}/leg{k}/qconj"] = np.array(leg.qconj, dtype=np.int64)


def _tensor_from_arrays(z, prefix: str, chinfo: ChargeInfo, rank: int,
                        labels) -> SymTensor:
    if f"{prefix}/su2" in z:
        return _su2_tensor_from_arrays(z, prefix, labels)
    flat = z[f"{prefix}/flat"]
    shapes = z[f"{prefix}/shapes"]
    qdata = z[f"{prefix}/qdata"]
    qtotal = z[f"{prefix}/qtotal"]
    legs = [LegCharge(chinfo, z[f"{prefix}/leg{k}/slices"],
                      z[f"{prefix}/leg{k}/charges"],
                      int(z[f"{prefix}/leg{k}/qconj"])) for k in range(rank)]
    t = SymTensor(legs, flat.dtype, qtotal, labels)
    blocks, off = [], 0
    for sh in shapes:
        n = int(np.prod(sh)) if len(sh) else 1
        blocks.append(flat[off:off + n].reshape(tuple(int(s) for s in sh)))
        off += n
    return t._set_blocks(blocks, [tuple(int(x) for x in q) for q in qdata])


# ----------------------------------------------------------------------
# MPS
# ----------------------------------------------------------------------
def save_mps(path, psi: MPS, meta: dict | None = None):
    """Write ``psi`` to ``path`` (``.npz``), atomically."""
    arrays = {"format": np.array(FORMAT_VERSION),
              "L": np.array(psi.L),
              "norm": np.array(float(psi.norm)),
              "center": np.array(-1 if psi.center is None else int(psi.center)),
              "chinfo_mod": _chinfo_mod(psi.sites[0])}
    for i, t in enumerate(psi._T):
        _tensor_to_arrays(t, f"T{i}", arrays)
    have_S = [i for i, s in enumerate(psi._S) if s is not None]
    arrays["S_index"] = np.array(have_S, dtype=np.int64)
    for i in have_S:
        arrays[f"S{i}"] = np.asarray(psi._S[i], dtype=float)
    arrays["meta"] = np.array(json.dumps(meta or {}, default=_json_default))
    return atomic_savez(path, **arrays)


def load_mps(path, sites, check: bool = True) -> tuple[MPS, dict]:
    """Read an MPS back and re-attach ``sites``.  Returns ``(psi, meta)``."""
    with np.load(str(path), allow_pickle=False) as z:
        L = int(z["L"])
        if L != len(sites):
            raise ValueError(f"{path}: stored L={L} but {len(sites)} sites given")
        chinfo = None if _is_su2_site(sites[0]) else sites[0].leg.chinfo
        if not np.array_equal(np.asarray(z["chinfo_mod"]), _chinfo_mod(sites[0])):
            raise ValueError(f"{path}: charge structure does not match the sites")
        tensors = [_tensor_from_arrays(z, f"T{i}", chinfo, 3, ["vL", "p", "vR"])
                   for i in range(L)]
        S = [None] * (L + 1)
        for i in np.asarray(z["S_index"], dtype=int):
            S[int(i)] = np.array(z[f"S{i}"])
        center = int(z["center"])
        norm = float(z["norm"])
        meta = json.loads(str(z["meta"]))
    psi = MPS(sites, tensors, S=S, center=None if center < 0 else center, norm=norm)
    if check:
        for i, s in enumerate(sites):
            psi._T[i].get_leg("p").test_equal(s.leg)
    return psi, meta


# ----------------------------------------------------------------------
# ThermalState
# ----------------------------------------------------------------------
def save_thermal_state(path, st, extra: dict | None = None):
    """Write a :class:`~ddmrg_ft.algorithms.spectral.ThermalState`."""
    meta = {"beta": float(st.beta), "log_norm": float(st.log_norm), "L": int(st.L),
            "d": int(st.d), "energy": float(st.energy), "chi": int(st.chi),
            "trunc_err": float(st.trunc_err)}
    if extra:
        meta.update(extra)
    return save_mps(path, st.psi, meta)


def load_thermal_state(path, sites):
    """Read a thermal state back.  Returns ``(ThermalState, meta)``."""
    from .algorithms.spectral import ThermalState
    psi, meta = load_mps(path, sites)
    st = ThermalState(beta=meta["beta"], psi=psi, log_norm=meta["log_norm"],
                      L=meta["L"], d=meta["d"], energy=meta.get("energy", np.nan),
                      chi=meta.get("chi", psi.max_chi),
                      trunc_err=meta.get("trunc_err", 0.0))
    return st, meta


# ----------------------------------------------------------------------
# SU(2) tensors: reduced blocks keyed by irrep labels, plus the form
# ----------------------------------------------------------------------
def _is_su2_site(site) -> bool:
    from .mps.su2_site import is_su2_site
    return is_su2_site(site)


def _chinfo_mod(site) -> np.ndarray:
    """Charge fingerprint: the abelian ``mod`` vector, or ``[-1]`` for SU(2)."""
    if _is_su2_site(site):
        return np.array([-1], dtype=QTYPE)
    return np.asarray(site.leg.chinfo.mod, dtype=QTYPE)


def _su2_tensor_to_arrays(t, prefix: str, out: dict) -> None:
    keys = list(t.blocks)
    nb, rank = len(keys), t.rank
    klen = len(keys[0]) if keys else rank
    out[f"{prefix}/su2"] = np.array(1)
    out[f"{prefix}/flat"] = (np.concatenate([np.ascontiguousarray(t.blocks[k]).reshape(-1)
                                             for k in keys]) if nb else np.zeros(0, dtype=t.dtype)
                             ).astype(t.dtype, copy=False)
    out[f"{prefix}/shapes"] = np.array([t.blocks[k].shape for k in keys],
                                       dtype=np.int64).reshape(nb, rank)
    out[f"{prefix}/keys"] = np.array(keys, dtype=np.int64).reshape(nb, klen)
    f = t.form
    out[f"{prefix}/form"] = np.array([len(f.ins), len(f.outs)], dtype=np.int64)
    out[f"{prefix}/form_ins"] = np.array(f.ins, dtype=np.int64)
    out[f"{prefix}/form_din"] = np.array(f.din, dtype=np.int64)
    out[f"{prefix}/form_outs"] = np.array(f.outs, dtype=np.int64)
    out[f"{prefix}/form_dout"] = np.array(f.dout, dtype=np.int64)
    for k, leg in enumerate(t.legs):
        out[f"{prefix}/leg{k}/jj"] = np.asarray(leg.jj, dtype=np.int64)
        out[f"{prefix}/leg{k}/degs"] = np.asarray(leg.degs, dtype=np.int64)
        out[f"{prefix}/leg{k}/qconj"] = np.array(leg.qconj, dtype=np.int64)


def _su2_tensor_from_arrays(z, prefix: str, labels):
    rank = int(z[f"{prefix}/shapes"].shape[1]) if z[f"{prefix}/shapes"].size else len(labels)
    legs = [_su2.SU2Leg(z[f"{prefix}/leg{k}/jj"], z[f"{prefix}/leg{k}/degs"],
                        int(z[f"{prefix}/leg{k}/qconj"])) for k in range(rank)]
    form = _su2.Form(z[f"{prefix}/form_ins"], z[f"{prefix}/form_din"].astype(bool),
                     z[f"{prefix}/form_outs"], z[f"{prefix}/form_dout"].astype(bool))
    flat = z[f"{prefix}/flat"]
    t = _su2.SU2Tensor(legs, flat.dtype, labels, form)
    off = 0
    for key, sh in zip(z[f"{prefix}/keys"], z[f"{prefix}/shapes"]):
        n = int(np.prod(sh))
        t.blocks[tuple(int(x) for x in key)] = flat[off:off + n].reshape(tuple(int(s) for s in sh))
        off += n
    return t
