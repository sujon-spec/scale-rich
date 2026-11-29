"""
Null models for scale-rich (SR) network metamaterials.

Context
-------
Both et al., "Scale-rich network-based metamaterials", Nature 659, 345 (2026).
In their generator every ligament introduced at step t gets thickness
tau_t = tau0 * t**(-alpha).  Thickness, length and degree are therefore all
slaved to one clock, so "breadth of scales" and "arrangement of scales" are
confounded.  This module builds the controls that separate them.

Families
--------
ordered   the paper's own model: thickness decreasing with arrival time.
nullA     permuted thickness schedule, nucleation sites re-drawn.
          Preserves the thickness multiset exactly; everything else is free.
nullB     permuted thickness schedule replayed on the *same* nucleation
          configuration (x, y, theta) as a reference ordered run.
          Preserves the thickness multiset exactly AND the set of nucleation
          sites and their angles.  This is the strict control.

What nullB cannot do
--------------------
The SR generator is a recursive cell-division scheme: a ligament is a ribbon
that splits one cell into (cell | ribbon | cell).  Ligament length and degree
are *emergent* from that division, not assigned, and the division depends on
the thicknesses.  So no permutation can hold P(length) and P(degree) exactly
fixed.  nullB holds the nucleation geometry fixed and we *measure* how far
P(length) and P(degree) drift.  Report that drift; do not claim it is zero.

Reference: Vazquez, arXiv:2611.16513, identifies the same degeneracy
analytically ("the per-ligament energy law cannot distinguish degree from
length or age").
"""

from __future__ import annotations

import contextlib
import io
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The published generator is a separate MIT-licensed package and is not
# redistributed here.  Put it at <repo>/upstream/Scale-Rich_system, or point
# SR_UPSTREAM at wherever you unpacked it.
import os as _os  # noqa: E402

UPSTREAM = _os.environ.get(
    "SR_UPSTREAM",
    _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                  "upstream", "Scale-Rich_system"))
if not _os.path.isdir(UPSTREAM):
    raise ImportError(
        "the upstream scale-rich generator was not found at %r.\n"
        "Fetch it (see README.md) and either place it there or set "
        "SR_UPSTREAM to its path." % UPSTREAM)
if UPSTREAM not in sys.path:
    sys.path.insert(0, UPSTREAM)

from SR_code import generate_line_segments_dynamic_thickness as _G  # noqa: E402

_GENERATE = _G.generate_line_segments_dynamic_thickness


# --------------------------------------------------------------------------
# thickness schedules
# --------------------------------------------------------------------------

def schedule(T: int, alpha: float, tau0: float) -> np.ndarray:
    """The paper's thickness schedule, tau_t = tau0 * t**(-alpha), t = 1..T."""
    return tau0 * np.arange(1, T + 1, dtype=float) ** (-alpha)


def permutation_with_correlation(
    T: int,
    c: float,
    rng: np.random.Generator,
    band: Optional[int] = None,
) -> np.ndarray:
    """
    A permutation of 0..T-1 whose rank correlation with the identity is ~c.

    c = 1   identity (the paper's ordering)
    c = 0   free permutation (full decorrelation)
    c = -1  reversal (thin ligaments first)

    Built by a Gaussian copula on the ranks: sort by c*z + sqrt(1-c^2)*noise.
    The achieved Spearman correlation is always measured afterwards and
    reported; never quote the nominal c.

    band : if given, only permute within contiguous blocks of this many ranks.
           Use it when a free permutation puts a thick ligament on a site too
           small to hold it and the generator starts dropping ligaments.
    """
    c = float(np.clip(c, -1.0, 1.0))
    idx = np.arange(T)

    def _draw(sub: np.ndarray) -> np.ndarray:
        n = len(sub)
        if n < 2:
            return sub
        z = (np.arange(n) - (n - 1) / 2.0) / max((n - 1) / 2.0, 1e-12)
        key = c * z + np.sqrt(max(1.0 - c * c, 0.0)) * rng.standard_normal(n)
        return sub[np.argsort(key)]

    if band is None or band >= T:
        return _draw(idx)

    out = np.empty(T, dtype=int)
    for s in range(0, T, band):
        e = min(s + band, T)
        out[s:e] = _draw(idx[s:e])
    return out


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------

@dataclass
class Network:
    """One realised SR network and everything measured from it."""
    family: str
    T_requested: int
    alpha: float
    tau0: float
    gen_seed: int
    thickness: np.ndarray            # as realised, one entry per surviving ligament
    length: np.ndarray
    degree: np.ndarray
    rho: float
    config: List[List[float]]
    perm: Optional[np.ndarray] = None
    achieved_spearman: Optional[float] = None
    _polys: dict = field(default=None, repr=False)
    _segs: dict = field(default=None, repr=False)

    @property
    def n_ligaments(self) -> int:
        return len(self.thickness)

    @property
    def yield_fraction(self) -> float:
        return self.n_ligaments / self.T_requested


def _quiet_generate(T, thick, angles, config, seed):
    """Call the upstream generator with its progress printing suppressed."""
    random.seed(seed)
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return _GENERATE(
            size=T,
            thickness_arr=list(thick),
            angles=list(angles),
            config=config,
            epsilon=0,
            box_size=1,
        )


def _dual_graph_degrees(segments_dict: Dict[str, object], n_lig: int) -> np.ndarray:
    """
    Degree of every ligament in the dual graph where a ligament is a node and
    a contact between two ligaments is an edge (the representation the paper
    borrows from transportation networks).

    Each ligament n owns two side segments, '<n>_1' and '<n>_2'; their
    neighbour lists name the segments they touch.  Border faces b1..b4 are
    not ligaments and are excluded.
    """
    adjacency: Dict[int, set] = {}
    for seg_id, seg in segments_dict.items():
        if "_" not in str(seg_id):
            continue  # b1..b4
        owner = int(str(seg_id).split("_")[0])
        bucket = adjacency.setdefault(owner, set())
        for nb in getattr(seg, "neighbors", {}) or {}:
            nb = str(nb)
            if "_" not in nb:
                continue
            other = int(nb.split("_")[0])
            if other != owner:
                bucket.add(other)

    return np.array(
        [len(adjacency.get(i, ())) for i in sorted(adjacency)], dtype=float
    )


def build(
    family: str,
    T: int = 500,
    alpha: float = 0.5,
    tau0: float = 0.03,
    gen_seed: int = 0,
    angle_seed: int = 0,
    c: float = 0.0,
    band: Optional[int] = None,
    reference: Optional[Network] = None,
) -> Network:
    """
    Generate one network.

    family : 'ordered' | 'nullA' | 'nullB'
    c      : target rank correlation between thickness order and arrival order
             (nullA and nullB only).  c = 0 is full decorrelation.
    band   : restrict permutation to blocks of this many ranks, to keep the
             thick ligaments near their original slots when a free permutation
             makes the generator drop too many of them.
    reference : for 'nullB', the ordered Network whose nucleation
             configuration is replayed.  Built automatically if omitted.
    """
    thick = schedule(T, alpha, tau0)
    rng = np.random.default_rng(angle_seed * 100003 + gen_seed)
    angles = rng.uniform(-np.pi, np.pi, T)

    perm = None
    spearman = None
    config = None

    if family == "ordered":
        order = np.arange(T)
        spearman = 1.0

    elif family in ("nullA", "nullB"):
        perm_rng = np.random.default_rng(angle_seed * 7919 + gen_seed + 1)
        order = permutation_with_correlation(T, c, perm_rng, band=band)
        perm = order
        spearman = _spearman(np.arange(T), order)
        if family == "nullB":
            if reference is None:
                reference = build(
                    "ordered", T=T, alpha=alpha, tau0=tau0,
                    gen_seed=gen_seed, angle_seed=angle_seed,
                )
            config = reference.config
    else:
        raise ValueError(f"unknown family {family!r}")

    out = _quiet_generate(T, thick[order], angles, config, gen_seed)
    segments_dict, _polygon_arr, seg_thick, generated_config = out

    keys = sorted(seg_thick)
    polys = [seg_thick[k] for k in keys]
    areas = np.array([p.area() for p in polys])
    lengths = np.array([
        p.middle_segment.length() if p.middle_segment is not None else np.nan
        for p in polys
    ])
    # realised thickness: ribbon area / centre-line length
    with np.errstate(divide="ignore", invalid="ignore"):
        tau_real = areas / lengths

    return Network(
        family=family,
        T_requested=T,
        alpha=alpha,
        tau0=tau0,
        gen_seed=gen_seed,
        thickness=tau_real,
        length=lengths,
        degree=_dual_graph_degrees(segments_dict, len(keys)),
        rho=float(areas.sum()),
        config=generated_config,
        perm=perm,
        achieved_spearman=spearman,
        _polys=seg_thick,
        _segs=segments_dict,
    )


# --------------------------------------------------------------------------
# order parameters
# --------------------------------------------------------------------------

def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def scale_assortativity(net: Network) -> float:
    """
    Correlation between a ligament's log-thickness and the mean log-thickness
    of its neighbours in the dual graph.  This is the order parameter for
    'arrangement of scales': positive means thick ligaments sit beside thick
    ligaments (a connected coarse backbone), zero means scales are mixed.

    Computed by re-walking the adjacency so it stays consistent with the
    degree calculation.
    """
    segs = net._segs
    adjacency: Dict[int, set] = {}
    for seg_id, seg in segs.items():
        if "_" not in str(seg_id):
            continue
        owner = int(str(seg_id).split("_")[0])
        bucket = adjacency.setdefault(owner, set())
        for nb in getattr(seg, "neighbors", {}) or {}:
            nb = str(nb)
            if "_" in nb:
                other = int(nb.split("_")[0])
                if other != owner:
                    bucket.add(other)

    keys = sorted(net._polys)
    pos = {k: i for i, k in enumerate(keys)}
    lt = np.log(np.maximum(net.thickness, 1e-18))

    mine, theirs = [], []
    for lig, nbrs in adjacency.items():
        if lig not in pos:
            continue
        vals = [lt[pos[n]] for n in nbrs if n in pos]
        if not vals:
            continue
        mine.append(lt[pos[lig]])
        theirs.append(float(np.mean(vals)))

    if len(mine) < 3:
        return np.nan
    return float(np.corrcoef(mine, theirs)[0, 1])


def confound_correlations(net: Network) -> Dict[str, float]:
    """The confound itself, measured: how tied are tau, length and degree?"""
    ok = np.isfinite(net.thickness) & np.isfinite(net.length) & np.isfinite(net.degree)
    t, l, k = net.thickness[ok], net.length[ok], net.degree[ok]
    return {
        "tau_vs_length": _spearman(t, l),
        "tau_vs_degree": _spearman(t, k),
        "length_vs_degree": _spearman(l, k),
    }


def summarise(net: Network) -> Dict[str, float]:
    c = confound_correlations(net)
    return {
        "family": net.family,
        "n": net.n_ligaments,
        "yield": net.yield_fraction,
        "rho": net.rho,
        "spearman_tau_age": net.achieved_spearman,
        "assortativity": scale_assortativity(net),
        "mean_degree": float(np.nanmean(net.degree)) if len(net.degree) else np.nan,
        "mean_length": float(np.nanmean(net.length)),
        **c,
    }


# --------------------------------------------------------------------------
# density matching
# --------------------------------------------------------------------------

def match_density(
    family: str,
    target_rho: float,
    T: int = 500,
    alpha: float = 0.5,
    gen_seed: int = 0,
    angle_seed: int = 0,
    c: float = 0.0,
    band: Optional[int] = None,
    lo: float = 0.002,
    hi: float = 0.30,
    tol: float = 0.005,
    max_iter: int = 24,
) -> Tuple[float, Network]:
    """
    Bisect on tau0 so this family lands on target_rho.  Every cross-family
    comparison must be made at matched density -- a shuffled family at the
    same tau0 is a different material, not a control.
    """
    best = None
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        net = build(family, T=T, alpha=alpha, tau0=mid, gen_seed=gen_seed,
                    angle_seed=angle_seed, c=c, band=band)
        best = (mid, net)
        if abs(net.rho - target_rho) < tol:
            break
        if net.rho < target_rho:
            lo = mid
        else:
            hi = mid
    return best
