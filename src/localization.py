"""
Where the damage goes: the localization experiment.

The published figure contrasts four microstructures -- square lattice,
hexagonal lattice, a Voronoi network and the scale-rich network -- and shows
that damage in the periodic lattices collapses into a single band while the
scale-rich network keeps it spread out.  Four things differ at once between
those specimens (order, disorder, the scale distribution and the connectivity),
so the figure cannot say which of them does the work.

Here the same measurement is made on a pair that differs in exactly one
respect.  `ordered` and `nullB` carry an identical multiset of ligament
thicknesses on a matched-density network of matched connectivity; the only
difference is WHICH ligament is thick.  Any gap between them is attributable
to the scale ordering alone.  The two periodic lattices are kept as the
reference points at the localized end.

Localization index
------------------
Split the specimen into M strips normal to the load.  Let p_i be the fraction
of the broken ligament mass that sits in strip i.  The participation number
P = 1 / sum_i p_i^2 is the effective number of strips carrying damage, so

    L = (M - P) / (M - 1)

is 0 when damage is spread evenly over every strip and 1 when all of it is in
one strip.  It needs no fitting and no threshold.

L on its own is biased by how many ligaments break: with a single break it is
1 whatever the microstructure, and specimens that break 70 ligaments will
always look less localized than specimens that break 15.  Since the whole
point of the comparison is that the ordered network breaks more ligaments,
the raw index would confound the two effects.  So the reported quantity is
the EXCESS over a random crack of the same size,

    L* = (L - L_rand) / (1 - L_rand),

where L_rand is the expected index when the same broken masses are scattered
at random over the strips in proportion to how many ligaments each strip
holds.  L* = 0 means the damage is no more concentrated than chance, L* = 1
means it is all in one strip.  The bias from the break count cancels.

Non-dimensionalisation
----------------------
The base material is linear to a failure stress sigma_f, so the only strain
scale in the problem is eps_s = sigma_f / E_s.  Strains are reported in units
of eps_s and stresses in units of sigma_f, which makes every curve here
independent of the absolute material properties.
"""

from __future__ import annotations

import numpy as np

import campaign as cp
import damage as dm
import framesolver as fs
import network_to_frame as n2f

# Six strips.  With 13 to 75 broken ligaments a finer partition has too few
# breaks per strip to say anything, and the index collapses towards its random
# baseline; the ranking is unchanged at M = 4 and M = 8, which the campaign
# records alongside.
M_STRIPS = 6


# --------------------------------------------------------------------------
# the measure
# --------------------------------------------------------------------------

def strip_localization(xy: np.ndarray, w: np.ndarray, box: float = 1.0,
                       M: int = M_STRIPS, axis: int = 1) -> np.ndarray:
    """Cumulative localization index after each successive break."""
    if len(xy) == 0:
        return np.zeros(0)
    idx = np.clip((np.asarray(xy)[:, axis] / box * M).astype(int), 0, M - 1)
    acc = np.zeros(M)
    out = np.empty(len(idx))
    for k in range(len(idx)):
        acc[idx[k]] += max(float(w[k]), 0.0)
        s = acc.sum()
        if s <= 0:
            out[k] = 0.0
            continue
        p = acc / s
        P = 1.0 / float(np.sum(p * p))
        out[k] = (M - P) / (M - 1.0)
    return out


def random_baseline(strip_count: np.ndarray, masses: np.ndarray,
                    M: int = M_STRIPS, trials: int = 240,
                    seed: int = 12345) -> np.ndarray:
    """
    Expected cumulative localization for a crack of the same size scattered
    at random.  Strips are drawn in proportion to how many ligaments they
    hold, so a network whose ligaments are not evenly distributed in y is not
    charged for that.
    """
    masses = np.asarray(masses, float)
    n = len(masses)
    if n == 0:
        return np.zeros(0)
    p0 = np.asarray(strip_count, float)
    p0 = p0 / p0.sum() if p0.sum() > 0 else np.full(M, 1.0 / M)
    rng = np.random.default_rng(seed)
    tot = np.zeros(n)
    for _ in range(trials):
        idx = rng.choice(M, size=n, p=p0)
        acc = np.zeros(M)
        for k in range(n):
            acc[idx[k]] += masses[k]
            q = acc / acc.sum()
            tot[k] += (M - 1.0 / float(np.sum(q * q))) / (M - 1.0)
    return tot / trials


def excess(L: np.ndarray, L_rand: np.ndarray) -> np.ndarray:
    """Localization above chance, on a scale where 1 is a single strip."""
    L = np.asarray(L, float)
    Lr = np.asarray(L_rand, float)
    n = min(len(L), len(Lr))
    return np.clip((L[:n] - Lr[:n]) / np.maximum(1.0 - Lr[:n], 1e-9), -1.0, 1.0)


# --------------------------------------------------------------------------
# specimens, all matched to the same relative density
# --------------------------------------------------------------------------

def _match_lattice(builder, rho_target, box=1.0, lo=1e-4, hi=0.45, it=40):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        f = builder(mid)
        r = f.solid_area() / box ** 2
        if abs(r - rho_target) < 1e-4:
            break
        lo, hi = (mid, hi) if r < rho_target else (lo, mid)
    return builder(0.5 * (lo + hi))


def specimen(kind: str, rho_target: float, seed: int = 0, alpha: float = 0.5,
             T: int = 400, box: float = 1.0):
    """Return (frame, info).  All four kinds are matched on relative density."""
    if kind == "square":
        f = _match_lattice(
            lambda t: fs.clip_frame(fs.square_lattice(14, t, box), box),
            rho_target, box)
        info = {"n_elements": len(f.elements)}
    elif kind == "hex":
        f = _match_lattice(
            lambda t: fs.clip_frame(fs.hex_honeycomb(8, 8, t, box), box),
            rho_target, box)
        info = {"n_elements": len(f.elements)}
    else:
        # Match the density of THIS specimen, not of the family on average.
        # The whole comparison rests on the two networks carrying the same
        # amount of material, so a per-family calibration is not good enough.
        # rho is very nearly a power law in tau0, so two probes fix the
        # exponent and a couple of secant steps in log space finish the job.
        def probe(t0):
            net = cp.build(kind, alpha, t0, seed)
            f, diag = n2f.build_frame(net)
            return f.solid_area() / box ** 2, (t0, f, diag, net)

        t_a = cp.calibrate(kind, alpha)(rho_target)
        r_a, st_a = probe(t_a)
        t_b = t_a * (1.25 if r_a < rho_target else 0.8)
        r_b, st_b = probe(t_b)
        best = (abs(r_a - rho_target), st_a)
        if abs(r_b - rho_target) < best[0]:
            best = (abs(r_b - rho_target), st_b)
        for _ in range(4):
            if best[0] < 2e-4 or abs(np.log(max(r_b, 1e-12) / max(r_a, 1e-12))) < 1e-9:
                break
            bexp = np.log(r_b / r_a) / np.log(t_b / t_a)
            t_c = float(np.clip(t_b * (rho_target / r_b) ** (1.0 / bexp),
                                0.2 * t_a, 5.0 * t_a))
            r_c, st_c = probe(t_c)
            if abs(r_c - rho_target) < best[0]:
                best = (abs(r_c - rho_target), st_c)
            t_a, r_a, t_b, r_b = t_b, r_b, t_c, r_c
        tau0, f, diag, net = best[1]
        info = {"n_elements": diag["n_elements"], "tau0": tau0, "rho_net": net.rho}
    info["rho"] = f.solid_area() / box ** 2
    return f, info


def run_one(kind, rho_target, seed=0, alpha=0.5, box=1.0,
            max_breaks=320, stop_ratio=0.03, record=False):
    frame, info = specimen(kind, rho_target, seed=seed, alpha=alpha, box=box)
    r = dm.run(frame, box=box, max_breaks=max_breaks, stop_ratio=stop_ratio,
               record=record)
    mass = frame.lengths() * frame.thickness
    w = mass[r.broken] if len(r.broken) else np.zeros(0)
    L = strip_localization(r.broken_xy, w, box=box)
    mid = np.array([0.5 * (frame.nodes[a] + frame.nodes[b])
                    for a, b in frame.elements])
    strip_count = np.bincount(
        np.clip((mid[:, 1] / box * M_STRIPS).astype(int), 0, M_STRIPS - 1),
        minlength=M_STRIPS)
    d, f = r.envelope()
    # A frame that has lost its last load path produces an enormous applied
    # displacement at vanishing force.  Cut the record at the first point past
    # peak where the force has fallen below 5% of peak, which is where the
    # specimen is broken in any useful sense.
    ip = int(np.argmax(f)) if len(f) else 0
    tail = np.flatnonzero(f[ip:] < 0.05 * f[ip]) if len(f) else np.zeros(0, int)
    end = ip + (int(tail[0]) if tail.size else len(f) - ip - 1)
    # A frame that has become a mechanism takes an unbounded displacement at
    # finite force; cut there too, whichever comes first.
    if len(d) > ip + 1:
        runaway = np.flatnonzero(d[ip + 1:] > 20.0 * max(d[ip], 1e-30))
        if runaway.size:
            end = min(end, ip + int(runaway[0]))
    d, f = d[:end + 1], f[:end + 1]
    L = L[:max(end, 1)]
    out = {
        "kind": kind, "seed": seed, "alpha": alpha, "rho_target": rho_target,
        "rho": info["rho"], "n_elements": info["n_elements"],
        "eps": d / box, "sig": f / box,          # depth = 1
        "L": L, "stopped": r.stopped,
        "strip_count": strip_count,
        "broken_xy": r.broken_xy,
        "mid_y": mid[:, 1],
        "broken_mass": w[:len(L)],
    }
    out["L_rand"] = random_baseline(strip_count, out["broken_mass"])
    out["Lx"] = excess(L, out["L_rand"])
    for MM in (4, 8):
        sc = np.bincount(np.clip((mid[:, 1] / box * MM).astype(int), 0, MM - 1),
                         minlength=MM)
        LM = strip_localization(r.broken_xy, w, box=box, M=MM)[:len(L)]
        out["Lx_M%d" % MM] = excess(
            LM, random_baseline(sc, out["broken_mass"], M=MM))
    out.update({("sum_" + k): v for k, v in r.summary().items()})
    if record:
        out["_frame"] = frame
        out["_run"] = r
    return out


def toughness_at(eps, sig, eps_star):
    """Area under the stress-strain envelope up to a fixed strain."""
    trapz = getattr(np, "trapezoid", None) or np.trapz
    if len(eps) < 2:
        return 0.0
    m = eps <= eps_star
    if m.sum() == 0:
        return 0.0
    if m.sum() == 1:
        # a periodic lattice holds its first break until well past eps_star,
        # so the only recorded points are the origin and a much later one;
        # interpolate along the elastic branch rather than returning zero
        if len(eps) < 2:
            return 0.0
        t = (eps_star - eps[0]) / max(eps[1] - eps[0], 1e-30)
        return float(0.5 * (sig[0] + sig[0] + t * (sig[1] - sig[0]))
                     * (eps_star - eps[0]))
    e, s = eps[m], sig[m]
    if e[-1] < eps_star and len(eps) > m.sum():
        j = int(m.sum())
        t = (eps_star - e[-1]) / max(eps[j] - e[-1], 1e-30)
        e = np.append(e, eps_star)
        s = np.append(s, s[-1] + t * (sig[j] - s[-1]))
    return float(trapz(s, e))
