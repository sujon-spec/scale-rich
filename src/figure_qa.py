#!/usr/bin/env python3
"""
Automated figure QA.

Eyeballing a figure catches a collision once; this catches it every time the
figure is regenerated. Each figure script is executed with Figure.savefig
intercepted, and the figure is audited at the moment it would be written:

  OVERLAP   two text artists whose drawn boxes intersect
  OUTSIDE   a text artist that falls off the canvas, i.e. a clipped label
  TINY      a label whose size on the printed page falls below the floor
  COLOUR    a colour in the orange band, which this project does not use

The print-size test is the one that is easy to get wrong by hand. What
matters is not the font size in the script but the size on the page, which
is the font size times the ratio of the journal's text width to the canvas
width. PRINT_WIDTH_IN below is measured from the class, not guessed:
cas-sc gives \\textwidth = 468.33 pt = 6.50 in.

    python figure_qa.py            audit every figure
    python figure_qa.py main beam  audit only those
"""
import math
import os
import runpy
import sys

import matplotlib
matplotlib.use("Agg")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import matplotlib.colors as mcolors
from matplotlib.figure import Figure

HERE = os.path.dirname(os.path.abspath(__file__))

PRINT_WIDTH_IN = 6.50      # cas-sc \textwidth, measured
MIN_PRINT_PT = 6.0         # below this a label is not reliably legible
OVERLAP_TOL_PT = 0.6       # ignore boxes that merely touch
MIN_OVERLAP_FRAC = 0.06    # ignore slivers

FIGURES = ["figure_main", "figure_theory", "figure_crosscheck", "figure_3d",
           "figure_beam", "figure_design", "figure_localization"]

findings = []


def _orange(rgb):
    """Hue in the orange band with enough saturation to read as orange."""
    try:
        r, g, b = mcolors.to_rgb(rgb)
    except Exception:
        return False
    h, s, v = mcolors.rgb_to_hsv((r, g, b))
    return 0.04 < h < 0.13 and s > 0.35 and v > 0.3


def _obb(t, bb, renderer):
    """The text's true oriented rectangle, shrunk by the touching tolerance.

    get_window_extent gives the axis-aligned bounds of a rotated label. The
    unrotated size is recovered by measuring with the rotation removed; the
    rotated rectangle shares its centre with the axis-aligned box.
    """
    original = t.get_rotation()
    rot = float(original) % 180.0
    cx, cy = bb.x0 + bb.width / 2.0, bb.y0 + bb.height / 2.0
    if abs(rot) < 1e-6 or abs(rot - 180.0) < 1e-6:
        w, h = bb.width, bb.height
        ang = 0.0
    else:
        try:
            t.set_rotation(0)
            flat = t.get_window_extent(renderer=renderer)
            w, h = flat.width, flat.height
        finally:
            # restore exactly what was there: the audit runs before the
            # figure is written, so a wrong restore would corrupt the output
            t.set_rotation(original)
        ang = math.radians(rot)
    w = max(w - 2 * OVERLAP_TOL_PT, 0.1)
    h = max(h - 2 * OVERLAP_TOL_PT, 0.1)
    ca, sa = math.cos(ang), math.sin(ang)
    out = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2),
                   (-w / 2, h / 2)):
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def _area(p):
    s = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % len(p)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _clip(subject, clipper):
    """Sutherland-Hodgman clip of one convex polygon by another."""
    out = list(subject)
    for i in range(len(clipper)):
        if not out:
            return []
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        inp, out = out, []
        for j in range(len(inp)):
            cur, prv = inp[j], inp[j - 1]
            sc = ex * (cur[1] - a[1]) - ey * (cur[0] - a[0])
            sp = ex * (prv[1] - a[1]) - ey * (prv[0] - a[0])
            if sc >= 0:
                if sp < 0:
                    out.append(_isect(prv, cur, a, b))
                out.append(cur)
            elif sp >= 0:
                out.append(_isect(prv, cur, a, b))
    return out


def _isect(p1, p2, p3, p4):
    d = ((p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0]))
    if abs(d) < 1e-12:
        return p2
    n1 = p1[0] * p2[1] - p1[1] * p2[0]
    n2 = p3[0] * p4[1] - p3[1] * p4[0]
    return ((n1 * (p3[0] - p4[0]) - (p1[0] - p2[0]) * n2) / d,
            (n1 * (p3[1] - p4[1]) - (p1[1] - p2[1]) * n2) / d)


def _overlap_area(p, q):
    c = _clip(p, q)
    return _area(c) if len(c) >= 3 else 0.0


def _texts(fig):
    """Every text that is actually drawn.

    Matplotlib keeps a Text object for every tick the locator proposes,
    including ticks outside the current view limits. Those objects carry
    stale positions far off the canvas and are never rendered, so auditing
    them reports collisions and clipping that do not exist. Only tick labels
    whose tick lies inside the view interval are real.
    """
    stale = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            try:
                lo, hi = sorted(axis.get_view_interval())
            except Exception:
                continue
            for minor in (False, True):
                try:
                    locs = axis.get_ticklocs(minor=minor)
                    labs = axis.get_ticklabels(minor=minor)
                except Exception:
                    continue
                for loc, lab in zip(locs, labs):
                    if not (lo - 1e-9 <= loc <= hi + 1e-9):
                        stale.add(id(lab))

    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in stale:
            continue
        try:
            s = t.get_text()
        except Exception:
            continue
        if not s or not s.strip() or not t.get_visible():
            continue
        out.append(t)
    return out


def audit(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w_in = fig.get_size_inches()[0]
    scale = PRINT_WIDTH_IN / w_in
    res = []

    texts = _texts(fig)
    boxes = []
    for t in texts:
        try:
            bb = t.get_window_extent(renderer=r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t, bb))

        # TINY: size on the printed page
        pt = t.get_fontsize() * scale
        if pt < MIN_PRINT_PT:
            res.append(("TINY", name,
                        "%.1f pt on the page (%.1f pt in the script): %r"
                        % (pt, t.get_fontsize(), t.get_text()[:38])))

        # COLOUR
        if _orange(t.get_color()):
            res.append(("COLOUR", name, "orange text %r: %r"
                        % (t.get_color(), t.get_text()[:30])))

    # OUTSIDE: anything drawn off the canvas is clipped in the output
    fw, fh = fig.canvas.get_width_height()
    for t, bb in boxes:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
            res.append(("OUTSIDE", name,
                        "clipped: %r  box=[%.0f,%.0f,%.0f,%.0f] canvas=%dx%d"
                        % (t.get_text()[:28], bb.x0, bb.y0, bb.x1, bb.y1, fw, fh)))

    # OVERLAP, on the rotated box rather than its axis-aligned bounds.
    # A label at 38 degrees has an axis-aligned box far larger than its
    # glyphs, so neighbouring rotated tick labels appear to collide when
    # they do not. Comparing the true oriented rectangles removes that.
    polys = [(t, _obb(t, bb, r)) for t, bb in boxes]
    for i in range(len(polys)):
        ti, pi = polys[i]
        for j in range(i + 1, len(polys)):
            tj, pj = polys[j]
            area = _overlap_area(pi, pj)
            if area <= 0:
                continue
            frac = area / min(_area(pi), _area(pj))
            if frac < MIN_OVERLAP_FRAC:
                continue
            res.append(("OVERLAP", name, "%.0f%% of %r sits under %r"
                        % (100 * frac, ti.get_text()[:26], tj.get_text()[:26])))

    # COLOUR in the artists themselves
    for art in fig.findobj():
        for getter in ("get_color", "get_facecolor", "get_edgecolor"):
            f = getattr(art, getter, None)
            if f is None:
                continue
            try:
                c = f()
            except Exception:
                continue
            if isinstance(c, (list, tuple)) and c and hasattr(c[0], "__len__"):
                continue
            if _orange(c):
                res.append(("COLOUR", name, "orange in %s.%s"
                            % (type(art).__name__, getter)))
                break
    return res


_orig_savefig = Figure.savefig


def _savefig(self, fname, *a, **kw):
    try:
        label = os.path.basename(str(fname))
    except Exception:
        label = "figure"
    if str(fname).endswith(".pdf"):          # audit once per figure
        findings.extend(audit(self, label))
    return _orig_savefig(self, fname, *a, **kw)


Figure.savefig = _savefig


def main(which):
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    for mod in which:
        script = os.path.join(HERE, mod + ".py")
        if not os.path.exists(script):
            print("no such figure script: %s" % mod)
            continue
        before = len(findings)
        print("auditing %s" % mod, flush=True)
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit:
            pass
        except Exception as exc:
            findings.append(("ERROR", mod, "%s: %s" % (type(exc).__name__, exc)))
        if len(findings) == before:
            print("   clean")

    print("\n" + "=" * 68)
    if not findings:
        print("QA PASSED: no overlaps, no clipped labels, nothing under %.1f pt "
              "on the page, no orange." % MIN_PRINT_PT)
        return 0
    order = {"ERROR": 0, "OUTSIDE": 1, "OVERLAP": 2, "TINY": 3, "COLOUR": 4}
    findings.sort(key=lambda f: order.get(f[0], 9))
    for kind, name, msg in findings:
        print("  %-8s %-22s %s" % (kind, name, msg))
    print("\n%d findings" % len(findings))
    return 1


if __name__ == "__main__":
    args = sys.argv[1:]
    chosen = [a if a.startswith("figure_") else "figure_" + a for a in args]
    sys.exit(main(chosen or FIGURES))
