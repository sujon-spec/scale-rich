import sys, os, random, io, contextlib
import numpy as np
import nullmodels  # noqa: F401  (puts the upstream generator on the path)
from SR_code import generate_line_segments_dynamic_thickness as G
FN = G.generate_line_segments_dynamic_thickness

def gen(T, thick, angles, config=None, seed=0):
    random.seed(seed); np.random.seed(seed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return FN(size=T, thickness_arr=list(thick), angles=list(angles),
                  config=config, epsilon=0, box_size=1)

T, a, t0 = 200, 0.5, 0.03
th = t0*(np.arange(1,T+1)**(-a))
rng = np.random.default_rng(7)
ang = rng.uniform(-np.pi, np.pi, T)

sd, pa, stk, cfg = gen(T, th, ang, None, seed=1)
print("run1  ligaments=%d  rho=%.5f  config_len=%d" % (len(stk), sum(v.area() for v in stk.values()), len(cfg)))

# replay with the SAME config and SAME thickness -> should be identical
sd2, pa2, stk2, cfg2 = gen(T, th, ang, cfg, seed=1)
print("replay ligaments=%d  rho=%.5f" % (len(stk2), sum(v.area() for v in stk2.values())))
sd3, pa3, stk3, cfg3 = gen(T, th, ang, cfg, seed=999)   # different RNG seed, same config
print("replay(diff seed) ligaments=%d rho=%.5f" % (len(stk3), sum(v.area() for v in stk3.values())))

# structure probe
k = list(stk.keys())[:3]
print("\nsegment_thickness_dict key sample:", k, type(stk[k[0]]).__name__)
p = stk[k[0]]
print("  vertices:", len(p.vertices), " has middle_segment:", p.middle_segment is not None)
if p.middle_segment is not None:
    print("  middle length = %.4f" % p.middle_segment.length())
seg_ids = list(sd.keys())
print("\nsegments_dict n=%d sample ids:" % len(seg_ids), seg_ids[:8])
s = sd[seg_ids[6]]
print("  neighbors of", seg_ids[6], "->", list(s.neighbors.keys()))
