import numpy as np, nullmodels as nm

T, A, TAU0 = 400, 0.5, 0.03
print("=== 1. does area/midline recover the input thickness? ===")
net = nm.build("ordered", T=T, alpha=A, tau0=TAU0, gen_seed=3, angle_seed=3)
want = np.sort(nm.schedule(T, A, TAU0))[::-1]
got  = np.sort(net.thickness)[::-1][:len(want)]
n = min(len(want), len(got))
print("max abs error over %d ligaments: %.3e" % (n, np.abs(want[:n]-got[:n]).max()))

print("\n=== 2. is the thickness multiset preserved across families? ===")
nets = {}
ref = net
for fam, kw in [("ordered",{}), ("nullA",{"c":0.0}), ("nullB",{"c":0.0})]:
    kw2 = dict(T=T, alpha=A, tau0=TAU0, gen_seed=3, angle_seed=3, **kw)
    if fam == "nullB": kw2["reference"] = ref
    nets[fam] = nm.build(fam, **kw2)
for fam, nt in nets.items():
    s = np.sort(nt.thickness)[::-1]
    m = min(len(s), len(want))
    print("%-8s n=%3d  max|tau-tau_ordered| over common ranks = %.2e" % (fam, len(s), np.abs(s[:m]-want[:m]).max()))

print("\n=== 3. summary table ===")
cols = ["family","n","yield","rho","spearman_tau_age","assortativity","mean_degree","mean_length","tau_vs_length","tau_vs_degree"]
hdr = "%-8s %4s %6s %7s %9s %9s %7s %8s %9s %9s" % ("family","n","yield","rho","sp(t,age)","assort","<k>","<len>","sp(t,len)","sp(t,k)")
print(hdr); print("-"*len(hdr))
for fam, nt in nets.items():
    s = nm.summarise(nt)
    print("%-8s %4d %6.2f %7.4f %9s %9.3f %7.2f %8.4f %9.3f %9.3f" % (
        s["family"], s["n"], s["yield"], s["rho"],
        "%.3f" % (s["spearman_tau_age"] if s["spearman_tau_age"] is not None else float("nan")),
        s["assortativity"], s["mean_degree"], s["mean_length"],
        s["tau_vs_length"], s["tau_vs_degree"]))
