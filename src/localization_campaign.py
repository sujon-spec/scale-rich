"""
Localization and toughness across density, for the four specimen types.

Streams results/localization.jsonl.  Each row carries the whole
stress-strain envelope and the cumulative localization curve, so the figure
script never has to re-run a specimen.
"""

import json
import os
import time

import numpy as np

import localization as lz

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "localization.jsonl")

KINDS = ["square", "hex", "nullB", "ordered"]
RHOS = [0.10, 0.13, 0.16, 0.20, 0.25, 0.30]
SEEDS = list(range(8))
ALPHA = 0.5


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    done.add((d["kind"], d["rho_target"], d["seed"]))
                except Exception:
                    pass
        print("resuming: %d done" % len(done), flush=True)

    t0 = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for kind in KINDS:
            seeds = [0] if kind in ("square", "hex") else SEEDS
            for rt in RHOS:
                for sd in seeds:
                    if (kind, rt, sd) in done:
                        continue
                    row = {"kind": kind, "rho_target": rt, "seed": sd,
                           "alpha": ALPHA}
                    try:
                        r = lz.run_one(kind, rt, seed=sd, alpha=ALPHA)
                        row["rho"] = r["rho"]
                        row["n_elements"] = r["n_elements"]
                        row["stopped"] = r["stopped"]
                        row["eps"] = [float(x) for x in r["eps"]]
                        row["sig"] = [float(x) for x in r["sig"]]
                        row["L"] = [float(x) for x in r["L"]]
                        row["Lx"] = [float(x) for x in r["Lx"]]
                        row["L_rand"] = [float(x) for x in r["L_rand"]]
                        row["strip_count"] = [int(x) for x in r["strip_count"]]
                        for MM in (4, 8):
                            row["Lx_M%d" % MM] = float(r["Lx_M%d" % MM][-1])
                        row["n_breaks"] = len(r["L"])
                        for k, v in r.items():
                            if k.startswith("sum_"):
                                row[k] = float(v)
                        for es in (0.5, 0.8, 1.0):
                            row["W_%.1f" % es] = lz.toughness_at(
                                r["eps"], r["sig"], es)
                    except Exception as exc:
                        row["error"] = "%s: %s" % (type(exc).__name__, exc)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print("  %-7s rho*=%.2f s%d  %s"
                          % (kind, rt, sd,
                             row.get("error") or
                             "rho=%.4f  %3d breaks  L*=%.3f  W=%.3g  (%.0fs)"
                             % (row["rho"], row["n_breaks"],
                                row["Lx"][-1] if row["Lx"] else float("nan"),
                                row["W_0.8"], time.time() - t0)), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
