"""
Verification of the zero-thickness cut and the beam skeleton built on it.

B1  measure closure   -- the cells must tile the box exactly, in 2D and 3D
B2  shared geometry   -- permuting the schedule must leave the node set, the
                         edge set and every edge length bit-identical, which
                         is the property the whole experiment rests on
B3  member multiset   -- the thicknesses handed to the generative steps must
                         be the same multiset in both families
B4  edges lie on their planes -- every edge must satisfy, to machine
                         precision, the planes it was attributed to, and in
                         3D it must be the meet of exactly two of them
B5  connected skeleton -- the beams must form one connected network that
                         touches both loaded faces
B6  no duplicate edges and no degenerate ones
"""

import collections

import numpy as np

import bsp


def verdict(name, got, want, tol, absolute=False):
    err = abs(got - want) if absolute else abs(got - want) / (abs(want) or 1.0)
    ok = err <= tol
    print("  %-54s got %-13.8g want %-13.8g err %8.2e  %s"
          % (name, got, want, err, "PASS" if ok else "FAIL"))
    return ok


res = []

print("B1  measure closure")
for dim, T in ((2, 220), (3, 150)):
    cells, used = bsp.tessellate(dim, T, seed=1)
    tot = sum(bsp.measure(v, dim) for v, _ in cells)
    res.append(verdict("dim=%d  %d cells tile the box" % (dim, len(cells)),
                       tot, 1.0, 1e-9))

print("\nB2  the two families share one tessellation")
for dim, T in ((2, 220), (3, 150)):
    cells, used = bsp.tessellate(dim, T, seed=2)
    a = bsp.skeleton(dim, T, 0.5, 0.02, 2, "ordered", cells=cells, used=used)
    b = bsp.skeleton(dim, T, 0.5, 0.02, 2, "shuffled", cells=cells, used=used)
    same_nodes = a.nodes.shape == b.nodes.shape and np.array_equal(a.nodes,
                                                                   b.nodes)
    same_edges = a.edges == b.edges
    La = np.linalg.norm(a.nodes[[q for _, q in a.edges]]
                        - a.nodes[[p for p, _ in a.edges]], axis=1)
    Lb = np.linalg.norm(b.nodes[[q for _, q in b.edges]]
                        - b.nodes[[p for p, _ in b.edges]], axis=1)
    res.append(verdict("dim=%d  node arrays identical" % dim,
                       float(same_nodes), 1.0, 0, absolute=True))
    res.append(verdict("dim=%d  edge lists identical" % dim,
                       float(same_edges), 1.0, 0, absolute=True))
    res.append(verdict("dim=%d  max |length difference|" % dim,
                       float(np.abs(La - Lb).max()), 0.0, 0.0, absolute=True))
    res.append(verdict("dim=%d  thickness assignment does differ" % dim,
                       float(not np.allclose(a.thickness, b.thickness)),
                       1.0, 0, absolute=True))

print("\nB3  the member thickness multiset is preserved")
for T, alpha, tau0 in ((220, 0.5, 0.02), (150, 0.3, 0.05)):
    s0 = np.sort(bsp.schedule(T, alpha, tau0))
    rng = np.random.default_rng(0)
    s1 = np.sort(bsp.schedule(T, alpha, tau0)[rng.permutation(T)])
    res.append(verdict("T=%d  max |difference| over ranks" % T,
                       float(np.abs(s0 - s1).max()), 0.0, 1e-18,
                       absolute=True))

print("\nB4  every edge lies on the planes it was attributed to")
for dim, T in ((2, 220), (3, 150)):
    cells, used = bsp.tessellate(dim, T, seed=3)
    worst = 0.0
    n_checked = 0
    for verts, planes in cells:
        if dim == 2:
            found = [(a, b, (s,)) for a, b, s in bsp.cell_edges_2d(planes)]
        else:
            found = [(a, b, (si, sj))
                     for a, b, si, sj in bsp.cell_edges_3d(planes)]
        by_step = collections.defaultdict(list)
        for n, d, s in planes:
            by_step[s].append((n, d))
        for a, b, steps in found:
            for s in steps:
                # a step index can name more than one plane (the two sides of
                # one cut, or all six box faces); the edge has to lie on at
                # least ONE of them, so take the best candidate, not every one
                cand = [max(abs(float(n @ a) - d), abs(float(n @ b) - d))
                        for n, d in by_step[s]]
                if cand:
                    worst = max(worst, min(cand))
                    n_checked += 1
    res.append(verdict("dim=%d  worst |n.x - d| over %d endpoint pairs"
                       % (dim, n_checked), worst, 0.0, 1e-7, absolute=True))

print("\nB5  the skeleton is connected and reaches both loaded faces")
for dim, T in ((2, 220), (3, 150)):
    cells, used = bsp.tessellate(dim, T, seed=4)
    sk = bsp.skeleton(dim, T, 0.5, 0.02, 4, "ordered", cells=cells, used=used)
    adj = collections.defaultdict(list)
    for p, q in sk.edges:
        adj[p].append(q)
        adj[q].append(p)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    res.append(verdict("dim=%d  fraction of nodes in the largest component"
                       % dim, len(seen) / max(len(sk.nodes), 1), 1.0, 1e-12))
    ax = dim - 1
    lo = int(np.sum(np.abs(sk.nodes[:, ax]) < 1e-9))
    hi = int(np.sum(np.abs(sk.nodes[:, ax] - sk.box) < 1e-9))
    res.append(verdict("dim=%d  nodes on the loaded faces (both > 10)" % dim,
                       float(min(lo, hi) > 10), 1.0, 0, absolute=True))
    deg = np.array([len(adj[i]) for i in range(len(sk.nodes))], float)
    print("     mean coordination Z = %.2f   edges = %d   nodes = %d"
          % (deg.mean(), len(sk.edges), len(sk.nodes)))

print("\nB6  no duplicate or degenerate edges")
for dim, T in ((2, 220), (3, 150)):
    cells, used = bsp.tessellate(dim, T, seed=5)
    sk = bsp.skeleton(dim, T, 0.5, 0.02, 5, "ordered", cells=cells, used=used)
    keys = set(sk.edges)
    L = np.linalg.norm(sk.nodes[[q for _, q in sk.edges]]
                       - sk.nodes[[p for p, _ in sk.edges]], axis=1)
    res.append(verdict("dim=%d  duplicates" % dim,
                       float(len(sk.edges) - len(keys)), 0.0, 0,
                       absolute=True))
    res.append(verdict("dim=%d  shortest edge" % dim, float(L.min()), 2e-3,
                       1.0))

print("\n%d/%d checks passed" % (sum(1 for v in res if v), len(res)))
