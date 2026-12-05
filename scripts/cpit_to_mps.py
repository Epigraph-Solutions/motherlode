# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Write a MineLib CPIT instance as a free-format MPS file (pure Python).

Formulation ("by" variables): x[b,t] = 1 if block b has been mined by the end
of period t (t = 0..T-1).

    max  sum_{b,t} p_b (d_t - d_{t+1}) x[b,t]          d_t = (1+r)^-t, d_T = 0
    s.t. x[b,t-1] - x[b,t] <= 0                         (Y_b_t,  t >= 1)
         x[b,t]   - x[p,t] <= 0   for each arc b<-p     (P_k_t)
         lo <= sum_b q_br (x[b,t] - x[b,t-1]) <= hi     (R_r_t,  x[b,-1] = 0)
         x binary

Usage: python3 scripts/cpit_to_mps.py data/minelib/zuck_medium zuck_medium [out.mps]
"""

import sys
from pathlib import Path


def read_cpit(path):
    hdr, sec, cur = {}, {}, None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s == "EOF":
                break
            k, colon, v = s.partition(":")
            if colon and v.strip():
                hdr[k.strip()] = v.strip()
            elif colon:
                cur = sec.setdefault(k.strip(), [])
            else:
                cur.append(s.split())
    nB, T, R = int(hdr["NBLOCKS"]), int(hdr["NPERIODS"]), int(hdr["NRESOURCE_SIDE_CONSTRAINTS"])
    rate = float(hdr["DISCOUNT_RATE"])
    profit = [0.0] * nB
    for row in sec["OBJECTIVE_FUNCTION"]:
        profit[int(row[0])] = float(row[1])
    limits = {}
    for row in sec.get("RESOURCE_CONSTRAINT_LIMITS", []):
        r, t, kind, vals = int(row[0]), int(row[1]), row[2].upper(), [float(v) for v in row[3:]]
        limits[r, t] = (None, vals[0]) if kind == "L" else (vals[0], None) if kind == "G" else (vals[0], vals[1])
    use = [[] for _ in range(nB)]
    for row in sec.get("RESOURCE_CONSTRAINT_COEFFICIENTS", []):
        q = float(row[2])
        if q:
            use[int(row[0])].append((int(row[1]), q))
    return hdr.get("NAME", path.stem), nB, T, R, rate, profit, limits, use


def read_prec(path, nB):
    preds = [[] for _ in range(nB)]
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            b, n = int(parts[0]), int(parts[1])
            preds[b] = sorted({int(p) for p in parts[2 : 2 + n]} - {b})
    raw = sum(map(len, preds))
    preds = transitive_reduction(preds)

    succ_arcs = [[] for _ in range(nB)]  # arcs where block is the successor b
    pred_arcs = [[] for _ in range(nB)]  # arcs where block is the predecessor p
    k = 0
    for b in range(nB):
        for p in preds[b]:
            succ_arcs[b].append(k)
            pred_arcs[p].append(k)
            k += 1
    print(f"precedence: {raw} arcs -> {k} after transitive reduction")
    return k, succ_arcs, pred_arcs


def transitive_reduction(preds):
    """Drop arc b<-p when p is already an ancestor of another predecessor of b.
    Ancestor sets are Python-int bitsets, built in topological order."""
    nB = len(preds)
    indeg = [len(ps) for ps in preds]
    succs = [[] for _ in range(nB)]
    for b, ps in enumerate(preds):
        for p in ps:
            succs[p].append(b)
    order = [b for b in range(nB) if indeg[b] == 0]
    for b in order:  # Kahn's algorithm; `order` grows as we go
        for s in succs[b]:
            indeg[s] -= 1
            if indeg[s] == 0:
                order.append(s)
    if len(order) != nB:
        raise ValueError("precedence graph has a cycle")
    anc = [0] * nB  # strict ancestors of each block
    reduced = [None] * nB
    for b in order:
        ps = preds[b]
        implied = 0
        for p in ps:
            implied |= anc[p]
        reduced[b] = [p for p in ps if not (implied >> p) & 1]
        a = implied
        for p in ps:
            a |= 1 << p
        anc[b] = a
    return reduced


def g(v):
    return repr(float(v)) if v != int(v) or abs(v) >= 1e15 else str(int(v))


def main(directory, name, out=None):
    d = Path(directory)
    out = Path(out or d / f"{name}.mps")
    pname, nB, T, R, rate, profit, limits, use = read_cpit(d / f"{name}.cpit")
    nA, succ_arcs, pred_arcs = read_prec(d / f"{name}.prec", nB)
    disc = [(1 + rate) ** -t for t in range(T)] + [0.0]

    with open(out, "w", buffering=1 << 24) as f:
        w = f.write
        w(f"NAME {pname}_CPIT\nOBJSENSE\n    MAX\nROWS\n N obj\n")
        for r in range(R):
            for t in range(T):
                lo, hi = limits.get((r, t), (None, None))
                w(f" {'L' if hi is not None else 'G'} R{r}_{t}\n")
        for b in range(nB):
            for t in range(1, T):
                w(f" L Y{b}_{t}\n")
        for k in range(nA):
            for t in range(T):
                w(f" L P{k}_{t}\n")

        w("COLUMNS\n M1 'MARKER' 'INTORG'\n")
        for b in range(nB):
            pb, ub, sa, pa = profit[b], use[b], succ_arcs[b], pred_arcs[b]
            for t in range(T):
                x = f"x{b}_{t}"
                ents = []
                c = pb * (disc[t] - disc[t + 1])
                if c:
                    ents.append(("obj", c))
                for r, q in ub:
                    ents.append((f"R{r}_{t}", q))
                    if t + 1 < T:
                        ents.append((f"R{r}_{t + 1}", -q))
                if t >= 1:
                    ents.append((f"Y{b}_{t}", -1))
                if t + 1 < T:
                    ents.append((f"Y{b}_{t + 1}", 1))
                ents.extend((f"P{k}_{t}", 1) for k in sa)
                ents.extend((f"P{k}_{t}", -1) for k in pa)
                for row, v in ents:
                    w(f" {x} {row} {g(v)}\n")
        w(" M2 'MARKER' 'INTEND'\nRHS\n")
        for r in range(R):
            for t in range(T):
                lo, hi = limits.get((r, t), (None, None))
                rhs = hi if hi is not None else lo
                if rhs is not None and rhs != 0:
                    w(f" rhs R{r}_{t} {g(rhs)}\n")
        ranges = [(r, t, hi - lo) for (r, t), (lo, hi) in limits.items() if lo is not None and hi is not None]
        if ranges:
            w("RANGES\n")
            for r, t, span in ranges:
                w(f" rng R{r}_{t} {g(span)}\n")
        w("BOUNDS\n")
        for b in range(nB):
            for t in range(T):
                w(f" BV bnd x{b}_{t}\n")
        w("ENDATA\n")

    print(f"{out}: {nB * T} binaries, {R * T + nB * (T - 1) + nA * T} rows "
          f"({nA} precedence arcs x {T} periods)")


if __name__ == "__main__":
    main(*sys.argv[1:])
