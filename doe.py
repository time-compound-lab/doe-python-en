"""A toolbox for design of experiments: the functions built in Chapters 2 through 12"""
from itertools import combinations

import numpy as np
from scipy import stats


def cells(d, term):
    """One 0/1 column per combination of levels"""
    n = len(next(iter(d.values())))
    Z = np.ones((n, 1))
    for name in term.split(":"):
        v = np.asarray(d[name])
        one = v[:, None] == np.unique(v)
        Z = Z[:, :, None] * one[:, None]
        Z = Z.reshape(n, -1)
    return Z


def anova(y, d, *terms, show=True):
    """ANOVA table. d is {"A": levels of A, ...}"""
    y = np.asarray(y, float)
    dev = y - y.mean()
    X, k0, left = np.ones((len(y), 1)), 1, dev @ dev
    total, out = (left, len(y) - 1), {}
    for t in terms:
        X = np.hstack([X, cells(d, t)])
        b, _, k, _ = np.linalg.lstsq(X, dev, 1e-9)
        now = ((dev - X @ b) ** 2).sum()
        out[t] = left - now, int(k) - k0
        k0, left = int(k), now
    dfe = len(y) - k0
    MSE = left / dfe if dfe else np.nan
    for t, (SS, df) in out.items():
        F = SS / df / MSE
        p = stats.f.sf(F, df, dfe)
        out[t] = SS, df, SS / df, F, p
    out["e"], out["T"] = (left, dfe, MSE), total
    if show:
        head = "{:>10}{:>3}{:>7}{:>7}{:>7}"
        print(head.format("SS", "df", "MS", "F", "p"))
        for t, r in out.items():
            # one decimal place from 1,000 up
            c = [f"{x:6.{1 + (x < 1000)}f}"
                 for x in r[:4]]
            print(f"{t:3} {c[0]}{r[1]:3}", *c[2:],
                  *(f"{p:6.4f}" for p in r[4:]))
    return out


def two_level(k):
    """Two-level array: 2^k runs, 2^k - 1 columns"""
    n = 2 ** k
    base = [(np.arange(n) >> (k - 1 - i)) & 1
            for i in range(k)]
    table = []
    for j in range(1, n):
        col = np.zeros(n, int)
        for i in range(k):
            if j >> i & 1:
                col = col ^ base[i]
        table.append(col)
    return np.array(table).T


L4, L8, L16 = two_level(2), two_level(3), two_level(4)


def hidden(cols, col):
    """Every two-factor interaction in column col"""
    return [f"{p}:{q}"
            for p, q in combinations(cols, 2)
            if cols[p] ^ cols[q] == col]


def report(y, cols, *pairs, table=L8):
    """ANOVA table that names what shares a column"""
    y = np.asarray(y, float)
    if table.max() > 1:
        raise ValueError("two-level arrays only")
    if y.size % len(table) or np.isnan(y).any():
        raise ValueError("wrong count or blank value")
    # r is the number of replicates
    r = y.size // len(table)
    d = {k: np.repeat(table[:, c - 1], r)
         for k, c in cols.items()}
    t = anova(y.ravel(), d, *cols, *pairs, show=False)
    head = "{:>10}{:>3}{:>7}{:>6} suspect"
    print(head.format("SS", "df", "F", "p"))
    empty = set(range(1, table.shape[1] + 1))
    for name in [*cols, *pairs]:
        SS, df, MS, F, p = t[name]
        col = 0
        for k in name.split(":"):
            col ^= cols[k]
        empty.discard(col)
        h = [x for x in hidden(cols, col)
             if x != name]
        print(f"{name:3} {SS:6.2f}{df:3} {F:6.2f}"
              f" {p:6.4f}", " ".join(h) or "-")
    SS, df, _ = t["e"]
    h = [x for c in sorted(empty)
         for x in hidden(cols, c)]
    print(f"e   {SS:6.2f}{df:3}")
    for i in range(0, len(h), 6):
        print("in e:", *h[i:i + 6])
    return t


def assign(names, *pairs, table=L8):
    """Search for an assignment. pairs: like "A:B"

    Returns (number hidden, factor -> column).
    """
    want = [p.split(":") for p in pairs]
    best = [10 ** 9, None]

    def go(cols):
        known = [cols[p] ^ cols[q] for p, q in want
                 if p in cols and q in cols]
        keep = [*cols.values(), *known]
        if len(set(keep)) < len(keep):
            # columns overlap
            return
        bad = sum(len(hidden(cols, c)) for c in keep)
        bad -= len(known)
        if bad >= best[0]:
            return                      # can't win
        if len(cols) == len(names):
            best[:] = bad, cols
            return
        k = len(cols)
        free = range(1, table.shape[1] + 1)
        for c in [k + 1] if k < 2 else free:
            go({**cols, names[k]: c})

    go({})
    return tuple(best)


L9 = np.array([[a, b, (a + b) % 3, (a + 2 * b) % 3]
               for a in range(3) for b in range(3)])

L18 = np.array([[int(c) for c in row] for row in """
00000000 00111111 00222222
01001122 01112200 01220011
02010212 02121020 02202101
10022110 10100221 10211002
11012021 11120102 11201210
12021201 12102012 12210120
""".split()])


def exact_power(n, diff, k=2):
    """Power. One of k levels is higher by diff"""
    f1, f2 = k - 1, k * (n - 1)
    spread = n * diff ** 2 * (k - 1) / k
    line = stats.f.ppf(0.95, f1, f2)
    return stats.ncf.sf(line, f1, f2, spread)


def need(diff, k=2, goal=0.8):
    """Fewest replicates that reach the power goal"""
    n = 2
    while exact_power(n, diff, k) < goal:
        n += 1
    return n


def sheet(cols, levels, table=L8, repeat=1, seed=0,
          excel=False):
    """Run order and settings. levels: two values"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(
        np.repeat(range(len(table)), repeat))
    rows = [["run", "row", *cols]]
    for i, r in enumerate(order, 1):
        rows.append([str(i), str(r + 1)] + [
            str(levels[k][table[r, c - 1]])
            for k, c in cols.items()])
    # pad every column to its longest entry
    wide = [max(map(len, c)) for c in zip(*rows)]
    for row in rows:
        line = [x.ljust(w) for x, w in zip(row, wide)]
        print("\t".join(row) if excel
              else " ".join(line).rstrip())


def axes(X):
    """Orthogonal axes of the space X spans"""
    U, s, _ = np.linalg.svd(X)
    return U[:, :(s > 1e-9).sum()]


def leak(table, p, q):
    """Share of p x q that leaks into each column"""
    d = {str(j): c for j, c in enumerate(table.T, 1)}
    p, q = str(p), str(q)
    main = axes(np.hstack([cells(d, p), cells(d, q)]))
    Z = cells(d, f"{p}:{q}")
    Z = axes(Z - main @ (main.T @ Z))   # main out
    out = {}
    for j in d:
        if j not in (p, q):
            C = cells(d, j)
            C = axes(C - C.mean(axis=0))
            both = ((C.T @ Z) ** 2).sum()
            out[j] = both / Z.shape[1]
    return out


def predict(y, d, best, repeat):
    """Predicted mean of repeat runs, and its width"""
    y = np.asarray(y)
    r = anova(y, d, *best, show=False)
    dfe, MSE = r["e"][1:]
    guess = y.mean()
    for k, v in best.items():
        guess += y[d[k] == v].mean() - y.mean()
    used = 1 + sum(r[k][1] for k in best)
    width = stats.t.ppf(0.975, dfe) * np.sqrt(
        MSE * (used / len(y) + 1 / repeat))
    return guess, width


def sn_target(y):
    """Nominal-the-best S/N ratio"""
    ratio = y.mean() ** 2 / y.var(ddof=1)
    return 10 * np.log10(ratio)


def sensitivity(y):
    return 10 * np.log10(y.mean() ** 2)


def ln_s(y):
    """Scatter only. Sign flipped: larger is better"""
    return -np.log(y.std(ddof=1))


def surface(u, v):
    """The six terms of the second-order formula"""
    return np.column_stack(
        [np.ones_like(u), u, v, u * u, v * v, u * v])


def summit(b):
    """Stationary point, curvatures (eigenvalues)"""
    B = np.array([[b[3], b[5] / 2], [b[5] / 2, b[4]]])
    point = np.linalg.solve(-2 * B, b[1:3])
    return point, np.linalg.eigvalsh(B)


def rim(b, r=2 ** 0.5):
    """Point at distance r with the best prediction"""
    a = np.linspace(0, 2 * np.pi, 361)
    edge = r * np.column_stack([np.cos(a), np.sin(a)])
    return edge[np.argmax(surface(*edge.T) @ b)]
