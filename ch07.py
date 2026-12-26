"""Chapter 7: A Factor That Does Nothing Turns Out Significant

Run: python3 ch07.py
"""
import numpy as np
from itertools import permutations, product
from doe import anova, L8

# True means. Rows: temperature A. Columns: time B
TRUE = [[30, 38],
        [40, 36]]


def peel(A, B, C, D, rng):
    """The made-up process: one strength reading"""
    return TRUE[A][B] + 3 * D + rng.normal(0, 1)


def experiment(cols, rng, repeat=1):
    """Put A, B, C, D in these columns and run"""
    runs = np.repeat(L8, repeat, axis=0)
    d = {k: runs[:, c - 1]
         for k, c in zip("ABCD", cols)}
    y = [round(peel(*r, rng), 1)
         for r in zip(*d.values())]
    return d, y


rng = np.random.default_rng(11)
d, y = experiment((1, 2, 3, 4), rng)
print("A B C D  strength")
for *r, v in zip(*d.values(), y):
    print(*r, "", v)


table = anova(y, d, "A", "B", "C", "D")


def best(d, y):
    """Best level of each factor and the prediction"""
    y, m = np.array(y), np.mean(y)
    pick, guess = [], m
    for v in d.values():
        up = [y[v == k].mean() for k in (0, 1)]
        pick.append(int(up[1] > up[0]))
        guess += max(up) - m
    return pick, guess


pick, guess = best(d, y)
rng = np.random.default_rng(100)
again = [peel(*pick, rng) for _ in range(5)]
print("chosen setting", pick)
print(f"predicted {guess:.1f}")
print(f"confirmation run {np.mean(again):.1f}")


def wrong(cols, repeat, times=1000):
    """Percentage of experiments with C significant"""
    rng, hit = np.random.default_rng(0), 0
    for _ in range(times):
        d, y = experiment(cols, rng, repeat)
        t = anova(y, d, *"ABCD", show=False)
        hit += t["C"][-1] < 0.05
    return 100 * hit / times


for n in (1, 2, 5, 10):
    rate = wrong((1, 2, 3, 4), n)
    print(f"{8 * n:2} runs  {rate:.1f}%")


print(1 ^ 2, 1 ^ 4, 2 ^ 4, 3 ^ 5)
for p in range(1, 8):
    for q in range(1, 8):
        if p != q:
            r = p ^ q
            differ = L8[:, p - 1] != L8[:, q - 1]
            assert (L8[:, r - 1] == differ).all()
print("all 42 pairs agree")


rng = np.random.default_rng(11)
d2, y2 = experiment((1, 2, 7, 4), rng)
table2 = anova(y2, d2, "A", "B", "C", "D", "A:B")


def pairs(d, y):
    """Mean of each combination of A and B"""
    y, A, B = np.array(y), d["A"], d["B"]
    return {(a, b): y[(A == a) & (B == b)].mean()
            for a, b in product((0, 1), repeat=2)}


for (a, b), m in pairs(d2, y2).items():
    print(f"A={a} B={b}  {m:.1f}")


def judge(cols, terms, times=1000):
    """How often C, and A:B, are significant"""
    rng = np.random.default_rng(0)
    c = ab = 0
    for _ in range(times):
        d, y = experiment(cols, rng)
        t = anova(y, d, *terms, show=False)
        c += t["C"][-1] < 0.05
        ab += "A:B" in t and t["A:B"][-1] < 0.05
    return int(c), int(ab)


print(judge((1, 2, 3, 4), "ABCD"))
print(judge((1, 2, 7, 4), [*"ABCD", "A:B"]))


def score(cols, by_pair, times=1000):
    """How often we pick the best, A=1 B=0 D=1"""
    rng, ok = np.random.default_rng(0), 0
    for _ in range(times):
        d, y = experiment(cols, rng)
        (a, b, _, dd), _ = best(d, y)
        if by_pair:
            m = pairs(d, y)
            a, b = max(m, key=m.get)
        ok += (a, b, dd) == (1, 0, 1)
    return ok


for cols in ((1, 2, 3, 4), (1, 2, 7, 4)):
    print(cols, score(cols, False), score(cols, True))


ways = list(permutations(range(1, 8), 4))
bad = [w for w in ways if w[0] ^ w[1] in w[2:]]
print(len(ways), len(bad), len(bad) / len(ways))


NAMES = ["speed", "feed", "grit", "direction", "lot"]
# speed changes every value, feed every 2nd, ...
STRENGTH = np.array([
    680.45, 722.48, 702.14, 666.93,
    703.67, 642.14, 692.98, 669.26,
    491.58, 475.52, 478.76, 568.23,
    444.72, 410.37, 428.51, 491.47,
    607.34, 620.80, 610.55, 638.04,
    585.19, 586.17, 601.67, 608.31,
    442.90, 434.41, 417.66, 510.84,
    392.11, 343.22, 385.52, 446.73])
bit = np.array([np.arange(32) >> k & 1
                for k in range(5)])


def gap(on, y):
    """Mean where on is 1, minus mean where it's 0"""
    on = np.asarray(on)
    return y[on == 1].mean() - y[on == 0].mean()


full = [gap(b, STRENGTH) for b in bit]

# from the left
rows = L8[:, :5]
y8 = STRENGTH[rows @ (1, 2, 4, 8, 16)]
part = [gap(rows[:, k], y8) for k in range(5)]
print("32 runs 8 runs")
for n, f, p in zip(NAMES, full, part):
    print(f"{f:7.1f}{p:7.1f}  {n}")


def parts(col, cols):
    """Each effect that lands in col, from all 32"""
    for on in product((0, 1), repeat=5):
        c, differ, name = 0, 0, []
        for k in range(5):
            if on[k]:
                c = c ^ cols[k]
                differ = differ ^ bit[k]
                name.append(NAMES[k])
        if c == col:
            v = gap(differ, STRENGTH)
            yield "×".join(name), v


found = list(parts(1, (1, 2, 3, 4, 5)))
for name, v in found:
    print(f"{v:6.2f} {name}")
print(f"{sum(v for _, v in found):6.2f} total")
print(f"{part[0]:6.2f} column 1 of the L8")


got = []
for cols in permutations(range(7), 5):
    for flip in product((0, 1), repeat=5):
        r = L8[:, cols] ^ flip
        v = STRENGTH[r @ (1, 2, 4, 8, 16)]
        got.append([gap(c, v) for c in r.T])
got = np.array(got)
print(len(got), "assignments")
for k, n in enumerate(NAMES):
    g, f = got[:, k], full[k]
    rev = (g * f < 0).mean()
    print(f"{f:6.1f}{g.min():7.1f}{g.max():7.1f}"
          f"{rev:4.0%} {n}")


# also in doe.py
from itertools import combinations


def hidden(cols, col):
    """Every two-factor interaction in column col"""
    return [f"{p}:{q}"
            for p, q in combinations(cols, 2)
            if cols[p] ^ cols[q] == col]


for cols in ({"A": 1, "B": 2, "C": 3, "D": 4},
             {"A": 1, "B": 2, "C": 7, "D": 4},
             dict(zip("ABCDEFG", range(1, 8)))):
    print("columns", *cols.values())
    for name, c in cols.items():
        h = hidden(cols, c)
        print("  ", name, "←", ", ".join(h) or "none")


# also in doe.py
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


t = report(y, {"A": 1, "B": 2, "C": 3, "D": 4})


cols2 = {"A": 1, "B": 2, "C": 7, "D": 4}
t = report(y2, cols2, "A:B")


more = y2 + 6 * (d2["A"] != d2["D"])
t = report(more, cols2, "A:B")
