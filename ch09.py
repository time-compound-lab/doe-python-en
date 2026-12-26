"""Chapter 9: Three-Level Arrays Dilute Interactions but Don't Remove Them

Run: python3 ch09.py
"""
import numpy as np
from scipy import stats
from doe import anova, cells

# also in doe.py
L9 = np.array([[a, b, (a + b) % 3, (a + 2 * b) % 3]
               for a in range(3) for b in range(3)])
print(L9.T)


# also in doe.py
L18 = np.array([[int(c) for c in row] for row in """
00000000 00111111 00222222
01001122 01112200 01220011
02010212 02121020 02202101
10022110 10100221 10211002
11012021 11120102 11201210
12021201 12102012 12210120
""".split()])
print(L18.shape)


# also in doe.py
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


for t, p, q in (L9, 1, 2), (L18, 2, 3), (L18, 1, 2):
    print(f"L{len(t)}, {p}×{q}")
    for j, v in leak(t, p, q).items():
        print(f"  column {j} {v:.3f}")


AB = np.array([[0, 3, 6],
               [3, 5, 4],
               [6, 4, 0]])


def false_alarm(table, a, b, times, runs=1000):
    """How often useless columns are significant"""
    d = {str(j): np.repeat(col, times)
         for j, col in enumerate(table.T, 1)}
    A, B = d[str(a)], d[str(b)]
    rng = np.random.default_rng(0)
    hit = dict.fromkeys(d, 0)
    for _ in range(runs):
        y = AB[A, B] + rng.normal(0, 1, len(A))
        r = anova(y, d, *d, show=False)
        for j in d:
            hit[j] += r[j][4] < 0.05
    return {j: h / runs for j, h in hit.items()
            if j not in (str(a), str(b))}


print("L9, each run twice")
for j, v in false_alarm(L9, 1, 2, 2).items():
    print(f"  column {j} {v:4.0%}")
print("L18")
for j, v in false_alarm(L18, 2, 3, 1).items():
    print(f"  column {j} {v:4.0%}")


GAIN = {"A": (0, 0.5), "B": (0, 4, 1),
        "C": (0, 1.5, 3), "E": (2, 0, -1)}
d18 = dict(zip("ABCDE", L18.T))


def process(d, rng):
    y = 30 + rng.normal(0, 1, len(d["A"]))
    for k, g in GAIN.items():
        y += np.array(g)[d[k]]
    return y.round(1)


y = process(d18, np.random.default_rng(1))
t = anova(y, d18, *"ABCDE")


print("grand mean", round(y.mean(), 2))
for k, v in d18.items():
    m = [y[v == i].mean() for i in range(v.max() + 1)]
    print(k, "  ".join(f"{x:5.2f}" for x in m))


# also in doe.py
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


best = {"B": 1, "C": 2, "E": 0}
guess, width = predict(y, d18, best, repeat=4)
print(f"predicted {guess:.1f} ± {width:.1f}")

rng = np.random.default_rng(2)
d1 = {k: np.full(4, best.get(k, 0)) for k in "ABCDE"}
check = process(d1, rng)
print("confirmed", check)
print(f"their mean {check.mean():.1f}")


rng = np.random.default_rng(4)
d9 = dict(zip("ABCD", np.repeat(L9, 2, axis=0).T))
y9 = 30 + AB[d9["A"], d9["B"]] + rng.normal(0, 1, 18)
best9 = {}
for k, v in d9.items():
    m = [y9[v == i].mean() for i in range(3)]
    best9[k] = int(np.argmax(m))
guess, width = predict(y9, d9, best9, repeat=4)
real = 30 + AB[best9["A"], best9["B"]]
check = real + rng.normal(0, 1, 4)
print(best9)
print(f"predicted {guess:.1f} ± {width:.1f}")
print(f"confirmation mean {check.mean():.1f}")
