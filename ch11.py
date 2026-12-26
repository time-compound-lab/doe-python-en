"""Chapter 11: When the S/N Ratio Gets It Wrong

Run: python3 ch11.py
"""
import numpy as np
from doe import L8, L9, anova


def times(A, B, C, z):
    """Multiplying process. z: what shakes it"""
    z = np.asarray(z)
    mean = 40 * (1, 1.4)[A] * (1, 1.15)[B]
    return mean * (1 + (0.08, 0.04)[C] * z)


def plus(A, B, C, z):
    """Adding process"""
    z = np.asarray(z)
    mean = 40 + 16 * A + 6 * B
    return mean + 3 * (1, 0.5)[C] * (1, 1.2)[A] * z


def sn(y):
    ratio = y.mean() ** 2 / y.var(ddof=1)
    return 10 * np.log10(ratio)


# also in doe.py
def ln_s(y):
    """Scatter only. Sign flipped: larger is better"""
    return -np.log(y.std(ddof=1))


X = L8[:, [0, 1, 3]]


def both_ends(rng):
    """Fix the source at low, low, high, high"""
    return rng.normal((-1, -1, 1, 1), 0.2)


def recommend(process, score, runs=1000):
    """How often level 1 of each factor is picked"""
    rng = np.random.default_rng(0)
    pick = np.zeros(3)
    for _ in range(runs):
        ys = [process(*x, both_ends(rng)) for x in X]
        v = np.array([score(y) for y in ys])
        pick += [v[c == 1].mean() > v[c == 0].mean()
                 for c in X.T]
    return pick / runs


print("                A1    B1    C1")
for p, name in ((times, "multiply"), (plus, "add")):
    for score in (sn, ln_s):
        r = recommend(p, score)
        print(f"{name:8} {score.__name__:4}",
              " ".join(f"{x:5.0%}" for x in r))


def slope(process, noise, rng):
    """Slope of ln s on ln mean, allowing for C"""
    ys = [process(*x, noise(rng)) for x in X]
    m = np.log([y.mean() for y in ys])
    s = np.log([y.std(ddof=1) for y in ys])
    M = np.column_stack([np.ones(8), X[:, 2], m])
    return np.linalg.lstsq(M, s)[0][2]


def by_chance(rng):
    return rng.normal(size=4)


for p, name in ((times, "multiply"), (plus, "add")):
    for noise in (both_ends, by_chance):
        rng = np.random.default_rng(1)
        b = [slope(p, noise, rng)
             for _ in range(1000)]
        lo, mid, hi = np.percentile(b, (5, 50, 95))
        print(f"{name:8} {noise.__name__:9} "
              f"{mid:3.1f} {lo:4.1f} to {hi:3.1f}")


def sn_small(y):
    v = -10 * np.log10((y ** 2.0).mean())
    return round(v, 2)


def sn_large(y):
    v = -10 * np.log10((y ** -2.0).mean())
    return round(v, 2)


steady = np.array([5, 5, 5, 5])
wild = np.array([-1, 7, -1, 7])
print(f"smaller {sn_small(steady)}  {sn_small(wild)}")

even = np.array([30, 30, 30, 30])
one_bad = np.array([60, 60, 60, 15.6])
print(f"larger  {sn_large(even)} {sn_large(one_bad)}")


def coat(A, B, C, D, N, rng):
    mean = 40 * (1, 1.25, 1.5)[A] * (1, 0.9, 0.8)[B]
    shake = (0.12, 0.04, 0.08)[C]
    return mean * (1 + shake * N) + rng.normal(0, 0.6)


rng = np.random.default_rng(3)
Y = np.array([[coat(*row, N, rng)
               for N in (-1, -1, 1, 1)]
              for row in L9]).round(1)

d = dict(zip("ABCD", np.repeat(L9, 4, axis=0).T))
d["N"] = np.tile([0, 0, 1, 1], 9)
t = anova(10 * np.log(Y.ravel()), d, *"ABCDN",
          "A:N", "B:N", "C:N", "D:N")


rng = np.random.default_rng(0)
for slip in (0, 0.02):
    hit = np.zeros(2)
    for _ in range(500):
        W = np.array([[coat(*row, N, rng)
                       for N in (-1, -1, 1, 1)]
                      for row in L9])
        W *= 1 + slip * rng.normal(size=(9, 1))
        t = anova(10 * np.log(W.ravel()), d,
                  *"ABCDN", "A:N", "B:N", "C:N",
                  "D:N", show=False)
        hit += [t[k][4] < 0.05 for k in ("D", "D:N")]
    a, b = hit / 500
    print(f"slip {slip:.0%}  D {a:.0%}  D:N {b:.0%}")
