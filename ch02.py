"""Chapter 2: Building the ANOVA Table by Hand and in Python

Run: python3 ch02.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
for k in (3, 5, 7):
    hit = 0
    for _ in range(2000):
        g = rng.normal(0, 1, (k, 4))  # no difference
        hit += any(
            stats.ttest_ind(g[i], g[j]).pvalue < 0.05
            for i in range(k) for j in range(i))
    print(f"{k} levels  {hit / 20:.1f}%")


p = stats.f.sf(14.4, 2, 9)
print(f"p = {p:.4f}")


# also in doe.py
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


# also in doe.py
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


y = [32, 34, 33, 33, 35, 38, 38, 37, 35, 34, 36, 35]
d = {"A": np.repeat([120, 140, 160], 4)}
table = anova(y, d, "A")


import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

df = pd.DataFrame({"y": y, **d})
check = anova_lm(ols("y ~ C(A)", df).fit())
print(check.T.round(4))


# ten-thousandths above 196; one row per instrument
over = """
 3052  1240  1890  2569  3403
 3042  3825  1669  3257   422
 1303  2005  2889   343  1811
 2795  1748  1494  1485  -115
 2119  1051  1850    52  2090
""".split()
ohm = [196 + int(x) / 10000 for x in over]
machine = {"A": np.repeat(range(5), 5)}
r = anova(ohm, machine, "A")
print(f"F    {r['A'][3]:.12f}")
print("NIST 1.180462374403")


g = np.array(y).reshape(3, 4)
t = stats.tukey_hsd(*g)
ci = t.confidence_interval()
for i, j in ((1, 0), (2, 0), (1, 2)):
    gap, p = t.statistic[i, j], t.pvalue[i, j]
    low, high = ci.low[i, j], ci.high[i, j]
    print(f"A{i+1}-A{j+1} {gap:.0f}"
          f"  ({low:5.2f} to {high:.2f})  p={p:.3f}")


rng = np.random.default_rng(0)
trial = {
    "as assumed":
        lambda: rng.normal(size=(3, 4)),
    "skewed":
        lambda: rng.exponential(size=(3, 4)),
    "one level scatters 3x":
        lambda: rng.normal(size=(3, 4))
        * [[1], [1], [3]],
    "same part measured twice":
        lambda: rng.normal(size=(3, 2)).repeat(2, 1),
}
for name, make in trial.items():
    ps = [stats.f_oneway(*make()).pvalue
          for _ in range(10000)]
    rate = np.mean(np.array(ps) < 0.05)
    print(f"{rate:6.1%}  {name}")
