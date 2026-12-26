"""Chapter 3: How Many Replicates Do You Need?

Run: python3 ch03.py
"""
import numpy as np
from scipy import stats


def power(n, diff, k=2, times=10000, seed=0):
    """Power: how often a difference of diff sigmas

    is found. One of the k levels is higher by diff
    """
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, (k, n, times))
    y[0] += diff
    return (stats.f_oneway(*y).pvalue < 0.05).mean()


for n in (3, 5, 10, 17, 23):
    print(f"n = {n:2}  found {power(n, 1):.0%}")


def when_significant(n, diff=1, times=10000):
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (n, times))
    b = rng.normal(diff, 1, (n, times))
    gap = (b - a).mean(axis=0)
    hit = stats.ttest_ind(a, b).pvalue < 0.05
    found = gap[hit]
    back = (found < 0).mean()
    return gap.mean(), found.mean(), back


print("       all  signif.  reversed")
for n in (3, 5, 10, 17):
    every, hit, reverse = when_significant(n)
    print(f"n = {n:2}{every:6.2f}"
          f"{hit:7.2f}{reverse:10.1%}")


# also in doe.py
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


print("diff/sigma    levels: 2   3   5")
for diff in (0.5, 1, 1.5, 2, 3):
    ns = [need(diff, k) for k in (2, 3, 5)]
    print(f"{diff:6}" + " " * 13 + "".join(
        f"{n:4}" for n in ns))


for n, diff, k in ((3, 1, 2), (17, 1, 2), (5, 2, 3)):
    print(f"{power(n, diff, k):.3f}"
          f"  {exact_power(n, diff, k):.3f}")


old = np.array([37.2, 35.9, 38.1])
new = np.array([36.4, 34.8, 37.0])
t = stats.ttest_ind(new, old)
ci = t.confidence_interval()
gap = new.mean() - old.mean()
print(f"diff {gap:.2f}  p = {t.pvalue:.2f}")
print(f"95% CI {ci.low:.1f} to {ci.high:.1f}")


rng = np.random.default_rng(0)
for n in (3, 5, 8, 12):
    ok = 0
    for _ in range(2000):
        a, b = rng.normal(0, 1.1, (2, n))
        t = stats.ttest_ind(a, b)
        c = t.confidence_interval()
        ok += -2 < c.low and c.high < 2
    print(f"n = {n:2}  {ok / 2000:.0%}")


def peek(limit, rng):
    """Start with 3, stop once it's significant"""
    a, b = rng.normal(size=(2, 3)).tolist()
    while True:
        if stats.ttest_ind(a, b).pvalue < 0.05:
            return True
        if len(a) >= limit:
            return False
        a.append(rng.normal())
        b.append(rng.normal())


rng = np.random.default_rng(0)
for limit in (3, 5, 10, 20):
    hit = sum(peek(limit, rng) for _ in range(2000))
    print(f"up to {limit:2} each  {hit / 20:.1f}%")
