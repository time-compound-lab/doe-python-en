"""Chapter 1: Try 20 Useless Additives and One Will "Work"

Run: python3 ch01.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(6)


def peel(n, effect=0):
    """Measure peel strength n times"""
    return rng.normal(37 + effect, 1.5, n).round(1)


without = peel(5)
water = peel(5)
print("without", without)
print("water  ", water)
m1, m2 = without.mean(), water.mean()
print(f"means {m1:.2f} and {m2:.2f}")


from itertools import combinations


def shuffle_p(a, b):
    """Count splits with at least this difference"""
    both = np.concatenate([a, b])
    gap = abs(b.mean() - a.mean())
    hit = total = 0
    n = range(len(both))
    for pick in combinations(n, len(a)):
        rest = np.delete(both, pick)
        g = abs(rest.mean() - both[list(pick)].mean())
        hit += g >= gap - 1e-9
        total += 1
    return hit, total


hit, total = shuffle_p(without, water)
print(f"{hit} of {total} splits = {hit/total:.2f}")


p = stats.ttest_ind(without, water).pvalue
print(f"t test p = {p:.2f}")


def p_value(effect):
    a, b = peel(5), peel(5, effect)
    return stats.ttest_ind(a, b).pvalue


rng = np.random.default_rng(0)
ps = np.array([p_value(0) for _ in range(1000)])
print("significant (p < 0.05)", (ps < 0.05).sum())
count = np.histogram(ps, 10, (0, 1))[0]
print("counts in steps of 0.1")
print(count.reshape(2, 5))


rng = np.random.default_rng(0)
ps3 = np.array([p_value(3) for _ in range(1000)])
print("significant", (ps3 < 0.05).sum())
count = np.histogram(ps3, 10, (0, 1))[0]
print(count.reshape(2, 5))


rng = np.random.default_rng(0)
hits = np.array([
    sum(p_value(0) < 0.05 for _ in range(20))
    for _ in range(1000)])
print("at least one", (hits > 0).sum())
print("significant per try", hits.mean())
print("by calculation", round(1 - 0.95 ** 20, 3))


rng = np.random.default_rng(0)
again = checked = 0
for _ in range(1000):
    if any(p_value(0) < 0.05 for _ in range(20)):
        checked += 1
        again += p_value(0) < 0.05
print(f"{again} of {checked} significant again")


rng = np.random.default_rng(1)
for n in (5, 100, 10000):
    a, b = peel(n), peel(n, 0.1)
    p = stats.ttest_ind(a, b).pvalue
    print(f"n = {n:5} diff {b.mean() - a.mean():5.2f}"
          f"  p = {p:.4f}")


rng = np.random.default_rng(3)
a, b = peel(5), peel(5, 3)
r = stats.ttest_ind(b, a).confidence_interval()
print(f"diff {b.mean() - a.mean():.2f}"
      f"  95% CI {r.low:.2f} to {r.high:.2f}")
