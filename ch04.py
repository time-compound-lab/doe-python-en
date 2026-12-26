"""Chapter 4: One Factor at a Time Walks Past the Summit

Run: python3 ch04.py
"""
import numpy as np
from scipy import stats
from doe import anova

# True means. Rows: temperature (0 low, 1 high).
# Columns: time (0 short, 1 long)
TRUE = np.array([[30, 38],
                 [40, 36]])

now = (0, 1)
print("current setting", TRUE[now])
print("raise temperature only", TRUE[1, 1])
print("shorten time only", TRUE[0, 0])
print("change both", TRUE[1, 0])


def ridge(t, m):
    """True strength at t deg C and m minutes"""
    u, v = (t - 140) / 20, (m - 30) / 10
    side, along = u + v, u - v - 4
    return 40 - 2 * side ** 2 - 0.5 * along ** 2


T, M = range(100, 181, 20), range(10, 51, 10)
t, m = 120, 30
print(f"start   {t}°C {m} min  {ridge(t, m):.1f}")
for _ in range(3):
    t = max(T, key=lambda x: ridge(x, m))
    m = max(M, key=lambda x: ridge(t, x))
    print(f"        {t}°C {m} min  {ridge(t, m):.1f}")
top = max(((ridge(a, b), a, b) for a in T for b in M))
print(f"summit  {top[1]}°C {top[2]} min {top[0]:.1f}")


rng = np.random.default_rng(5)
A = np.repeat([0, 0, 1, 1], 2)
B = np.repeat([0, 1, 0, 1], 2)
y = (TRUE[A, B] + rng.normal(0, 1, 8)).round(1)
print(y.reshape(4, 2))
table = anova(y, {"A": A, "B": B}, "A", "B", "A:B")


mean = y.reshape(4, 2).mean(axis=1).reshape(2, 2)
print(mean)
a = mean[1].mean() - mean[0].mean()
b = mean[:, 1].mean() - mean[:, 0].mean()
ab = (mean[0, 1] + mean[1, 0]
      - mean[0, 0] - mean[1, 1]) / 2
for name, gap in (("temp", a), ("time", b),
                  ("mix", ab)):
    SS = 8 * gap ** 2 / 4
    print(f"{name:4} diff {gap:.2f}  SS {SS:.2f}")


CROSS = np.array([[30, 38],
                  [38, 30]])
rng = np.random.default_rng(1)
y2 = (CROSS[A, B] + rng.normal(0, 1, 8)).round(1)
t = anova(y2, {"A": A, "B": B}, "A", "B", "A:B")


def by_one(rng):
    """Change one at a time; keep what's better"""
    def m(a, b, n):
        return rng.normal(TRUE[a, b], 1, n).mean()

    base = m(0, 1, 4)
    return (int(m(1, 1, 2) > base),
            int(m(0, 0, 2) <= base))


def factorial(rng):
    """Run all 4 twice; take the best mean"""
    g = rng.normal(TRUE, 1, (2, 2, 2)).mean(axis=0)
    return divmod(int(g.argmax()), 2)


for plan in (by_one, factorial):
    rng = np.random.default_rng(0)
    ok = sum(plan(rng) == (1, 0) for _ in range(1000))
    print(f"{plan.__name__:10} {ok}")


rng = np.random.default_rng(2)
A3, B4 = np.repeat(range(3), 4), np.tile(range(4), 3)
effect = (np.array([0, 3, 4])[A3]
          + np.array([0, 1, 3, 2])[B4])
y3 = (30 + effect + rng.normal(0, 1, 12)).round(1)
t = anova(y3, {"A": A3, "B": B4}, "A", "B")


t = anova(y3, {"A": A3, "B": B4}, "A", "B", "A:B")


# the last value is missing
keep = np.arange(8) != 7
d = {"A": A[keep], "B": B[keep]}
for order in (("A", "B"), ("B", "A")):
    r = anova(y[keep], d, *order, "A:B", show=False)
    print(*order, end=" ")
    for k in (*order, "A:B"):
        print(f" {k} {r[k][0]:.2f}", end="")
    print()
