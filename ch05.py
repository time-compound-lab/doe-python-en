"""Chapter 5: Let Chance Decide the Run Order

Run: python3 ch05.py
"""
import numpy as np
from scipy import stats
from doe import anova


def drifting(order, rng):
    """Make parts in this order. A and B are equal"""
    time = np.arange(12)
    y = 37 + 0.2 * time + rng.normal(0, 1, 12)
    a, b = y[order == "A"], y[order == "B"]
    return stats.ttest_ind(a, b).pvalue < 0.05


rng = np.random.default_rng(0)
block = np.array(list("AAAAAABBBBBB"))
fixed = lot = 0
for _ in range(1000):
    fixed += drifting(block, rng)
    mixed = rng.permutation(block)
    lot += drifting(mixed, rng)
print(f"all A, then all B  {fixed / 10:.1f}%")
print(f"random order       {lot / 10:4.1f}%")


rng = np.random.default_rng(20)
plan = [(a, b) for a in ("120°C", "140°C")
        for b in ("10 min", "20 min") for _ in "12"]
for i, k in enumerate(rng.permutation(8), 1):
    print(i, *plan[k])


rng = np.random.default_rng(7)
day = np.repeat(range(4), 3)
material = np.tile(range(3), 4)
# ups and downs from day to day
humid = np.array([0, 4, -3, 2])
# true effect of each material
effect = np.array([0, 1.5, 3])
y = (37 + humid[day] + effect[material]
     + rng.normal(0, 0.8, 12)).round(1)
print(y.reshape(4, 3))
d = {"R": day, "A": material}
print("blocks left out")
t = anova(y, d, "A")
print("blocks R in the table")
t = anova(y, d, "R", "A")


NPK = """
1 011 49.5  1 110 62.8
1 000 46.8  1 101 57.0
2 100 59.8  2 111 58.5
2 001 55.5  2 010 56.0
3 010 62.8  3 111 55.8
3 100 69.5  3 001 55.0
4 100 62.0  4 111 48.8
4 001 45.5  4 010 44.2
5 110 52.0  5 000 51.5
5 101 49.8  5 011 48.8
6 101 57.2  6 110 59.0
6 011 53.2  6 000 56.0
""".split()
yields = np.array(NPK[2::3], float)
npk = {"R": np.array(NPK[0::3], int)}
for i, name in enumerate("NPK"):
    digit = [int(x[i]) for x in NPK[1::3]]
    npk[name] = np.array(digit)

t = anova(yields, npk, "R", "N", "P", "K",
          "N:P", "N:K", "P:K")


t = anova(yields, npk, "N", "P", "K",
          "N:P", "N:K", "P:K")
for name in "NPK":
    on = npk[name] == 1
    gap = yields[on].mean() - yields[~on].mean()
    print(name, f"with - without {gap:+.2f}")


odd = npk["N"] ^ npk["P"] ^ npk["K"]
for r in range(1, 7):
    print(r, odd[npk["R"] == r])


def oven(rng):
    """Each oven run shifts its 4 parts together"""
    shift = rng.normal(0, 1, (2, 3, 1))
    return shift + rng.normal(0, 1, (2, 3, 4))


rng = np.random.default_rng(0)
piece = batch = 0
for _ in range(1000):
    y = oven(rng)
    a, b = y.reshape(2, 12)
    piece += stats.ttest_ind(a, b).pvalue < 0.05
    a, b = y.mean(axis=2)
    batch += stats.ttest_ind(a, b).pvalue < 0.05
print(f"as 24 parts      {piece / 10:.1f}%")
print(f"as 6 oven runs   {batch / 10:4.1f}%")


furnace = np.repeat(range(6), 4)
amount = np.tile([0, 0, 1, 1], 6)
d = {"R": furnace, "A": furnace % 2, "B": amount}


def bake(rng):
    """Oven shift plus part scatter. A does nothing"""
    shift = rng.normal(0, 1, 6)[furnace]
    y = 37 + amount + shift + rng.normal(0, 0.6, 24)
    return y.round(1)


y = bake(np.random.default_rng(3))
t = anova(y, d, "A", "B", "A:B")


mean = y.reshape(6, 4).mean(axis=1)
t = anova(mean, {"A": d["A"][::4]}, "A")


t = anova(y, d, "R", "B", "A:B")


rng = np.random.default_rng(0)
hit = np.zeros(4)
for _ in range(1000):
    y = bake(rng)
    one = anova(y, d, "A", "B", show=False)
    mean = y.reshape(6, 4).mean(axis=1)
    big = anova(mean, {"A": d["A"][::4]}, "A",
                show=False)
    small = anova(y, d, "R", "B", "A:B", show=False)
    p = [one["A"], big["A"], one["B"], small["B"]]
    hit += [r[4] < 0.05 for r in p]
print("significant    1 table 2 tables")
for name, h in (("A (no effect)", hit[:2]),
                ("B (works)", hit[2:])):
    print(f"{name:13}",
          *(f"{x / 1000:8.1%}" for x in h))
