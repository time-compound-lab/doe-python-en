"""Chapter 10: Taguchi Methods: Settings That Shrug Off Variation

Run: python3 ch10.py
"""
import numpy as np
from doe import L9, anova


def coat(A, B, C, D, N, rng):
    """Coating thickness. N: viscosity, -1 to +1"""
    mean = 40 * (1, 1.25, 1.5)[A] * (1, 0.9, 0.8)[B]
    shake = (0.12, 0.04, 0.08)[C]
    return mean * (1 + shake * N) + rng.normal(0, 0.6)


rng = np.random.default_rng(0)
for N in (-1, 1):
    y = [coat(0, 0, 0, 0, N, rng) for _ in range(4)]
    print(f"viscosity {N:+}", np.round(y, 1))


rng = np.random.default_rng(3)
Y = np.array([[coat(*row, N, rng)
               for N in (-1, -1, 1, 1)]
              for row in L9]).round(1)
print(" A B C D  low visc.   high visc.")
for row, y in zip(L9, Y):
    print(row, y)


# also in doe.py
def sn_target(y):
    """Nominal-the-best S/N ratio"""
    ratio = y.mean() ** 2 / y.var(ddof=1)
    return 10 * np.log10(ratio)


def sensitivity(y):
    return 10 * np.log10(y.mean() ** 2)


SN = np.array([sn_target(y) for y in Y])
SE = np.array([sensitivity(y) for y in Y])


def effects(v):
    """Mean for each level of each factor"""
    for k, col in zip("ABCD", L9.T):
        m = [v[col == i].mean() for i in range(3)]
        print(k, "  ".join(f"{x:5.1f}" for x in m))


print("S/N ratio (larger is steadier)")
effects(SN)
print("sensitivity (larger is thicker)")
effects(SE)


base = SE.mean()
part = {k: [SE[col == i].mean() - base
            for i in range(3)]
        for k, col in zip("ABCD", L9.T)}
print("      B0    B1    B2")
for a in range(3):
    row = [10 ** ((base + part["A"][a] + part["B"][b]
                   + part["C"][1]) / 20)
           for b in range(3)]
    print(f"A{a}", " ".join(f"{x:5.1f}" for x in row))


def confirm(cond, rng, n=20):
    y = np.array([coat(*cond, rng.uniform(-1, 1), rng)
                  for _ in range(n)])
    return y.mean(), y.std(ddof=1), y.min(), y.max()


rng = np.random.default_rng(5)
for name, cond in (("current setting", (0, 0, 0, 0)),
                   ("thickness only", (1, 0, 0, 0)),
                   ("two-step", (1, 0, 1, 0))):
    m, s, lo, hi = confirm(cond, rng)
    print(name)
    print(f"  mean {m:.1f}  std {s:.1f}"
          f"  {lo:.1f} to {hi:.1f}")


def picks_c1(levels, rng):
    v = np.array([sn_target(np.array(
        [coat(*row, N, rng) for N in levels(rng)]))
        for row in L9])
    m = [v[L9[:, 2] == i].mean() for i in range(3)]
    return int(np.argmax(m)) == 1


plans = {
    "fixed at both ends": lambda r: (-1, -1, 1, 1),
    "four days": lambda r: r.uniform(-1, 1, 4),
    "4 in one day": lambda r: [r.uniform(-1, 1)] * 4,
}
for name, levels in plans.items():
    rng = np.random.default_rng(0)
    ok = [picks_c1(levels, rng) for _ in range(1000)]
    print(f"{sum(ok):5}  {name}")


def sn_small(y):
    y = np.asarray(y, float)
    return -10 * np.log10((y ** 2).mean())


def sn_large(y):
    y = np.asarray(y, float)
    return -10 * np.log10((1 / y ** 2).mean())


print(f"smaller  {sn_small([2, 3, 2, 3]):.1f}"
      f"  {sn_small([4, 5, 4, 5]):.1f}")
print(f"larger   {sn_large([38, 40, 39, 41]):.1f}"
      f"  {sn_large([30, 50, 32, 46]):.1f}")
