"""Chapter 6: Orthogonal Arrays Are Made of "Same or Different"

Run: python3 ch06.py
"""
import numpy as np
from itertools import combinations
from scipy import stats

a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
b = np.array([0, 0, 1, 1, 0, 0, 1, 1])
c = np.array([0, 1, 0, 1, 0, 1, 0, 1])
print("a and b differ", a ^ b)
print("a and c differ", a ^ c)
print("b and c differ", b ^ c)
print("odd count of 1", a ^ b ^ c)


# also in doe.py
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
print(L8)
print("L16:", *L16.shape)


def balanced(table):
    """Does every pair of columns balance?"""
    for a, b in combinations(table.T, 2):
        count = np.bincount(2 * a + b, minlength=4)
        if len(set(count)) > 1:
            return False
    return True


print(balanced(L4), balanced(L8), balanced(L16))


rng = np.random.default_rng(0)
y = rng.normal(0, 1, (10000, 8))
# one run minus one run
one = y[:, 1] - y[:, 0]
col = L8[:, 0] == 1
eight = y[:, col].mean(1) - y[:, ~col].mean(1)
print(f"{one.std():.2f}  one at a time")
print(f"{eight.std():.2f}  orthogonal array")


from doe import anova

EFFECT = {"A": 4, "B": 0, "C": 2, "D": 3, "E": 0}
cols = {"A": 1, "B": 2, "C": 4, "D": 7, "E": 6}
d = {k: L8[:, c - 1] for k, c in cols.items()}
rng = np.random.default_rng(27)
y = 32 + sum(EFFECT[k] * d[k] for k in d)
y = (y + rng.normal(0, 1, 8)).round(1)
print(y.reshape(2, 4))
t = anova(y, d, *"ABCDE")


SS = {}
for j in range(1, 8):
    on = L8[:, j - 1] == 1
    SS[j] = (y[on].sum() - y[~on].sum()) ** 2 / 8
name = {c: k for k, c in cols.items()}
for j, v in SS.items():
    print(f"column {j} {name.get(j, '-')} {v:7.2f}")
print(f"total {sum(SS.values()):13.2f}")


for dfe in (1, 2, 3, 5, 10, 20):
    print(f"error df {dfe:2}"
          f" 5% line {stats.f.ppf(.95, 1, dfe):6.1f}")


t = anova(y, d, "A", "C", "D")


def pooled(y, keep, rng):
    """Keep the largest; is any one significant?

    (against pooled error, against separate error)
    """
    SS = sorted((y[L8[:, j] == 1].sum()
                 - y[L8[:, j] == 0].sum()) ** 2 / 8
                for j in range(7))
    dfe = 7 - keep
    other = (rng.normal(0, 1, dfe) ** 2).sum()
    F = np.array([SS[-1] / (sum(SS[:dfe]) / dfe),
                   SS[-1] / (other / dfe)])
    return stats.f.sf(F, 1, dfe) < 0.05


rng = np.random.default_rng(0)
Y = rng.normal(0, 1, (2000, 8))
print("        pooled  separate")
for keep in (1, 2, 3):
    r = np.mean([pooled(y, keep, rng) for y in Y], 0)
    print(f"top {keep}{r[0]:9.0%}{r[1]:10.0%}")
