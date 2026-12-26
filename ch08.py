"""Chapter 8: Letting the Machine Search for the Assignment

Run: python3 ch08.py
"""
import numpy as np
from doe import L8, L16, anova, hidden


# also in doe.py
def assign(names, *pairs, table=L8):
    """Search for an assignment. pairs: like "A:B"

    Returns (number hidden, factor -> column).
    """
    want = [p.split(":") for p in pairs]
    best = [10 ** 9, None]

    def go(cols):
        known = [cols[p] ^ cols[q] for p, q in want
                 if p in cols and q in cols]
        keep = [*cols.values(), *known]
        if len(set(keep)) < len(keep):
            # columns overlap
            return
        bad = sum(len(hidden(cols, c)) for c in keep)
        bad -= len(known)
        if bad >= best[0]:
            return                      # can't win
        if len(cols) == len(names):
            best[:] = bad, cols
            return
        k = len(cols)
        free = range(1, table.shape[1] + 1)
        for c in [k + 1] if k < 2 else free:
            go({**cols, names[k]: c})

    go({})
    return tuple(best)


print(assign("ABCD", "A:B"))


print(assign("ABCD", "A:B", "C:D"))
print(assign("ABCD", "A:B", "A:C"))
bad, cols = assign("ABCDE", "A:B")
print("hidden", bad, "columns", *cols.values())


bad, cols = assign("ABCDEF", "A:B", "C:D", table=L16)
print("hidden", bad, "columns", *cols.values())


from itertools import combinations

every = [f"{p}:{q}"
         for p, q in combinations("ABCDE", 2)]
bad, five = assign("ABCDE", *every, table=L16)
print("hidden", bad, "columns", *five.values())
used = [*five.values(),
        *(five[p[0]] ^ five[p[2]] for p in every)]
print(*sorted(used))


for table, most in ((L8, 5), (L16, 9)):
    print(f"L{len(table)}")
    for k in range(3, most + 1):
        names = "ABCDEFGHI"[:k]
        pairs = [f"{p}:{q}"
                 for p, q in combinations(names, 2)]
        clear, _ = assign(names, table=table)
        full = assign(names, *pairs, table=table)[1]
        print(f"{k} factors hidden {clear:2}"
              " all pairs:", "yes" if full else "no")


RUNS = """
00000 28.00  11110 126.50
10111 126.50  01111 45.00
10001 35.00  11000 28.25
10010 85.00  01001 8.00
11011 36.50  00011 33.00
11101 28.50  00101 33.50
01100 36.00  10100 84.00
01010 45.00  00110 106.00
""".split()
got = dict(zip(RUNS[::2], map(float, RUNS[1::2])))

rows = L16[:, [c - 1 for c in five.values()]]
inch = np.array([got["".join(map(str, r))]
                 for r in rows])
SS = anova(np.log(inch), dict(zip("ABCDE", rows.T)),
          *"ABCDE", *every, show=False)
for k in sorted(every + list("ABCDE"),
                key=lambda k: -SS[k][0])[:8]:
    print(f"{k:4}{SS[k][0]:.3f}")


TRUE = np.array([[30, 38], [40, 36]])


def peel(rows, rng):
    A, B, C, D = rows.T
    y = TRUE[A, B] + 3 * D
    return y + rng.normal(0, 1, len(rows))


def gap(on, y):
    return y[on == 1].mean() - y[on == 0].mean()


rng = np.random.default_rng(11)
first = L8[:, :4]
second = 1 - first                      # mirror image
y1, y2 = peel(first, rng), peel(second, rng)


print("    1st    2nd   average half diff")
for k, name in enumerate("ABCD"):
    g1 = gap(first[:, k], y1)
    g2 = gap(second[:, k], y2)
    mid, half = (g1 + g2) / 2, (g1 - g2) / 2
    print(f"{name}{g1:7.1f}"
          f"{g2:7.1f}{mid:9.1f}"
          f"{half:10.1f}")


both = np.vstack([first, second])
d = dict(zip("ABCD", both.T))
d["R"] = np.repeat([0, 1], 8)
t = anova(np.concatenate([y1, y2]), d,
          "R", *"ABCD", "A:B", "A:D", "B:D")


# also in doe.py
def sheet(cols, levels, table=L8, repeat=1, seed=0,
          excel=False):
    """Run order and settings. levels: two values"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(
        np.repeat(range(len(table)), repeat))
    rows = [["run", "row", *cols]]
    for i, r in enumerate(order, 1):
        rows.append([str(i), str(r + 1)] + [
            str(levels[k][table[r, c - 1]])
            for k, c in cols.items()])
    # pad every column to its longest entry
    wide = [max(map(len, c)) for c in zip(*rows)]
    for row in rows:
        line = [x.ljust(w) for x, w in zip(row, wide)]
        print("\t".join(row) if excel
              else " ".join(line).rstrip())


sheet({"temp": 1, "time": 2, "press": 4, "primer": 7},
      {"temp": ("120°C", "140°C"),
       "time": ("10 min", "20 min"),
       "press": ("0.2", "0.4"),
       "primer": ("no", "yes")},
      seed=1)
