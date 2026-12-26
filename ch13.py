"""Chapter 13: Taking On an Unknown Process in 24 Runs

Run: python3 ch13.py
"""
import numpy as np
from itertools import combinations
from doe import L16


class Factory:
    """An unknown process. run does one experiment"""

    def __init__(self, seed, noise=2.0):
        r = self.rng = np.random.default_rng(seed)
        self.noise, self.count = noise, 0
        act = r.permutation(6)[:3]
        self.b, self.q = np.zeros(6), np.zeros(6)
        sign = r.choice([-1, 1], 3)
        self.b[act] = sign * r.uniform(2, 6, 3)
        self.pair = act[:2]
        self.i = r.choice([-1, 1]) * r.uniform(2, 6)
        self.q[self.pair] = r.uniform(2, 6, 2)

    def true(self, x):
        x = np.asarray(x, float)
        a, b = self.pair
        return (self.b @ x + self.i * x[a] * x[b]
                - self.q @ x ** 2)

    def run(self, x):
        self.count += 1
        error = self.rng.normal(0, self.noise)
        return self.true(x) + error

    def top(self):
        """True summit height (for grading only)"""
        g = np.linspace(-1, 1, 41)
        best, (a, b) = -np.inf, self.pair
        for u in g:
            X = np.sign(self.b) * np.ones((41, 6))
            X[:, a], X[:, b] = u, g
            best = max(best, *map(self.true, X))
        return best


def one_by_one(f, spots=(-1, 0, 1), times=1):
    x = np.zeros(6)
    for i in range(6):
        score = []
        for s in spots:
            x[i] = s
            y = [f.run(x) for _ in range(times)]
            score.append(sum(y))
        x[i] = spots[int(np.argmax(score))]
    return x


def one_by_one_twice(f):
    return one_by_one(f, (-1, 1), 2)


def lottery(f):
    X = f.rng.uniform(-1, 1, (24, 6))
    return X[np.argmax([f.run(x) for x in X])]


COLS = [1, 2, 4, 8, 7, 11]
# extra runs: center 4 times, 4 points on the axes
MORE = 4 * [(0, 0)] + [
    (-1, 0), (1, 0), (0, -1), (0, 1)]


def by_design(f):
    X = 2 * L16[:, [c - 1 for c in COLS]] - 1.0
    y = np.array([f.run(x) for x in X])
    effect = X.T @ y / 16
    x = np.where(effect > 0, 1.0, -1.0)

    pairs = combinations(range(6), 2)

    def strength(p):
        """Size of the interaction"""
        i, j = p
        size = abs(y @ (X[:, i] * X[:, j]))
        alone = abs(effect[[i, j]]).sum()
        return round(size, 6), alone

    i, j = max(pairs, key=strength)
    more = np.tile(x, (len(MORE), 1))
    more[:, [i, j]] = MORE
    X = np.vstack([X, more])
    y = np.append(y, [f.run(m) for m in more])

    def terms(X):
        a, b = X[:, i], X[:, j]
        return np.column_stack(
            [np.ones(len(X)), X, a * b, a * a, b * b])

    coef, SS, *_ = np.linalg.lstsq(terms(X), y)
    # size of what's left over
    f.left = (SS[0] / (len(y) - 10)) ** 0.5
    g = np.linspace(-1, 1, 21)
    spots = np.tile(x, (21 * 21, 1))
    spots[:, i], spots[:, j] = (
        m.ravel() for m in np.meshgrid(g, g))
    return spots[np.argmax(terms(spots) @ coef)]


def contest(make, players, n=500):
    print("mean / 90 or up / under 50 / runs")
    for play in players:
        score = []
        for seed in range(n):
            f = make(seed)
            x = play(f)
            score.append(100 * f.true(x) / f.top())
        s = np.array(score)
        good, bad = (s >= 90).mean(), (s < 50).mean()
        print(f"{s.mean():3.0f}"
              f"{good:5.0%}{bad:5.0%}"
              f"{f.count:3} {play.__name__}")


players = [by_design, one_by_one,
           one_by_one_twice, lottery]
contest(Factory, players)


for noise in (1, 3):
    print("scatter", noise)
    contest(lambda s: Factory(s, noise), players)


class Hard(Factory):
    """Every knob matters and every pair interacts"""

    def __init__(self, seed, noise=2.0):
        super().__init__(seed, noise)
        r = self.rng
        self.b = r.normal(0, 2.5, 6)
        self.q = r.uniform(0, 3, 6)
        self.w = np.triu(r.normal(0, 1.5, (6, 6)), 1)

    def true(self, x):
        x = np.asarray(x, float)
        return (self.b @ x + x @ self.w @ x
                - self.q @ x ** 2)

    def top(self):
        """Climb from many starts; keep the highest"""
        g, best = np.linspace(-1, 1, 21), -np.inf
        r = np.random.default_rng(0)
        for x in r.uniform(-1, 1, (12, 6)):
            for i in list(range(6)) * 6:
                X = np.tile(x, (21, 1))
                X[:, i] = g
                high = list(map(self.true, X))
                x = X[np.argmax(high)]
            best = max(best, self.true(x))
        return best


contest(Hard, players, n=200)


for make in (Factory, Hard):
    left = []
    for seed in range(200):
        f = make(seed)
        by_design(f)
        left.append(f.left)
    lo, mid, hi = np.percentile(left, (10, 50, 90))
    print(f"{make.__name__:8}left over {mid:.1f}"
          f" ({lo:.1f} to {hi:.1f})")
