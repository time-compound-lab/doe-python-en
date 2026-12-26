"""Answers to the exercises of Chapter 12 (Appendix A)

Run: python3 answers/ans12.py
This runs the code of Chapter 12 (ch12.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch12.py").read_text(encoding="utf-8"))

u = np.array([-1, -1, 1, 1, -r, r, 0, 0] + [0] * 5)
v = np.array([-1, 1, -1, 1, 0, 0, -r, r] + [0] * 5)


def real(u, v):
    return 140 + 10 * u, 20 + 6 * v


rng = np.random.default_rng(0)
place, inside = [], 0
for _ in range(1000):
    y = np.array([measure(*real(a, c))
                  for a, c in zip(u, v)])
    point, bend = summit(
        np.linalg.lstsq(surface(u, v), y)[0])
    if bend.max() < 0:
        place.append(real(*point))
        inside += np.hypot(*point) <= r
lo, hi = np.percentile(place, (5, 95), axis=0)
print("came out as summit", len(place))
print("inside the region", inside)
print(f"temperature {lo[0]:.0f} to {hi[0]:.0f}°C")
print(f"time {lo[1]:.0f} to {hi[1]:.0f} min")


u, v = (P - 42) / 38, (H - 6) / 4
X = surface(u, v)
b, SS, *_ = np.linalg.lstsq(X, uneven)
center = uneven[(u == 0) & (v == 0)]
print("center runs", center)
print(f"their std {center.std(ddof=1):.2f}")
sd = (SS[0] / (11 - 6)) ** 0.5
print(f"left by surface {sd:.2f}")
