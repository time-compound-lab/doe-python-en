"""Answers to the exercises of Chapter 7 (Appendix A)

Run: python3 answers/ans07.py
This runs the code of Chapter 7 (ch07.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch07.py").read_text(encoding="utf-8"))

rng = np.random.default_rng(0)
rows = L8[:, :4]
y = [peel(*r, rng) - 6 * r[2] for r in rows]
t = report(y, {"A": 1, "B": 2, "C": 3, "D": 4})


for name, v in parts(2, (1, 2, 3, 4, 5)):
    print(f"{v:7.2f}  {name}")


free = 0
for cols in permutations(range(1, 8), 5):
    c = dict(zip("ABCDE", cols))
    free += not any(hidden(c, j) for j in cols)
print(free, "assignments")
