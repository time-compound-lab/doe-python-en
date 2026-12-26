"""Answers to the exercises of Chapter 13 (Appendix A)

Run: python3 answers/ans13.py
This runs the code of Chapter 13 (ch13.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch13.py").read_text(encoding="utf-8"))

def sixteen(f):
    X = 2 * L16[:, [c - 1 for c in COLS]] - 1.0
    y = np.array([f.run(x) for x in X])
    return np.where(X.T @ y > 0, 1.0, -1.0)


contest(Factory, [by_design, sixteen])


good = COLS
COLS = [1, 2, 3, 4, 5, 6]
contest(Factory, [by_design])
COLS = good


MORE = [(-1, 0), (1, 0), (0, -1), (0, 1)]
contest(Factory, [by_design])
