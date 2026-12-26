"""Answers to the exercises of Chapter 1 (Appendix A)

Run: python3 answers/ans01.py
This runs the code of Chapter 1 (ch01.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch01.py").read_text(encoding="utf-8"))

rng = np.random.default_rng(0)
hit = sum(any(p_value(0) < 0.05 for _ in range(5))
          for _ in range(1000))
print(hit, "times")


rng = np.random.default_rng(0)
line = 0.05 / 20
hit = sum(any(p_value(0) < line for _ in range(20))
          for _ in range(1000))
print(hit, "times")
