"""Answers to the exercises of Chapter 3 (Appendix A)

Run: python3 answers/ans03.py
This runs the code of Chapter 3 (ch03.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch03.py").read_text(encoding="utf-8"))

print(need(3 / 2), need(3 / 1.5))


print(need(1, goal=0.9))


for n in (3, 5, 10):
    every, hit, _ = when_significant(n, diff=2)
    print(f"n = {n:2}  signif. {hit:.2f}"
          f"  ratio {hit / 2:.2f}")
