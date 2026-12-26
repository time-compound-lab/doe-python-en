"""Answers to the exercises of Chapter 6 (Appendix A)

Run: python3 answers/ans06.py
This runs the code of Chapter 6 (ch06.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch06.py").read_text(encoding="utf-8"))

same = (L16[:, 0] ^ L16[:, 5] == L16[:, 6]).all()
print(1 ^ 6, same)


broken = L8.copy()
broken[0, 0] = 1
print(balanced(L8), balanced(broken))


t = anova(y + 6 * (d["A"] != d["B"]), d, *"ABCDE")
