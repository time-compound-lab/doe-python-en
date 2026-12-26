"""Answers to the exercises of Chapter 8 (Appendix A)

Run: python3 answers/ans08.py
This runs the code of Chapter 8 (ch08.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch08.py").read_text(encoding="utf-8"))

bad, c = assign("ABCDEFG", "A:B", "A:C", table=L16)
print("hidden", bad, "in", *c.values())


print([hidden(c, j) for j in c.values()])
print(hidden(c, c["A"] ^ c["B"]))
print(hidden(c, c["A"] ^ c["C"]))
