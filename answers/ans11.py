"""Answers to the exercises of Chapter 11 (Appendix A)

Run: python3 answers/ans11.py
This runs the code of Chapter 11 (ch11.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch11.py").read_text(encoding="utf-8"))

def plus(A, B, C, z):
    z = np.asarray(z)
    mean = 40 + 6 * B
    return mean + 3 * (1, 0.5)[C] * (1, 1.2)[A] * z


print(recommend(plus, sn))


t = anova(Y.ravel(), d, *"ABCDN",
          "A:N", "B:N", "C:N", "D:N")


s = np.log(Y.std(axis=1, ddof=1))
eta = np.array([sn(y) for y in Y])
for k, col in zip("ABCD", L9.T):
    a = [eta[col == i].mean() for i in range(3)]
    b = [s[col == i].mean() for i in range(3)]
    print(k, *(f"{x:4.1f}" for x in a), "|",
          *(f"{x:4.2f}" for x in b))
