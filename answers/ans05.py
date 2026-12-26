"""Answers to the exercises of Chapter 5 (Appendix A)

Run: python3 answers/ans05.py
This runs the code of Chapter 5 (ch05.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch05.py").read_text(encoding="utf-8"))

rng = np.random.default_rng(0)
order = np.array(list("ABABABABABAB"))
hit = sum(drifting(order, rng) for _ in range(1000))
print(f"{hit / 10:.1f}%")


spread = (15.44 * 2 / 12) ** 0.5
half = stats.t.ppf(0.975, 12) * spread
print(f"{5.62 - half:.1f} to {5.62 + half:.1f}")
