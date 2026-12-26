"""Answers to the exercises of Chapter 9 (Appendix A)

Run: python3 answers/ans09.py
This runs the code of Chapter 9 (ch09.py) silently, then goes on from there.
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch09.py").read_text(encoding="utf-8"))

for j, v in leak(L18, 7, 8).items():
    print(f"  column {j} {v:.3f}")


AB = AB / 2
for j, v in false_alarm(L18, 2, 3, 1).items():
    print(f"  column {j} {v:4.0%}")


best = {}
for k, v in d18.items():
    m = [y[v == i].mean() for i in range(v.max() + 1)]
    best[k] = int(np.argmax(m))
guess, _ = predict(y, d18, best, repeat=4)
real = 30 + sum(GAIN[k][best[k]] for k in GAIN)
print("chosen levels", *best.values())
print(f"predicted {guess:.1f}  true {real}")
