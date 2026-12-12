"""Regenerate every figure in src/figures/plots.py from the current (cleaned) results.
Headless: matplotlib Agg, saves PNG+PDF via style.savefig."""
import sys, re, inspect
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.figures import plots, style as S

pat = re.compile(r"^[a-e]\d")
fns = [(n, f) for n, f in inspect.getmembers(plots, inspect.isfunction)
       if pat.match(n) and f.__module__ == plots.__name__]
ok = skip = 0
for name, fn in sorted(fns):
    try:
        fig = fn()
        if fig is None:
            print(f"skip {name} (no data)"); skip += 1; continue
        S.savefig(fig, name); plt.close(fig); ok += 1
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}"); skip += 1
print(f"\n=== done: {ok} figures saved, {skip} skipped ===")
