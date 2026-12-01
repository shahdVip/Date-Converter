"""Trains both models (under a minute on a CPU) and saves them in checkpoints/."""
import time

import core

start = time.time()


def show(name, step, steps, loss):
    if step in (1, 100, 500, steps):
        print(f"  {name:9s} step {step:4d}  loss per token {loss:.4f}", flush=True)


results = core.train_all(progress=show)
for name in ("basic", "attention"):
    print(f"{name:9s} exact-match accuracy on {results['settings']['test_dates']} unseen dates: "
          f"{results[name]['accuracy']:.3f}")
print(f"Saved to checkpoints/ in {time.time() - start:.0f} s")
