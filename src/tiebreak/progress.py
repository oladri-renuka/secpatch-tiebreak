"""One progress format for every long loop: `[label i/N pct | elapsed | ETA] message`.

Lines are flushed immediately: under Slurm, stdout goes to a file and is otherwise block-
buffered, which would make a running job look idle.
"""

from __future__ import annotations

import time


def _hms(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Progress:
    def __init__(self, total: int, label: str):
        self.total, self.label, self.done, self.t0 = max(total, 0), label, 0, time.time()
        log(f"{label}: starting, {self.total} to do")

    def tick(self, msg: str = "", n: int = 1):
        self.done += n
        el = time.time() - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else 0
        pct = 100 * self.done / self.total if self.total else 100
        log(f"{self.label} {self.done}/{self.total} {pct:5.1f}% | elapsed {_hms(el)} | "
            f"ETA {_hms(eta)} | {msg}")

    def finish(self, msg: str = ""):
        log(f"{self.label}: done {self.done}/{self.total} in {_hms(time.time() - self.t0)}. {msg}")
