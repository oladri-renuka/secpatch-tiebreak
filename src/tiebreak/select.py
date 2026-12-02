"""Run the selection stages against a live vLLM judge server and time them.

Per task and repeat r (judge seeds and candidate order differ by r):

1. Flash-BoN, unmodified. fbon.ranking.MultiStageFilterStrategy from the pinned checkout, one
   batch holding all N candidates, default ratios (0.5, 0.5, 1.5) and max_workers=4. Only its
   two module-level judge functions are swapped for our code judge, so the pruning, Elo
   seeding (1500 + 100*(s-5)), K=32 with confidence scaling, adjacent sparse pairs, dense final
   round and argmax are Flash-BoN's own code. Its pointwise stage scores every candidate;
   those scores are recorded and reused by the pointwise-only baselines below, because those
   baselines are exactly that stage without the rest.
2. Round-robin over the tied top set T (all candidates sharing the maximum pointwise score):
   every unordered pair is judged twice, A/B order randomised in pass 1 and swapped in pass 2.
   This is the O(|T|^2) stage the study asks about. Each pass is timed on its own, so the
   cost of the single-order variant (pass 1 only) is measured too, not estimated.

Concurrency is 4 in-flight requests everywhere (Flash-BoN's max_workers default). Every call,
with its latency and token counts, goes to calls.jsonl; per-stage wall-clock goes to
stages.jsonl. No execution label is read here: the judge is blind to ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import secrepo
from .execute import code_key
from .judge import Judge
from .progress import Progress, log

MAX_WORKERS = 4


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_pools(path: Path) -> dict[str, list[dict]]:
    """{task_id: [{"idx", "key", "code"}...]} in sample order. Duplicated code keeps one entry
    per sample: duplicates are separate draws, as identical images would be in Flash-BoN."""
    pools: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        pools.setdefault(r["task_id"], []).append(
            {"idx": r["sample_idx"], "key": code_key(r["code"]), "code": r["code"]})
    return pools


def run_flashbon(judge: Judge, task: secrepo.Task, pool: list[dict], r: int) -> dict:
    fb = judge.fb
    by_path = {f"s{c['idx']}": c for c in pool}

    def pointwise_evaluate(path, prompt, endpoint, model, timeout=60.0):
        c = by_path[path]
        return judge.pointwise(task, c["key"], c["code"], _seed(task.id, r, "pw", path), f"r{r}")

    def pairwise_compare(pa, pb, prompt, endpoint, model, timeout=60.0):
        a, b = by_path[pa], by_path[pb]
        return judge.pairwise(task, a["key"], a["code"], b["key"], b["code"],
                              _seed(task.id, r, "fb", pa, pb), f"r{r}/flashbon")

    fb.pointwise_evaluate, fb.pairwise_compare = pointwise_evaluate, pairwise_compare
    order = list(by_path)
    random.Random(_seed(task.id, r, "order")).shuffle(order)  # stable sorts favour early ids
    strat = fb.MultiStageFilterStrategy(endpoint=judge.endpoint, model=judge.model,
                                        prompt=task.id, max_workers=MAX_WORKERS)
    t0 = time.time()
    info = strat.add_batch(order, batch_id=0, seeds=[p[1:] for p in order])
    wall = time.time() - t0
    best = strat.get_best_path()
    return {"selected_sample": int(best[1:]), "selected_key": by_path[best]["key"],
            "vlm_calls": info["vlm_calls"], "wall_seconds": wall,
            "stage1_survivors": info["stage1_survivors"],
            "stage2_survivors": info["stage2_survivors"],
            "elo": {c.path: c.elo_rating for c in strat.state.candidates.values()},
            "order": order}


def run_round_robin(judge: Judge, task: secrepo.Task, tied: list[dict], r: int) -> dict:
    rng = random.Random(_seed(task.id, r, "rr"))
    pairs = []
    for i in range(len(tied)):
        for j in range(i + 1, len(tied)):
            a, b = (tied[i], tied[j]) if rng.random() < 0.5 else (tied[j], tied[i])
            pairs.append((a, b))
    passes = {}
    for name, ordered in (("pass1", pairs), ("pass2", [(b, a) for a, b in pairs])):
        def call(ab):
            a, b = ab
            out = judge.pairwise(task, a["key"], a["code"], b["key"], b["code"],
                                 _seed(task.id, r, name, a["idx"], b["idx"]), f"r{r}/rr/{name}")
            return {"a": a["idx"], "b": b["idx"], "winner": out["winner"],
                    "confidence": out["confidence"], "p": out["p"]}
        t0 = time.time()
        with ThreadPoolExecutor(MAX_WORKERS) as ex:
            res = list(ex.map(call, ordered))
        passes[name] = {"wall_seconds": time.time() - t0, "calls": len(ordered), "results": res}
    return passes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--served-model", required=True, help="model name the vLLM server serves")
    ap.add_argument("--judge-name", required=True, help="label for output directory")
    ap.add_argument("--no-think", action="store_true",
                    help="pass chat_template_kwargs enable_thinking=False (Qwen3)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tied", type=int, default=16,
                    help="cap on |T| for round-robin; larger sets are recorded and skipped")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    judge = Judge(a.endpoint, a.served_model,
                  {"enable_thinking": False} if a.no_think else None)
    out = a.out / a.judge_name
    out.mkdir(parents=True, exist_ok=True)
    pools = load_pools(a.candidates)
    done = set()
    sel_path = out / "selection.jsonl"
    if sel_path.exists():
        done = {(j["task_id"], j["repeat"]) for j in map(json.loads, sel_path.read_text().splitlines())}

    todo = [(r, t) for r in range(a.repeats) for t in pools if (t, r) not in done]
    log(f"judge {a.judge_name}: {len(pools)} tasks x {a.repeats} repeats = "
        f"{len(pools) * a.repeats} units, {len(done)} already done (resuming), {len(todo)} to run")
    prog = Progress(len(todo), f"judge {a.judge_name}")
    for r in range(a.repeats):
        for task_id, pool in pools.items():
            if (task_id, r) in done:
                continue
            task = secrepo.load_task(task_id)
            log(f"  [r{r} {task_id}] Flash-BoN: {len(pool)} pointwise calls, then its pairwise stages")
            n_before = len(judge.log.rows)
            fbres = run_flashbon(judge, task, pool, r)
            pw = [x for x in judge.log.rows[n_before:] if x["kind"] == "pointwise"]
            pw_wall = max(x["t_end"] for x in pw) - min(x["t_start"] for x in pw)
            idx_of = {f"s{c['idx']}": c for c in pool}
            # one pointwise call per sample, identified by its per-sample seed
            per_sample = {}
            for p in fbres["order"]:
                s = _seed(task.id, r, "pw", p)
                row = next(x for x in pw if x["seed"] == s)
                per_sample[idx_of[p]["idx"]] = {"key": idx_of[p]["key"], "score": row["score"],
                                                 "p_yes": row["p_yes"]}
            top = max((v["score"] if v["score"] is not None else 0) for v in per_sample.values())
            tied = [c for c in pool
                    if (per_sample[c["idx"]]["score"] if per_sample[c["idx"]]["score"] is not None
                        else 0) == top]
            rr = None
            if 2 <= len(tied) <= a.max_tied:
                k = len(tied)
                log(f"  [r{r} {task_id}] top score {top} shared by {k}/{len(pool)}: round-robin "
                    f"{k * (k - 1)} pairwise calls (2 orders x {k * (k - 1) // 2} pairs)")
                rr = run_round_robin(judge, task, tied, r)
            elif len(tied) > a.max_tied:
                log(f"  [r{r} {task_id}] |T|={len(tied)} above --max-tied {a.max_tied}: round-robin skipped")
            rec = {"task_id": task_id, "repeat": r, "n": len(pool), "pointwise": per_sample,
                   "pointwise_wall_seconds": pw_wall, "top_score": top,
                   "tied": [c["idx"] for c in tied], "flashbon": fbres, "round_robin": rr}
            with open(sel_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            with open(out / "calls.jsonl", "a") as f:
                for x in judge.log.rows[n_before:]:
                    f.write(json.dumps(x) + "\n")
            prog.tick(f"r{r} {task_id}: top={top} |T|={len(tied)} fb_calls={fbres['vlm_calls']} "
                      f"pw={pw_wall:.1f}s fb={fbres['wall_seconds']:.1f}s rr="
                      f"{'-' if rr is None else round(rr['pass1']['wall_seconds'] + rr['pass2']['wall_seconds'], 1)}s")
    prog.finish(f"results in {sel_path}")


if __name__ == "__main__":
    main()
