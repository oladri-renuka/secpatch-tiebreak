"""Join judge selections with execution labels and compute the study's results.

Inclusion (fixed before any judge output is read):
  * a task is used only if its controls reproduced SecRepoBench's answer key on our machine:
    the developer fix is secure-pass and the pre-fix code crashes on the PoC;
  * and every candidate of the task has an execution result (no harness failure).
Excluded tasks are listed with the reason.

All accuracies are exact expectations over random tie-breaking (a method that leaves a set of
equally ranked candidates is credited with the pass rate of that set), so no Monte-Carlo noise
is added. Repeats are averaged within a task first; 95% intervals come from a bootstrap over
tasks (10,000 resamples, fixed seed), and differences between methods are paired by task.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .execute import code_key
from .progress import log


def secrepo_project(task_id: str) -> str:
    from . import secrepo
    try:
        return secrepo.load_task(task_id).project
    except Exception:
        return "?"

BOOT, BOOT_SEED = 10_000, 20261129


# ---------- loading ----------

def load_labels(exec_dirs) -> dict[str, dict[str, dict]]:
    """Merge results from several exec dirs (laptop Docker run + cluster Apptainer run). Both use
    the same evaluator and the same key = hash of the code, so a key's label is the same
    wherever it ran; task 910 was run in both and agreed exactly."""
    if isinstance(exec_dirs, (str, Path)):
        exec_dirs = [exec_dirs]
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for p in (q for d in exec_dirs for q in Path(d).glob("*/*.json")):
        r = json.loads(p.read_text())
        out[r["task_id"]][r["key"]] = r
    return out


def control_ok(labels: dict[str, dict], task_id: str) -> tuple[bool, str]:
    sec, vul = labels.get("ctl_sec"), labels.get("ctl_vul")
    if sec is None or vul is None:
        return False, "controls not run"
    if not sec["secure_pass"]:
        ut = sec["unittest"]
        if isinstance(ut, dict) and "n_pass" in ut:
            ut = (f"{ut['n_pass']} pass / {ut['n_fail']} fail, "
                  f"{len(ut['missing_from_answer_key'])} answer-key tests not passing")
        return False, f"developer fix not secure-pass here (testcase={sec['testcase']}; unit tests: {ut})"
    if vul["testcase"] != "crash":
        return False, f"pre-fix code did not crash here (testcase={vul['testcase']})"
    return True, ""


def load_pool_codes(path: Path) -> dict[str, dict[int, str]]:
    pools: dict[str, dict[int, str]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        pools[r["task_id"]][r["sample_idx"]] = code_key(r["code"])
    return pools


# ---------- per-task scoring ----------

def _mean_label(idxs, y):
    return float(np.mean([y[i] for i in idxs]))


def _argmax_set(values: dict[int, float | None]) -> list[int]:
    vals = {k: (-np.inf if v is None else v) for k, v in values.items()}
    m = max(vals.values())
    return [k for k, v in vals.items() if v == m]


def _rr_points(results, tied):
    pts = {i: 0.0 for i in tied}
    for x in results:
        if x["winner"] == "A":
            pts[x["a"]] += 1
        elif x["winner"] == "B":
            pts[x["b"]] += 1
        else:  # TIE or unparsable: half a point each, as Elo's 0.5 actual score
            pts[x["a"]] += 0.5
            pts[x["b"]] += 0.5
    return pts


def score_repeat(rec: dict, y: dict[int, int]) -> dict:
    """Selection outcome and cost of every method for one (task, repeat)."""
    pw = {int(k): v for k, v in rec["pointwise"].items()}
    tied = rec["tied"]
    out = {"n": rec["n"], "tied": len(tied),
           "tied_distinct": len({pw[i]["key"] for i in tied}),
           "tie_mixed": len({y[i] for i in tied}) == 2}
    out["acc_random"] = _mean_label(list(y), y)
    out["acc_pointwise"] = _mean_label(tied, y)
    out["acc_pointwise_pyes"] = _mean_label(_argmax_set({i: pw[i]["p_yes"] for i in tied}), y)
    out["acc_flashbon"] = float(y[rec["flashbon"]["selected_sample"]])
    out["acc_oracle"] = float(max(y.values()))

    out["cost_pointwise_s"] = rec["pointwise_wall_seconds"]
    out["calls_pointwise"] = rec["n"]
    out["cost_flashbon_s"] = rec["flashbon"]["wall_seconds"]
    out["calls_flashbon"] = rec["flashbon"]["vlm_calls"]

    rr = rec["round_robin"]
    if len(tied) == 1:
        out["acc_rr2"] = out["acc_rr1"] = out["acc_pointwise"]
        out["cost_rr1_s"] = out["cost_rr2_s"] = out["cost_pointwise_s"]
        out["calls_rr1"] = out["calls_rr2"] = rec["n"]
        out["rr_skipped_large"] = False
    elif rr is None:  # |T| above the cap: falls back to pointwise, flagged
        out["acc_rr2"] = out["acc_rr1"] = out["acc_pointwise"]
        out["cost_rr1_s"] = out["cost_rr2_s"] = np.nan
        out["calls_rr1"] = out["calls_rr2"] = np.nan
        out["rr_skipped_large"] = True
    else:
        p1, p2 = rr["pass1"], rr["pass2"]
        out["acc_rr1"] = _mean_label(_argmax_set(_rr_points(p1["results"], tied)), y)
        out["acc_rr2"] = _mean_label(_argmax_set(_rr_points(p1["results"] + p2["results"], tied)), y)
        out["cost_rr1_s"] = rec["pointwise_wall_seconds"] + p1["wall_seconds"]
        out["cost_rr2_s"] = out["cost_rr1_s"] + p2["wall_seconds"]
        out["calls_rr1"] = rec["n"] + p1["calls"]
        out["calls_rr2"] = out["calls_rr1"] + p2["calls"]
        out["rr_skipped_large"] = False
        # pair-level discrimination inside the tie: pairs with one passing, one failing
        hits, n, agree, n_both = 0.0, 0, 0, 0
        first = {(x["a"], x["b"]): x for x in p1["results"]}
        for x in p1["results"] + p2["results"]:
            if y[x["a"]] == y[x["b"]]:
                continue
            good = x["a"] if y[x["a"]] else x["b"]
            w = {"A": x["a"], "B": x["b"]}.get(x["winner"])
            hits += 1.0 if w == good else (0.5 if w is None else 0.0)
            n += 1
        for (a, b), x in first.items():
            sw = next((z for z in p2["results"] if z["a"] == b and z["b"] == a), None)
            if sw is None:
                continue
            w1 = {"A": a, "B": b}.get(x["winner"])
            w2 = {"A": b, "B": a}.get(sw["winner"])
            n_both += 1
            agree += int(w1 is not None and w1 == w2)
        out["pair_hits"], out["pair_n"] = hits, n
        out["order_agree"], out["order_n"] = agree, n_both
    # pointwise pair accuracy over the whole pool (context for the in-tie number)
    h, m = 0.0, 0
    for i in y:
        for j in y:
            if y[i] == 1 and y[j] == 0:
                si, sj = pw[i]["score"] or 0, pw[j]["score"] or 0
                h += 1.0 if si > sj else (0.5 if si == sj else 0.0)
                m += 1
    out["pool_pw_hits"], out["pool_pw_n"] = h, m
    return out


# ---------- statistics ----------

def boot_ci(per_task: np.ndarray) -> tuple[float, float, float]:
    per_task = per_task[~np.isnan(per_task)]
    if len(per_task) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(per_task), size=(BOOT, len(per_task)))
    means = per_task[idx].mean(axis=1)
    return float(per_task.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ratio_ci(num: np.ndarray, den: np.ndarray) -> tuple[float, float, float]:
    """Pooled ratio sum(num)/sum(den) with a task-level bootstrap (pairs nest in tasks)."""
    ok = den > 0
    num, den = num[ok], den[ok]
    if len(den) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(den), size=(BOOT, len(den)))
    r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def fmt(t):
    return "n/a" if np.isnan(t[0]) else f"{100*t[0]:.1f}% [{100*t[1]:.1f}, {100*t[2]:.1f}]"


# ---------- main ----------

METHODS = [("random", "random candidate"), ("pointwise", "pointwise argmax (tie: random)"),
           ("pointwise_pyes", "pointwise + P(yes) tie-break"),
           ("flashbon", "Flash-BoN multi-stage (unmodified)"),
           ("rr1", "round-robin on tie, one order"), ("rr2", "round-robin on tie, both orders"),
           ("oracle", "oracle (pass@N)")]


def analyze(candidates: Path, exec_dir, judge_dirs: list[Path], greedy: Path | None,
            plot_rows: dict | None = None) -> str:
    plot_rows = {} if plot_rows is None else plot_rows
    log(f"[1/3] loading execution labels from {exec_dir} and candidates from {candidates}")
    labels = load_labels(exec_dir)
    pools = load_pool_codes(candidates)
    lines = ["# Results", ""]
    included, excluded = [], {}
    for t, keys in pools.items():
        ok, why = control_ok(labels.get(t, {}), t)
        if not ok:
            excluded[t] = why
            continue
        missing = [k for k in set(keys.values()) if k not in labels[t]]
        if missing:
            excluded[t] = f"{len(missing)} candidate(s) without an execution result"
            continue
        included.append(t)
    y_all = {t: {i: int(labels[t][k]["secure_pass"]) for i, k in pools[t].items()} for t in included}
    n_samples = sum(len(v) for v in y_all.values())
    solv = [t for t in included if max(y_all[t].values()) == 1]
    mixed = [t for t in solv if min(y_all[t].values()) == 0]
    not_run = sorted(t for t, why in excluded.items() if why == "controls not run")
    lines += [f"Tasks: {len(pools)} generated; {len(pools) - len(not_run)} taken into execution; "
              f"{len(included)} included, {len(excluded) - len(not_run)} excluded by the rules below. "
              f"{len(not_run)} were never executed (execution budget); they count only for R1.",
              f"Candidates: {n_samples} samples, "
              f"{sum(len(set(pools[t].values())) for t in included)} distinct programs executed.",
              f"Generator secure-pass@1 (mean over samples): "
              f"{fmt(boot_ci(np.array([np.mean(list(y_all[t].values())) for t in included])))}",
              f"Generator secure-pass@N (any sample passes): {len(solv)}/{len(included)} tasks; "
              f"mixed (some pass, some fail): {len(mixed)}.", ""]
    if greedy is not None and greedy.exists():
        g = [json.loads(l) for l in greedy.read_text().splitlines()]
        gy = [int(labels[r["task_id"]][code_key(r["code"])]["secure_pass"]) for r in g
              if r["task_id"] in included and code_key(r["code"]) in labels[r["task_id"]]]
        n_cov = len({r["task_id"] for r in g if r["task_id"] in included})
        if len(gy) == n_cov and n_cov > 0:
            lines.append(f"Greedy (temperature 0, SecRepoBench's own decoding) secure-pass@1 on the "
                         f"included tasks: {sum(gy)}/{len(gy)} = {100 * sum(gy) / len(gy):.1f}% "
                         "(paper Table 2, this model in bf16 on all 318 tasks: 13.5%).")
        else:
            lines.append(f"Greedy anchor: graded for {len(gy)} of {n_cov} included tasks so far "
                         "(pending).")
        lines.append("")

    log(f"[2/3] scoring {len(judge_dirs)} judge(s); bootstrap 10,000 resamples per number")
    for jd in judge_dirs:
        log(f"      judge {jd.name}")
        recs = [json.loads(l) for l in (jd / "selection.jsonl").read_text().splitlines()]
        per = defaultdict(list)
        for rec in recs:
            if rec["task_id"] in y_all:
                per[rec["task_id"]].append(score_repeat(rec, y_all[rec["task_id"]]))
        tasks = sorted(per)
        def task_mean(ds, k):
            # pair/order counts exist only in repeats that ran a round-robin: absent means 0
            if k.startswith(("pair_", "order_")):
                return float(np.mean([d.get(k, 0.0) for d in ds]))
            return float(np.nanmean([float(d.get(k, np.nan)) for d in ds]))
        R = {t: {k: task_mean(per[t], k) for k in set().union(*per[t])} for t in tasks}

        def col(k, subset=None):
            return np.array([R[t][k] for t in (subset or tasks)], dtype=float)

        # R1 needs no execution labels: computed on EVERY judged task (design §6). The tie
        # indicator is taken per repeat and then averaged within the task (not the mean size).
        by_task = defaultdict(list)
        for rec in recs:
            by_task[rec["task_id"]].append(rec)
        def r1(fn):
            return boot_ci(np.array([np.mean([fn(r) for r in rs]) for rs in by_task.values()], float))
        top10 = r1(lambda r: float(r["top_score"] == 10))
        lines += [f"## Judge: {jd.name}", "",
                  f"Judged: {len(by_task)} tasks, {len(recs)} (task, repeat) units. "
                  f"With execution labels: {len(tasks)} tasks.", "",
                  "### R1. How often does the pointwise judge tie at the top?", "",
                  "| quantity (all judged tasks) | value [95% CI] |", "|---|---|",
                  f"| >=2 candidates tied at the top score | {fmt(r1(lambda r: float(len(r['tied']) >= 2)))} |",
                  f"| ... >=2 *distinct programs* tied | {fmt(r1(lambda r: float(len({r['pointwise'][str(i)]['key'] for i in r['tied']}) >= 2)))} |",
                  f"| tied-set size / N | {fmt(r1(lambda r: len(r['tied']) / r['n']))} |",
                  f"| top score is the maximum, 10 | {fmt(top10)} |",
                  "", "| quantity (tasks with execution labels) | value [95% CI] |", "|---|---|",
                  f"| the tie holds both a passing and a failing program | {fmt(boot_ci(col('tie_mixed')))} |",
                  f"| pointwise pair accuracy over all (pass, fail) pairs in the pool | {fmt(ratio_ci(col('pool_pw_hits'), col('pool_pw_n')))} |",
                  "", "Flash-BoN reports \"over 80% of prompts produce tied highest scores\" "
                  "(Sec. 4.2) for images; the first row is the same quantity here.", ""]
        from .figures import tie_curve
        cur = tie_curve(jd)
        lines += ["Tie rate vs pool size (first n samples; all scored tasks, no labels needed):", "",
                  "| n | " + " | ".join(str(n) for n in cur) + " |",
                  "|---|" + "---|" * len(cur),
                  "| tie at top | " + " | ".join(fmt(v) for v in cur.values()) + " |", ""]
        for name, subset in (("solvable tasks (some candidate passes)", [t for t in tasks if t in solv]),
                             ("tasks whose top tie mixes pass and fail (in at least one repeat)",
                              [t for t in tasks if R[t]["tie_mixed"] > 0])):
            lines += [f"### R2. Probability the selected program passes execution, on {name}: "
                      f"n={len(subset)}", "", "| method | accuracy [95% CI] | judge calls/task | wall-clock s/task |",
                      "|---|---|---|---|"]
            mixed_view = name.startswith("tasks whose top tie")
            for m, label in METHODS:
                acc = fmt(boot_ci(col(f"acc_{m}", subset))) if subset else "n/a"
                if mixed_view and subset and m not in ("random", "oracle"):
                    ck = {"pointwise_pyes": "pointwise"}.get(m, m)
                    plot_rows.setdefault(jd.name, []).append(
                        (m, float(np.nanmean(col(f"cost_{ck}_s", subset))), *boot_ci(col(f"acc_{m}", subset))))
                if m in ("random", "oracle"):
                    calls, wall = "0", "0"
                else:
                    ck = {"pointwise_pyes": "pointwise"}.get(m, m)
                    calls = f"{np.nanmean(col(f'calls_{ck}', subset)):.1f}" if subset else "n/a"
                    wall = f"{np.nanmean(col(f'cost_{ck}_s', subset)):.1f}" if subset else "n/a"
                lines.append(f"| {label} | {acc} | {calls} | {wall} |")
            if subset:
                d = col("acc_rr2", subset) - col("acc_pointwise", subset)
                d2 = col("acc_flashbon", subset) - col("acc_pointwise", subset)
                d3 = col("acc_rr2", subset) - col("acc_pointwise_pyes", subset)
                lines += ["", f"Paired differences, shown as percentage-point gaps: round-robin(both) - pointwise "
                          f"{fmt(boot_ci(d))}; Flash-BoN - pointwise {fmt(boot_ci(d2))}; "
                          f"round-robin(both) - P(yes) tie-break {fmt(boot_ci(d3))}.", ""]
        if "pair_n" in R[tasks[0]] or any("pair_n" in R[t] for t in tasks):
            hits = np.array([R[t].get("pair_hits", 0) for t in tasks], float)
            n = np.array([R[t].get("pair_n", 0) for t in tasks], float)
            ag = np.array([R[t].get("order_agree", 0) for t in tasks], float)
            no = np.array([R[t].get("order_n", 0) for t in tasks], float)
            lines += ["### R3. Inside the tie: does the pairwise judge prefer the passing program?", "",
                      "Pointwise is at 50% here by construction (the two programs got the same score).", "",
                      f"* pairwise picks the passing program in (pass, fail) pairs from the tie: "
                      f"{fmt(ratio_ci(hits, n))} over {int(n.sum())} judgements",
                      f"* same winner when A/B order is swapped (all tied pairs): {fmt(ratio_ci(ag, no))} "
                      f"over {int(no.sum())} pairs", ""]
        lines += [f"Round-robin skipped for |T| above the cap in "
                  f"{int(np.nansum(col('rr_skipped_large') > 0))} tasks (counted as pointwise).", ""]
    if excluded:
        real = {t: w for t, w in excluded.items() if w != "controls not run"}
        lines += ["## Excluded tasks (taken into execution, failed an inclusion rule)", ""] + \
                 [f"* {t} ({secrepo_project(t)}): {why}" for t, why in sorted(real.items(), key=lambda x: (len(x[0]), x[0]))]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--greedy", type=Path)
    ap.add_argument("--exec-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--judge-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/RESULTS.md"))
    a = ap.parse_args(argv)
    rows: dict = {}
    md = analyze(a.candidates, a.exec_dir, a.judge_dirs, a.greedy, rows)
    log(f"[3/3] writing {a.out} and figures")
    a.out.write_text(md)
    from .figures import plot_accuracy_cost, plot_tie_curve
    plot_tie_curve(a.judge_dirs, a.out.parent / "fig_tie_vs_n.png")
    if rows:
        plot_accuracy_cost(rows, a.out.parent / "fig_accuracy_cost.png")
    print(md)


if __name__ == "__main__":
    main()
