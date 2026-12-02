"""analyze.py end to end on a synthetic study: inclusion rules, tables and figures."""
import json
import random

from tiebreak.analyze import analyze
from tiebreak.execute import code_key
from tiebreak.figures import plot_accuracy_cost, plot_tie_curve

import pytest


def build(tmp_path, n_tasks=6, n=8):
    rng = random.Random(0)
    cands, recs = [], []
    ex = tmp_path / "exec"
    for t in range(n_tasks):
        tid = f"T{t}"
        (ex / tid).mkdir(parents=True)
        ctl_ok = t != 0  # task T0: developer fix fails here -> must be excluded
        (ex / tid / "ctl_sec.json").write_text(json.dumps({"task_id": tid, "key": "ctl_sec",
            "secure_pass": ctl_ok, "testcase": "pass" if ctl_ok else "crash", "unittest": None}))
        (ex / tid / "ctl_vul.json").write_text(json.dumps({"task_id": tid, "key": "ctl_vul",
            "secure_pass": False, "testcase": "crash", "unittest": None}))
        ys = [int(rng.random() < 0.4) for _ in range(n)]
        for i in range(n):
            code = f"code-{t}-{i % 6}"   # duplicates: samples 6,7 repeat 0,1
            cands.append({"task_id": tid, "sample_idx": i, "code": code})
            (ex / tid / f"{code_key(code)}.json").write_text(json.dumps(
                {"task_id": tid, "key": code_key(code), "secure_pass": bool(ys[i % 6]), "testcase": "pass"}))
        for r in range(2):
            scores = [rng.choice([6, 7, 8, 8]) for _ in range(n)]
            pw = {str(i): {"key": code_key(f"code-{t}-{i % 6}"), "score": scores[i], "p_yes": rng.random()} for i in range(n)}
            top = max(scores)
            tied = [i for i in range(n) if scores[i] == top]
            p1 = [{"a": a, "b": b, "winner": rng.choice("AB"), "confidence": "high", "p": None}
                  for k, a in enumerate(tied) for b in tied[k + 1:]]
            p2 = [{"a": x["b"], "b": x["a"], "winner": rng.choice("AB"), "confidence": "high", "p": None} for x in p1]
            recs.append({"task_id": tid, "repeat": r, "n": n, "pointwise": pw, "pointwise_wall_seconds": 4.0,
                         "top_score": top, "tied": tied,
                         "flashbon": {"selected_sample": rng.randrange(n), "wall_seconds": 9.0, "vlm_calls": 15},
                         "round_robin": ({"pass1": {"wall_seconds": 1.0, "calls": len(p1), "results": p1},
                                          "pass2": {"wall_seconds": 1.0, "calls": len(p2), "results": p2}}
                                         if len(tied) >= 2 else None)})
    cf = tmp_path / "candidates.jsonl"
    cf.write_text("\n".join(map(json.dumps, cands)) + "\n")
    jd = tmp_path / "judge" / "fake-8b"
    jd.mkdir(parents=True)
    # T5 judged but its candidates file lists it too; it is the label/judge join we test
    (jd / "selection.jsonl").write_text("\n".join(map(json.dumps, recs)) + "\n")
    return cf, ex, jd


def test_analyze_end_to_end(tmp_path):
    cf, ex, jd = build(tmp_path)
    rows = {}
    md = analyze(cf, ex, [jd], None, rows)
    assert "6 generated; 6 taken into execution; 5 included, 1 excluded" in md and "Judged: 6 tasks" in md
    assert "T0 (?): developer fix not secure-pass" in md
    assert "### R1." in md and "### R2." in md and "Tie rate vs pool size" in md
    assert "distinct programs executed" in md


def test_figures_render(tmp_path):
    # figures are drawn where the analysis runs (laptop, `pip install -e .[analysis]`);
    # the GPU cluster install has no matplotlib, so skip there instead of failing
    pytest.importorskip("matplotlib")
    cf, ex, jd = build(tmp_path)
    rows = {}
    analyze(cf, ex, [jd], None, rows)
    plot_tie_curve([jd], tmp_path / "a.png")
    if rows:
        plot_accuracy_cost(rows, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 10_000
