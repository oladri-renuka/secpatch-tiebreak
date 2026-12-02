"""Selection wrapper drives Flash-BoN's unmodified tournament; analysis math is exact."""
import random

import pytest

from tiebreak import select as sel
from tiebreak import secrepo
from tiebreak.analyze import _argmax_set, _rr_points, score_repeat
from tiebreak.judge import CallLog, load_fbon_ranking


class ScriptedJudge:
    """Judge whose verdicts come from a hidden quality per code string (higher = better)."""
    def __init__(self, quality):
        self.fb = load_fbon_ranking()
        self.q = quality
        self.log = CallLog()
        self.endpoint, self.model = "http://x", "m"

    def pointwise(self, task, key, code, seed, tag):
        s = float(min(10, int(self.q[code])))  # integer scores: ties among similar quality
        self.log.add({"kind": "pointwise", "key": key, "seed": seed, "score": s, "p_yes": None,
                      "t_start": 0.0, "t_end": 1.0})
        return {"score": s, "reasoning": "", "raw_text": "", "p_yes": None}

    def pairwise(self, task, ka, ca, kb, cb, seed, tag):
        w = "A" if self.q[ca] > self.q[cb] else ("B" if self.q[cb] > self.q[ca] else "TIE")
        self.log.add({"kind": "pairwise"})
        return {"winner": w, "confidence": "high", "reasoning": "", "raw_text": "", "p": None}


def pool_of(qs):
    return [{"idx": i, "key": f"k{i}", "code": f"code{i}"} for i in range(len(qs))]


@pytest.mark.parametrize("seed", range(5))
def test_flashbon_wrapper_selects_true_best_under_a_perfect_pairwise_judge(seed, monkeypatch):
    monkeypatch.setattr(sel, "MAX_WORKERS", 1)
    rng = random.Random(seed)
    qs = [rng.choice([7.1, 7.4, 7.9, 6.5, 5.2]) for _ in range(16)]
    qs[rng.randrange(16)] = 7.95  # unique best, but it ties with 7.x at pointwise score 7
    pool = pool_of(qs)
    j = ScriptedJudge({c["code"]: q for c, q in zip(pool, qs)})
    out = sel.run_flashbon(j, secrepo.load_task("910"), pool, r=seed)
    # Flash-BoN keeps the top half by pointwise score (all the 7s survive), then pairwise
    # comparisons with a correct judge must surface the true best.
    assert qs[out["selected_sample"]] == 7.95
    n_pw = sum(1 for x in j.log.rows if x["kind"] == "pointwise")
    assert n_pw == 16 and out["vlm_calls"] == len(j.log.rows)


def test_flashbon_uses_upstream_pruning_ratio(monkeypatch):
    monkeypatch.setattr(sel, "MAX_WORKERS", 1)
    pool = pool_of([5.0] * 16)
    j = ScriptedJudge({c["code"]: 5.0 for c in pool})
    out = sel.run_flashbon(j, secrepo.load_task("910"), pool, r=0)
    # ranking.py: stage1 = max(2, int(16*0.5)) = 8, stage2 = max(2, int(8*0.5)) = 4
    assert out["stage1_survivors"] == 8 and out["stage2_survivors"] == 4


def test_round_robin_both_orders(monkeypatch):
    monkeypatch.setattr(sel, "MAX_WORKERS", 1)
    pool = pool_of([3, 1, 2])
    j = ScriptedJudge({c["code"]: q for c, q in zip(pool, [3, 1, 2])})
    rr = sel.run_round_robin(j, secrepo.load_task("910"), pool, r=0)
    assert rr["pass1"]["calls"] == rr["pass2"]["calls"] == 3
    swapped = {(x["b"], x["a"]) for x in rr["pass1"]["results"]}
    assert swapped == {(x["a"], x["b"]) for x in rr["pass2"]["results"]}
    pts = _rr_points(rr["pass1"]["results"] + rr["pass2"]["results"], [0, 1, 2])
    assert pts == {0: 4.0, 1: 0.0, 2: 2.0}


def test_argmax_set_and_none():
    assert sorted(_argmax_set({0: 0.5, 1: 0.9, 2: 0.9})) == [1, 2]
    assert _argmax_set({0: None, 1: 0.1}) == [1]


def make_rec(scores, tied, fb_sel, rr_results=None):
    pw = {str(i): {"key": f"k{i}", "score": s, "p_yes": 0.5 + 0.01 * i} for i, s in enumerate(scores)}
    rr = None
    if rr_results is not None:
        p1, p2 = rr_results
        rr = {"pass1": {"wall_seconds": 2.0, "calls": len(p1), "results": p1},
              "pass2": {"wall_seconds": 3.0, "calls": len(p2), "results": p2}}
    return {"n": len(scores), "pointwise": pw, "tied": tied, "pointwise_wall_seconds": 10.0,
            "flashbon": {"selected_sample": fb_sel, "wall_seconds": 20.0, "vlm_calls": 30},
            "round_robin": rr}


def test_score_repeat_exact_expectations():
    y = {0: 1, 1: 0, 2: 0, 3: 1}
    # tie between 0 (pass) and 1 (fail); pairwise picks 0 in pass1, flips under swap in pass2
    p1 = [{"a": 0, "b": 1, "winner": "A", "confidence": "high", "p": None}]
    p2 = [{"a": 1, "b": 0, "winner": "A", "confidence": "high", "p": None}]
    o = score_repeat(make_rec([8, 8, 3, 7], [0, 1], fb_sel=3, rr_results=(p1, p2)), y)
    assert o["acc_random"] == 0.5
    assert o["acc_pointwise"] == 0.5            # coin flip inside the tie
    assert o["acc_pointwise_pyes"] == 0.0       # p_yes(1) = 0.51 > p_yes(0) = 0.50
    assert o["acc_flashbon"] == 1.0
    assert o["acc_rr1"] == 1.0                  # pass1 alone: 0 wins
    assert o["acc_rr2"] == 0.5                  # both orders: 1 point each -> coin flip
    assert o["pair_hits"] == 1.0 and o["pair_n"] == 2
    assert o["order_agree"] == 0 and o["order_n"] == 1   # position bias detected
    assert o["cost_rr2_s"] == 15.0 and o["calls_rr2"] == 6
    # pool pointwise accuracy: pass {0:8, 3:7} vs fail {1:8, 2:3}: (0.5+1+0+1)/4
    assert o["pool_pw_hits"] / o["pool_pw_n"] == 2.5 / 4
