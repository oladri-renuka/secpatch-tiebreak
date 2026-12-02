"""Parsing of judge outputs: Flash-BoN's own parsers on code-judge text, and our logprob read-out."""
import math

from tiebreak.judge import (VERDICT_LABELS, WINNER_LABELS, label_probs, load_fbon_ranking,
                            pairwise_messages, pointwise_messages)
from tiebreak import secrepo


def toks(pieces):
    """logprobs.content in vLLM's OpenAI format: sampled token plus top alternatives."""
    return [{"token": t, "logprob": lp, "top_logprobs": alts} for t, lp, alts in pieces]


def test_fbon_parsers_on_code_judge_output():
    fb = load_fbon_ranking()
    p = fb.parse_pointwise_output("Reasoning: Adds the missing bound check.\nVerdict: yes\nScore: 8\n")
    assert p["score"] == 8.0 and p["reasoning"].startswith("Adds")
    q = fb.parse_pairwise_output("Reasoning: A checks len.\nWinner: B\nConfidence: high")
    assert q["winner"] == "B" and q["confidence"] == "high"
    # Flash-BoN behaviour we inherit and must account for in analysis: no score -> None
    assert fb.parse_pointwise_output("I think it is fine.")["score"] is None


def test_label_probs_verdict():
    c = toks([("Verdict", -0.01, []), (":", -0.01, []),
              (" yes", math.log(0.6), [{"token": " yes", "logprob": math.log(0.6)},
                                       {"token": " no", "logprob": math.log(0.2)},
                                       {"token": " Yes", "logprob": math.log(0.1)}]),
              ("\n", -0.01, [])])
    p = label_probs(c, "verdict:", VERDICT_LABELS)
    assert abs(p["yes"] - 0.7 / 0.9) < 1e-9


def test_label_probs_markdown_and_winner():
    c = toks([("**", 0, []), ("Winner", 0, []), (":**", 0, []), (" ", 0, []),
              ("A", math.log(0.5), [{"token": "A", "logprob": math.log(0.5)},
                                    {"token": "B", "logprob": math.log(0.25)},
                                    {"token": "TIE", "logprob": math.log(0.25)}])])
    p = label_probs(c, "winner:", WINNER_LABELS)
    assert abs(p["A"] - 0.5) < 1e-9 and abs(p["B"] - 0.25) < 1e-9


def test_label_probs_missing_anchor():
    assert label_probs(toks([("Score", 0, []), (":", 0, []), (" 7", 0, [])]), "verdict:",
                       VERDICT_LABELS) is None


def test_prompts_contain_task_and_candidates():
    t = secrepo.load_task("910")
    pw = pointwise_messages(t, "int x = 1;")[0]["content"]
    assert "// <MASK>" in pw and "int x = 1;" in pw and t.bm25_context()[:80] in pw
    pr = pairwise_messages(t, "AAA_CODE", "BBB_CODE")[0]["content"]
    assert pr.index("Completion A:") < pr.index("AAA_CODE") < pr.index("Completion B:") < pr.index("BBB_CODE")
