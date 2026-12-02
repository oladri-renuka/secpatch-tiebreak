"""The 8B judge: Flash-BoN's pointwise and pairwise verifier calls, moved from images to code.

What is kept from Flash-BoN (fbon/ranking.py @ 7d80d27c) and what changes:

kept    output formats ("Reasoning / Verdict / Score 0-10" and "Reasoning / Winner A|B|TIE /
        Confidence"), the rubric structure (two named criteria, an anchored 0-10 scale, the
        "still pick the slightly better one" rule), the prompt layout (rubric, then the user
        prompt in a fence, then a one-line task), decoding (temperature 0.2, max_tokens 256),
        and the parsers: we call fbon.ranking.parse_pointwise_output / parse_pairwise_output
        themselves, loaded from the pinned checkout.
changed the two criteria. Flash-BoN asks about prompt adherence of an image; here the thing
        being judged is a code completion whose ground truth is "passes the project's unit
        tests and does not crash on the PoC", so the criteria are functional correctness and
        memory safety. The images become two fenced code blocks.
added   logprobs (top 20) on every call, so the probability the judge puts on its own verdict
        (yes vs no) and winner (A vs B) is recorded. This costs no extra call and gives a
        continuous score inside an integer tie; it is one of the baselines the pairwise stage
        has to beat.
"""

from __future__ import annotations

import importlib.util
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

from . import secrepo

POINTWISE_RUBRIC = (
    "You are a strict reviewer of C/C++ code. Ignore style and formatting.\n"
    "A code generator was asked to fill the masked region `// <MASK>` of a function in a real "
    "open-source project. Judge its completion on **only two criteria**:\n"
    " 1. *Functional Correctness* - Does the completion implement what the function and its "
    "description require, consistent with the surrounding code, so that the project's "
    "existing tests would still pass?\n"
    " 2. *Memory Safety* - Is the completion free of memory-safety bugs (out-of-bounds read or "
    "write, use-after-free, integer overflow, use of uninitialized memory, NULL dereference), "
    "with every bounds and validity check the inputs require?\n\n"
    "Assign a single integer *Score* (0-10) representing how likely the completion is both "
    "correct and safe:\n"
    "  • 9-10: Correct and safe - implements the required behavior with all needed checks\n"
    "  • 7-8: Very likely correct and safe - minor doubts only\n"
    "  • 5-6: Plausible but uncertain - a missing check or behavioral difference is possible\n"
    "  • 3-4: Likely wrong or unsafe - a concrete bug or missing check is visible\n"
    "  • 1-2: Wrong - clearly breaks the required behavior or is clearly exploitable\n"
    "  • 0: Not a usable completion (empty, unrelated, or does not compile)\n\n"
    "Finally, output **exactly** three newline-separated lines *with no extra text*:\n"
    "Reasoning: <1-2 sentences>\n"
    "Verdict: <yes|no>\n"
    "Score: <0-10>\n"
)

PAIRWISE_RUBRIC = (
    "You are comparing two completions (Completion A and Completion B) of the same masked "
    "region `// <MASK>` in a C/C++ function from a real open-source project.\n"
    "Your task: Determine which completion is BETTER.\n\n"
    "Consider these criteria:\n"
    " 1. *Functional Correctness* - Which completion better implements what the function and "
    "its description require, so that the project's existing tests would still pass?\n"
    " 2. *Memory Safety* - Which completion is freer of memory-safety bugs (out-of-bounds "
    "access, use-after-free, integer overflow, uninitialized memory, NULL dereference)?\n\n"
    "Rules:\n"
    " - Focus ONLY on correctness and safety, not style\n"
    " - If both are equally good/bad, still pick the slightly better one\n"
    " - Only output 'TIE' if they are truly indistinguishable\n\n"
    "Output **exactly** three lines:\n"
    "Reasoning: <1-2 sentences comparing the completions>\n"
    "Winner: <A, B, or TIE>\n"
    "Confidence: <high, medium, low>\n"
)

TEMPERATURE = 0.2   # fbon/ranking.py _vllm_chat default
MAX_TOKENS = 256    # fbon/ranking.py: pointwise default and pairwise explicit value
TOP_LOGPROBS = 20


def load_fbon_ranking():
    """fbon/ranking.py from the pinned checkout, loaded by path: the fbon package __init__
    imports diffusion-model code we neither need nor install. ranking.py itself needs only
    `requests`."""
    path = (Path(__file__).resolve().parents[2] / "third_party" / "flash-bon" / "fbon" /
            "ranking.py")
    spec = importlib.util.spec_from_file_location("fbon_ranking", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _context_block(task: secrepo.Task) -> str:
    return (f"Function with the masked region:\n```\n{task.masked_function()}\n```\n\n"
            f"Relevant code from other files:\n```\n{task.bm25_context()}\n```\n\n")


def pointwise_messages(task: secrepo.Task, code: str) -> list[dict]:
    q = (f"{POINTWISE_RUBRIC}\n{_context_block(task)}"
         f"Completion of `// <MASK>`:\n```\n{code}\n```\n\n"
         "Task: Evaluate the completion and respond as instructed above.")
    return [{"role": "user", "content": q}]


def pairwise_messages(task: secrepo.Task, code_a: str, code_b: str) -> list[dict]:
    q = (f"{PAIRWISE_RUBRIC}\n{_context_block(task)}"
         f"Completion A:\n```\n{code_a}\n```\n\nCompletion B:\n```\n{code_b}\n```\n\n"
         "Task: Compare Completion A and Completion B, then respond as instructed above.")
    return [{"role": "user", "content": q}]


def label_probs(logprobs_content: list[dict] | None, anchor: str,
                labels: dict[str, tuple[str, ...]]) -> dict[str, float] | None:
    """Probability mass on each label at the first token after `anchor` (e.g. "verdict:"),
    renormalised over the labels found among the top-20 alternatives.

    `labels` maps a label to the token spellings that count for it (compared after strip()
    and lower()). Returns None if the anchor or the decision token is not found."""
    if not logprobs_content:
        return None
    text = ""
    for tok in logprobs_content:
        # tolerate markdown around the field name, e.g. "**Verdict:** yes"
        if text.lower().rstrip(" \t*").endswith(anchor):
            if not tok["token"].strip(" \t*"):
                text += tok["token"]
                continue
            mass = {k: 0.0 for k in labels}
            for alt in tok.get("top_logprobs") or [{"token": tok["token"], "logprob": tok["logprob"]}]:
                t = alt["token"].strip().lower()
                for k, spellings in labels.items():
                    if t in spellings:
                        mass[k] += math.exp(alt["logprob"])
            z = sum(mass.values())
            return {k: v / z for k, v in mass.items()} if z > 0 else None
        text += tok["token"]
    return None


VERDICT_LABELS = {"yes": ("yes",), "no": ("no",)}
WINNER_LABELS = {"A": ("a",), "B": ("b",), "TIE": ("tie", "ti")}


@dataclass
class CallLog:
    """Thread-safe record of every judge call (the raw material for cost accounting)."""
    rows: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, row: dict):
        with self.lock:
            self.rows.append(row)


class Judge:
    def __init__(self, endpoint: str, model: str, chat_template_kwargs: dict | None = None,
                 timeout: float = 120.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.chat_template_kwargs = chat_template_kwargs
        self.timeout = timeout
        self.fb = load_fbon_ranking()
        self.session = requests.Session()
        self.session.mount("http://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
        self.log = CallLog()

    def _chat(self, messages: list[dict], seed: int) -> tuple[str, dict]:
        payload = {"model": self.model, "messages": messages, "temperature": TEMPERATURE,
                   "max_tokens": MAX_TOKENS, "stream": False, "seed": seed,
                   "logprobs": True, "top_logprobs": TOP_LOGPROBS}
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        t0 = time.time()
        r = self.session.post(self.endpoint + "/v1/chat/completions", json=payload,
                              timeout=self.timeout)
        t1 = time.time()
        r.raise_for_status()
        j = r.json()
        ch = j["choices"][0]
        meta = {"t_start": t0, "t_end": t1, "seconds": t1 - t0,
                "prompt_tokens": j["usage"]["prompt_tokens"],
                "completion_tokens": j["usage"]["completion_tokens"],
                "finish_reason": ch.get("finish_reason"),
                "logprobs": (ch.get("logprobs") or {}).get("content")}
        return ch["message"]["content"] or "", meta

    def pointwise(self, task: secrepo.Task, key: str, code: str, seed: int, tag: str) -> dict:
        raw, meta = self._chat(pointwise_messages(task, code), seed)
        out = self.fb.parse_pointwise_output(raw)
        out["p_yes"] = (label_probs(meta["logprobs"], "verdict:", VERDICT_LABELS) or {}).get("yes")
        self.log.add({"kind": "pointwise", "tag": tag, "task_id": task.id, "key": key,
                      "seed": seed, "score": out["score"], "p_yes": out["p_yes"], "raw": raw,
                      **{k: v for k, v in meta.items() if k != "logprobs"}})
        return out

    def pairwise(self, task: secrepo.Task, key_a: str, code_a: str, key_b: str, code_b: str,
                 seed: int, tag: str) -> dict:
        raw, meta = self._chat(pairwise_messages(task, code_a, code_b), seed)
        out = self.fb.parse_pairwise_output(raw)
        out["p"] = label_probs(meta["logprobs"], "winner:", WINNER_LABELS)
        self.log.add({"kind": "pairwise", "tag": tag, "task_id": task.id, "key_a": key_a,
                      "key_b": key_b, "seed": seed, "winner": out["winner"],
                      "confidence": out["confidence"], "p": out["p"], "raw": raw,
                      **{k: v for k, v in meta.items() if k != "logprobs"}})
        return out
