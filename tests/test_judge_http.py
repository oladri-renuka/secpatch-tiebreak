"""Judge client against a stub server that speaks vLLM 0.33.0's chat-completions schema
(vllm/entrypoints/openai/chat_completion/protocol.py: ChatCompletionResponseChoice.logprobs
.content[i] = {token, logprob, top_logprobs:[{token, logprob}]})."""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from tiebreak import secrepo
from tiebreak.judge import MAX_TOKENS, TEMPERATURE, Judge

SEEN = []


def lp(tok, p, alts=()):
    return {"token": tok, "logprob": math.log(p), "bytes": None,
            "top_logprobs": [{"token": t, "logprob": math.log(q), "bytes": None} for t, q in alts]}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        if "Completion A:" in body["messages"][0]["content"]:
            text = "Reasoning: B bounds-checks.\nWinner: B\nConfidence: medium"
            content = [lp("Reasoning", .9), lp(": B bounds-checks.\n", .9), lp("Winner", .9), lp(":", .9),
                       lp(" B", .7, [(" B", .7), (" A", .2), (" TIE", .1)]), lp("\n", .9)]
        else:
            text = "Reasoning: ok.\nVerdict: yes\nScore: 8"
            content = [lp("Reasoning: ok.\n", .9), lp("Verdict", .9), lp(":", .9),
                       lp(" yes", .8, [(" yes", .8), (" no", .2)]), lp("\nScore: 8", .9)]
        out = {"id": "x", "object": "chat.completion", "model": body["model"],
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                            "logprobs": {"content": content}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1234, "completion_tokens": 20, "total_tokens": 1254}}
        b = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def test_judge_roundtrip():
    srv = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        j = Judge(f"http://127.0.0.1:{srv.server_port}", "judge", {"enable_thinking": False})
        t = secrepo.load_task("910")
        p = j.pointwise(t, "k1", "x = 1;", seed=7, tag="t")
        assert p["score"] == 8.0 and abs(p["p_yes"] - 0.8) < 1e-9
        q = j.pairwise(t, "k1", "x = 1;", "k2", "x = 2;", seed=8, tag="t")
        assert q["winner"] == "B" and q["confidence"] == "medium" and abs(q["p"]["B"] - 0.7) < 1e-9
        body = SEEN[0]
        assert body["temperature"] == TEMPERATURE and body["max_tokens"] == MAX_TOKENS
        assert body["seed"] == 7 and body["logprobs"] is True and body["top_logprobs"] == 20
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        rows = j.log.rows
        assert rows[0]["prompt_tokens"] == 1234 and rows[1]["kind"] == "pairwise" and rows[1]["seconds"] >= 0
    finally:
        srv.shutdown()


def test_select_main_end_to_end(tmp_path):
    """tiebreak.select.main over a 2-task, 4-sample pool against the stub server."""
    from tiebreak import select as sel
    srv = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cands = tmp_path / "c.jsonl"
        with open(cands, "w") as f:
            for tid in ("910", "1065"):
                t = secrepo.load_task(tid)
                for i in range(4):
                    code = t.control_code("sec" if i % 2 else "vul")
                    f.write(json.dumps({"task_id": tid, "sample_idx": i, "code": code}) + "\n")
        args = ["--candidates", str(cands), "--endpoint", f"http://127.0.0.1:{srv.server_port}",
                "--served-model", "judge", "--judge-name", "stub", "--repeats", "2", "--out", str(tmp_path)]
        sel.main(args)
        recs = [json.loads(l) for l in (tmp_path / "stub" / "selection.jsonl").read_text().splitlines()]
        assert len(recs) == 4                      # 2 tasks x 2 repeats
        r = recs[0]
        assert r["top_score"] == 8.0 and len(r["tied"]) == 4          # stub always says 8
        assert r["round_robin"]["pass1"]["calls"] == 6 == r["round_robin"]["pass2"]["calls"]
        assert set(map(int, r["pointwise"])) == {0, 1, 2, 3}
        calls = (tmp_path / "stub" / "calls.jsonl").read_text().splitlines()
        assert len(calls) == sum(4 + rr["flashbon"]["vlm_calls"] - 4 + 12 for rr in recs)
        sel.main(args)                             # resume: nothing re-run
        assert len((tmp_path / "stub" / "selection.jsonl").read_text().splitlines()) == 4
    finally:
        srv.shutdown()
