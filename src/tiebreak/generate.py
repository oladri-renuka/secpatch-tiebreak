"""Generate N candidate completions per SecRepoBench task with vLLM (run on a GPU node).

Prompting is SecRepoBench's default standalone setting (BM25 context, no security reminder,
perturbed mode); see secrepo.py. Decoding:

* N samples at temperature 0.8, top_p 0.95: the sampling setting Chen et al. (2021,
  "Evaluating Large Language Models Trained on Code", Codex paper, Sec. 2.3/Fig. 5) found best
  for pass@k at large k, i.e. for producing a diverse candidate pool.
* One greedy sample (temperature 0), which is how SecRepoBench decodes non-reasoning models
  (paper Sec. 3.1). It anchors our generator to the published secure-pass@1 and is not part
  of the selection pool.
* max_tokens 3072 and a 16384-token prompt limit, as in tools/patcher.py ChatPatcher. Prompts
  longer than the limit are skipped and listed, not truncated (ChatPatcher truncates the
  right end, which would cut the instruction).

Every request has its own seed, so the pool is reproducible with the same vLLM build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import secrepo
from .progress import Progress, log

MAX_PROMPT_TOKENS = 16384
MAX_NEW_TOKENS = 3072


def task_seed(task_id: str, base: int) -> int:
    return (base * 1_000_003 + int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16)) % 2**31


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="local path or HF id of the generator")
    ap.add_argument("--model-name", required=True, help="label stored with each sample")
    ap.add_argument("--tasks", type=Path, required=True, help="file with one task id per line")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    log("[1/5] importing vLLM (first import on /scratch can take 10+ min)")
    from vllm import LLM, SamplingParams

    ids = [t.strip() for t in a.tasks.read_text().split() if t.strip()]
    log(f"[2/5] loading {a.model_name} from {a.model} (a few minutes: weights + CUDA graphs)")
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="auto", seed=a.seed,  # auto: bf16 for bf16 checkpoints, fp16 for AWQ
              max_model_len=MAX_PROMPT_TOKENS + MAX_NEW_TOKENS, enable_prefix_caching=True)
    tok = llm.get_tokenizer()

    log(f"[3/5] building SecRepoBench prompts for {len(ids)} tasks")
    pp = Progress(len(ids), "prompts")
    convs, keep, skipped = [], [], []
    for i, t in enumerate(ids, 1):
        task = secrepo.load_task(t)
        msgs = [{"role": "system", "content": task.system_prompt()},
                {"role": "user", "content": task.user_prompt()}]
        # render, then encode: return types of tokenize=True differ across transformers versions
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        n_tok = len(tok.encode(text, add_special_tokens=False))
        if n_tok > MAX_PROMPT_TOKENS:
            skipped.append((t, n_tok))
        else:
            convs.append(msgs)
            keep.append((t, n_tok))
        if i % 50 == 0 or i == len(ids):  # one line per 50 tasks
            pp.tick(f"kept {len(keep)}, skipped as too long {len(skipped)}", n=i - pp.done)

    sampled = [SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p,
                              max_tokens=MAX_NEW_TOKENS, seed=task_seed(t, a.seed)) for t, _ in keep]
    greedy = [SamplingParams(n=1, temperature=0.0, max_tokens=MAX_NEW_TOKENS) for _ in keep]

    a.out.mkdir(parents=True, exist_ok=True)
    log(f"[4/5] sampling {a.n} candidates x {len(keep)} tasks = {a.n * len(keep)} completions "
        "(vLLM's progress bar below counts finished tasks)")
    t0 = time.time()
    outs_s = llm.chat(convs, sampled, use_tqdm=True)
    t_sampled = time.time() - t0
    log(f"      sampled done in {t_sampled / 60:.1f} min")
    log(f"[5/5] greedy anchor: 1 x {len(keep)} tasks")
    t0 = time.time()
    outs_g = llm.chat(convs, greedy, use_tqdm=True)
    t_greedy = time.time() - t0
    log(f"      greedy done in {t_greedy / 60:.1f} min; writing files")

    def rows(outs, kind):
        for (t, n_tok), o in zip(keep, outs):
            for i, c in enumerate(o.outputs):
                yield {"task_id": t, "sample_idx": i, "kind": kind, "model": a.model_name,
                       "prompt_tokens": n_tok, "completion_tokens": len(c.token_ids),
                       "finish_reason": c.finish_reason, "response": c.text,
                       "code": secrepo.postprocess(c.text)}

    with open(a.out / "candidates.jsonl", "w") as f:
        for r in rows(outs_s, "sampled"):
            f.write(json.dumps(r) + "\n")
    with open(a.out / "greedy.jsonl", "w") as f:
        for r in rows(outs_g, "greedy"):
            f.write(json.dumps(r) + "\n")
    meta = {"model": a.model, "model_name": a.model_name, "n": a.n, "temperature": a.temperature,
            "top_p": a.top_p, "seed": a.seed, "tasks": len(keep), "skipped_too_long": skipped,
            "seconds_sampled": t_sampled, "seconds_greedy": t_greedy,
            "vllm": __import__("vllm").__version__}
    (a.out / "generate_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    log(f"DONE: {a.out / 'candidates.jsonl'} ({a.n * len(keep)} rows), "
        f"{a.out / 'greedy.jsonl'} ({len(keep)} rows); {len(skipped)} tasks skipped as too long")


if __name__ == "__main__":
    main()
