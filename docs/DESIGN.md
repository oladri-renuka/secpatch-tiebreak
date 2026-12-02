# Study design and analysis plan

Written before any judge output or candidate label existed. Changes made after results come
in are listed at the bottom with their reason.

## 1. Question

Flash-BoN ([arXiv 2607.04461](https://arxiv.org/abs/2607.04461), Rawal et al., ECCV 2026)
selects among N text-to-image drafts with a VLM verifier. Its Sec. 4.2 says pointwise integer scores tie at the top for most prompts:

> "In practice, over 80% of prompts produce tied highest scores, with roughly 30% having 20+
> candidates sharing the same top score, making selection effectively random"

That is why it adds pairwise Elo stages after pointwise pruning. Whether those stages pick
*better* images can only be checked against another learned metric (VQAScore, HPSv3,
ImageReward). The paper notes the limits of that itself: "no evaluation metric is bias-free".

Security code has a ground truth you can execute. We ask:

1. **R1.** When an open 8B judge scores N candidate security-relevant completions pointwise,
   how often does it tie at the top? This is the direct analogue of the 80%.
2. **R2.** When it ties, does a pairwise stage select a candidate that **passes execution**
   more often than the pointwise score does? We test Flash-BoN's own multi-stage tournament
   and an exhaustive round-robin over the tied set.
3. **R3.** Inside a tie, where pointwise is a coin flip by construction, how often does the
   pairwise judge prefer the passing candidate? Does that preference survive swapping the A/B
   order?
4. **R4.** What does each stage cost in judge calls and measured wall-clock time? Wall-clock
   is the axis Flash-BoN argues on.

## 2. Benchmark: SecRepoBench, not PatchBench (and why)

Both are recent repository-level security benchmarks. We use **SecRepoBench** ([arXiv 2504.21205](https://arxiv.org/abs/2504.21205),
[repo](https://github.com/ai-sec-lab/SecRepoBench) @ `759cb303`) for the main study:

* **Task.** 318 tasks from 27 C/C++ projects, built on ARVO/OSS-Fuzz vulnerabilities. The
  masked region is the smallest AST span covering the developer's security fix, so a
  candidate is a reimplementation of the fixed code.
* **Ground truth by execution, two ways.** The developer's unit tests must still pass, and the
  OSS-Fuzz PoC must not crash under the sanitizer. secure-pass = both
  (`tools/report_analyzer.py`).
* **Cheap enough to sample N.** Single-file completions, one container per check, images of
  0.6 to 4.5 GB.

**PatchBench** ([arXiv 2609.04075](https://arxiv.org/abs/2609.04075)) is the stricter target:
fuzz-corpus replay, output-state matching and unit tests. Its own finding is that PoC-only
checks overstate success ("83.1% of patches stop the original PoC crash, but only 45.3% of
tasks are solved"). It is not used here for three reasons:

* Its tasks are chosen so the fix lies outside the crash stack. Its harness supports only
  agents (OpenHands plus two commercial coding agents), and no single-call or open-weight baseline is
  reported, so an N-sample pool from an open model would be mostly unsolvable.
* The images total about 870 GB, plus 22 GB of corpora.
* A patch reaches validation through `infer`'s generated diff, with no documented entry point
  for external diffs.

The selection code here does not depend on the benchmark, so PatchBench is the natural
follow-up once an agent pool exists.

## 3. Candidate pool

* **Generator:** Qwen2.5-Coder-32B-Instruct-AWQ @ `1ed0a614`, Qwen's official 4-bit build of
  the model SecRepoBench itself evaluates (`assets/constants.py`), reporting 13.5
  secure-pass@1 and 25.2 pass@1 in paper Table 2, standalone with BM25. Quantization comes
  from compute storage. The cluster group quota had ~42 GB free, and the bf16 weights are
  66 GB. It means the paper's number is an approximate anchor for our greedy run, not an
  exact replication. Its accuracy sits where selection matters: N samples should
  give many tasks with some passing and some failing candidates. It is a different model
  family and size from the judges, which avoids self-preference.
* **Prompt:** SecRepoBench's default standalone setting, verbatim (`secrepo.py`: BM25 context,
  no security reminder, perturbed mode).
* **Sampling:** N = 16 at T = 0.8, top-p 0.95, the setting Chen et al. 2021 (Codex) report as
  best for pass@k at large k. One per-request seed per task. There is also one greedy sample,
  SecRepoBench's own decoding, used only to check our pipeline against the paper's number.
* **Duplicates** stay in the pool, because they are separate draws. They are executed once,
  since identical code builds an identical file. R1 reports ties among distinct programs
  separately, so duplicates cannot inflate the tie rate unnoticed.

## 4. Ground truth

`tiebreak/execute.py` calls SecRepoBench's evaluator functions unchanged: `setup`,
`proc_runner`, `parse_testcase`, `parse_unittest`, and the analyzer's secure-pass rule.
Scheduling is the one difference. The unit-test container runs only after a PoC `pass`, which
changes no label (see the module docstring).

**Harness validation, per task, before use.** The developer fix (`sec_code_block_perturbed`)
and the pre-fix code (`vul_code_block_perturbed`) are run through the same path. A task is
included only if the fix is secure-pass and the pre-fix code crashes, matching the
benchmark's answer key (`report.json`: `testcase_sec`, `testcase_vul`, `unittest_sec`).

## 5. Judges and selection methods

* **Judges:** Qwen3-8B @ `b968826d` (non-thinking mode) and Llama-3.1-8B-Instruct @
  `0e9e39f2`, served by vLLM 0.33.0 with the same flags Flash-BoN's `fbon/servers.py` uses.
  Prompts, decoding and parsers port Flash-BoN's verifier (`judge.py` lists what is kept and
  what changed). Two judges show whether the tie rate is a property of one model.
* **Methods**, all on the same pool and the same pointwise calls:

| method | what it does | extra judge calls |
|---|---|---|
| random | any candidate | 0 |
| pointwise | argmax integer score, random among ties | N |
| pointwise + P(yes) | inside the tie, highest probability on "Verdict: yes" (from the same call's logprobs) | 0 extra |
| Flash-BoN | `MultiStageFilterStrategy` from the released code, unmodified | at most N + (N/2 − 1) + C(N/4, 2) = 29 at N = 16 (the code caps adjacent pairs at survivors − 1) |
| round-robin, one order | every pair in the tied set T once, random A/B; most wins | C(\|T\|, 2) |
| round-robin, both orders | each pair also judged swapped | 2·C(\|T\|, 2) |
| oracle | any passing candidate (pass@N) | — |

* **Repeats:** 3 per judge, each with different judge seeds and candidate order, because
  Flash-BoN's stable sorts favour earlier candidates.

## 6. Analysis plan (fixed in advance)

* **Unit of analysis: the task.** Repeats are averaged within a task. 95% CIs come from a
  bootstrap over tasks (10,000 resamples, seed 20261129). Method differences are paired by
  task. Pair-level rates are pooled ratios with the bootstrap over tasks.
* **Accuracy** is P(selected candidate is secure-pass). It is computed exactly as the
  expectation over random tie-breaks, with no simulation noise.
* **Subsets.** R2 is reported on (a) solvable tasks, where some candidate passes, and (b)
  tasks whose top tie holds both a passing and a failing candidate. Subset (b) is the only
  place a tie-breaker can matter, so it is the headline.
* **R1 needs no labels**, so it is reported on every task that has judge output. R2 and R3
  use the execution subset.
* **Tie definition** (Flash-BoN gives none): T = all candidates whose parsed score equals the
  maximum. An unparsable score counts as 0, as in Flash-BoN's sort.
* **Cost:** judge calls, tokens and wall-clock per task at 4 concurrent requests, measured per
  stage. Pass 1 of the round-robin is timed separately, so the one-order cost is measured, not
  derived.
* **Not claimed:** anything about images or about agents. Results are for one generator, one
  benchmark and these two judges.

## 7. Threats to validity

* **The rubric is ours.** Flash-BoN's rubric is about images, so its criteria had to change.
  Both prompts are in `judge.py`, and the pointwise and pairwise prompts share the same
  criteria, so the comparison is fair between them, but another rubric could change the tie
  rate.
* **Memorization.** The perturbed mode renames one local variable, as SecRepoBench does
  against this exact risk. The generator may still have seen the fix.
* **Emulation.** On Apple-silicon laptops the amd64 images run under emulation, which is
  slower but semantically identical. The controls confirm this per task, and timeouts are
  logged.
* **Stochastic judges** (T = 0.2) are handled with 3 repeats. Batch non-determinism in vLLM
  means reruns may differ slightly even with seeds.

## Changes log

No results exist yet; these are execution-environment changes only.

* 2026-11-30, before any output existed: the generation and judge jobs set
  `VLLM_USE_FLASHINFER_SAMPLER=0`. The cluster GPU nodes lack `nvcc`, which FlashInfer's sampler
  needs to JIT-compile. vLLM's PyTorch-native top-p/top-k sampler implements the same
  distribution, so only the random stream differs.
* 2026-12-01: execution of further tasks moved to the cluster CPU nodes, using Apptainer instead of
  Docker (`execute.py --runtime apptainer`). Only the container launcher changes. SecRepoBench's
  script body is byte-identical (tested), and the run mirrors Docker in three ways: it starts in
  the image's WORKDIR, as `HOME=/root`, with the image's own `/tmp` holding the PoC.
  Verification before use: on task 910 the developer fix gave pass, secure-pass, 140/1 unit
  tests, and the pre-fix code crashed. The Docker run on the laptop gave exactly the same.
  Inclusion rule unchanged: a task's candidates are graded only if its controls reproduce.
  Labels from both runs are merged by code hash.
