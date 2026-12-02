# Does pairwise selection recover the right security patch?

**Question.** Flash-BoN ([arXiv 2607.04461](https://arxiv.org/abs/2607.04461), ECCV 2026)
found that a pointwise verifier ties at the top on "over 80% of prompts", which is why it adds
a pairwise Elo stage before refinement. It could only judge whether that stage chose *better*
images with another learned metric. On security code, correctness is executable. So we ask:
when an open 8B judge scores N candidate security fixes pointwise, how often does it tie at
the top? When it ties, does a pairwise stage pick the candidate that **passes the unit tests
and survives the PoC**?

## Result

**8B judges tie at the top as often on security code as Flash-BoN's verifier does on images.
Neither a pairwise stage nor Flash-BoN's tournament reliably recovers the passing patch.
Inside a tie the pairwise judge is near chance and mostly follows answer position.**

Pool: 16 candidates per task from Qwen2.5-Coder-32B-Instruct (AWQ), on 303 SecRepoBench tasks.
Every number below comes from [`results/RESULTS.md`](results/RESULTS.md), with 95% bootstrap
CIs over tasks.

![tie rate vs N](results/fig_tie_vs_n.png)

**R1: ties (all 303 tasks, 3 repeats, no labels needed).** The top pointwise score is shared
by >=2 candidates on **76.1%** [72.9, 79.2] of tasks for Llama-3.1-8B and **94.7%**
[92.7, 96.6] for Qwen3-8B. Flash-BoN reports ">80%" for images. In almost all of these ties
the tied candidates are *distinct programs* (73.7% and 92.8%), not duplicates. Qwen's ties are
a ceiling effect: its top score is a perfect 10 in 91% of cases. Ties grow with N (Llama: 35%
at N=2, 76% at N=16).

**Ground truth.** Each candidate is executed with SecRepoBench's own evaluator: build, the
OSS-Fuzz PoC under sanitizers, then the project's unit tests. 50 tasks passed the harness
checks, covering 708 distinct programs. Mean secure-pass per sample is 12.0% [5.6, 19.1] (T =
0.8, AWQ weights, this 50-task subset). Our greedy run scores 5/50 = 10.0% on the same tasks;
the paper reports 13.5% greedy for this model in bf16 on all 318 tasks, a comparable range
though not the same setting. 13 tasks have at least one
passing candidate.

**R2: does selection pick a passing program?** On the tasks where the top tie mixes passing
and failing programs (the only place a tie-breaker matters; n = 10 / 12):

| method | Llama-3.1-8B | Qwen3-8B | judge calls / wall-clock per task (Qwen) |
|---|---|---|---|
| pointwise, random among ties | 36.9% | 42.1% | 16 / 3.2 s |
| pointwise + P(yes) tie-break (free) | 33.3% | 55.1% | 16 / 3.2 s |
| Flash-BoN multi-stage (released code) | 50.0% | 38.9% | 28 / 7.2 s |
| round-robin over the tie, both orders | 41.1% | 32.6% | 186 / 45.6 s |

No pairwise method beats pointwise significantly for either judge. All paired CIs include 0;
the largest gain is Flash-BoN for Llama, +13.1 pts [-3.4, 27.8]. For Qwen, the 186-call
round-robin is significantly *worse* than the free P(yes) tie-break: -22.5 pts
[-45.8, -1.6].

**R3: inside a tie, does the pairwise judge prefer the passing program?** In (pass, fail)
pairs it picks the passing one **54.4%** [47.1, 63.4] (Llama, 99 judgements) and **57.8%**
[47.8, 66.6] (Qwen, 842); both CIs include 50%. Swapping A and B keeps the same winner in only
**45.1%** (Llama) and **30.3%** (Qwen) of tied pairs, because the judges prefer a position:
Qwen answers "B" in 64.4% of 121,699 pairwise calls. Even across *different* pointwise
scores, these judges rank a passing program above a failing one only 53.0% / 51.6% of the
time.

![accuracy vs cost](results/fig_accuracy_cost.png)

**What this adds to Flash-BoN.** Its pairwise stage could only be checked against another
learned metric. With executable ground truth, the tie problem transfers to security code, but
at 8B the pairwise stage does not fix it here. The judges cannot separate correct from
incorrect patches, and pairwise judging adds a strong position bias at up to ~14x the
wall-clock (Qwen: 45.6 s vs 3.2 s per task).

**Limits.**
- Few tasks with a mixed tie (10-12), so R2 differences under ~15 pts are not resolvable.
- One generator, one benchmark, two 8B judges, and our rubric.
- 237 of the 303 judged tasks were not executed (budget). They enter R1 only.
- See [`docs/DESIGN.md`](docs/DESIGN.md) for the pre-fixed plan and every change made after
  data arrived.

## What makes the answer trustworthy

| piece | source of truth |
|---|---|
| tasks, prompts, patched files | SecRepoBench @ `759cb303` (`descriptions/`, `assets/constants.py`), reproduced by `src/tiebreak/secrepo.py` and checked by tests |
| pass/fail of each candidate | SecRepoBench's own evaluator functions, called unchanged: `arvo compile`, then the OSS-Fuzz PoC under ASan/UBSan, then the project's unit tests checked against the answer key (`src/tiebreak/execute.py`) |
| harness sanity, per task | the developer fix must come out secure-pass and the pre-fix code must crash, or the task is dropped |
| Flash-BoN's selection | `fbon.ranking.MultiStageFilterStrategy` from the released code @ `7d80d27c`, unmodified. Only the two judge calls are swapped (`src/tiebreak/select.py`) |
| judge | Qwen3-8B and Llama-3.1-8B-Instruct, pinned revisions, vLLM 0.33.0, server flags copied from Flash-BoN |
| statistics | analysis plan fixed in [`docs/DESIGN.md`](docs/DESIGN.md) before any data existed; task-level bootstrap CIs |

## Methods compared (same pool, same pointwise calls)

random · pointwise argmax · pointwise + P(yes) tie-break (free, from logprobs) · **Flash-BoN
multi-stage** · **round-robin over the tied set** (one order / both orders) · oracle (pass@N).
Every method reports accuracy, judge calls and **measured wall-clock** per task.

## Layout

```
src/tiebreak/secrepo.py   SecRepoBench tasks, prompts, controls
src/tiebreak/generate.py  N=16 samples + greedy, vLLM offline (GPU)
src/tiebreak/execute.py   ground truth via SecRepoBench's evaluator (Docker, or Apptainer on clusters)
src/tiebreak/judge.py     Flash-BoN-format pointwise/pairwise judge for code
src/tiebreak/select.py    Flash-BoN tournament + round-robin, timed, against a vLLM server
src/tiebreak/analyze.py   R1-R4 tables with bootstrap CIs -> results/RESULTS.md
slurm/                    generate, judge (H100); exec_task, exec_apptainer (CPU, Apptainer)
scripts/                  setup_cluster.sh, fetch_third_party.sh, cluster_apptainer_probe.sh
docs/DESIGN.md            question, benchmark choice, analysis plan, threats to validity
results/gen/              candidates.jsonl (N=16 x 303 tasks), greedy.jsonl
results/judge/<judge>/    selection.jsonl (per task x repeat); calls.jsonl.gz (every judge call, gzipped)
results/exec/, zexec/     one ground-truth record per distinct program (laptop Docker / cluster Apptainer)
```

## Reproduce

```bash
# laptop / any Docker host
scripts/fetch_third_party.sh
python -m venv .venv && .venv/bin/pip install -e ".[analysis,dev]" && .venv/bin/pytest -q

# HPC cluster (GPU, Slurm): candidates, then both judges (models fetched one at a time: group quota)
export PROJECT_SCRATCH=<your group's scratch dir> SLURM_ACCOUNT=<account> QUOTA_GROUP=<scratch_quota group name>
bash scripts/setup_cluster.sh
bash scripts/cluster_models.sh rm-llama && bash scripts/cluster_models.sh gen
sbatch -A "$SLURM_ACCOUNT" slurm/generate.sbatch configs/tasks_all.txt
bash scripts/cluster_models.sh rm-gen && bash scripts/cluster_models.sh judge
sbatch -A "$SLURM_ACCOUNT" slurm/judge.sbatch qwen3-8b
bash scripts/cluster_models.sh rm-judge && bash scripts/cluster_models.sh llama
sbatch -A "$SLURM_ACCOUNT" slurm/judge.sbatch llama31-8b

# Docker host: controls, then candidates (resumable; one result file per distinct program)
.venv/bin/python -m tiebreak.execute --controls $(cat configs/tasks_exec.txt) --out results
.venv/bin/python -m tiebreak.execute --candidates results/gen/candidates.jsonl --tasks $(cat configs/tasks_exec.txt) --out results
.venv/bin/python -m tiebreak.execute --candidates results/gen/greedy.jsonl --tasks $(cat configs/tasks_exec.txt) --out results

# analysis
.venv/bin/python -m tiebreak.analyze --candidates results/gen/candidates.jsonl --greedy results/gen/greedy.jsonl \
  --exec-dir results/exec results/zexec --judge-dirs results/judge/llama31-8b results/judge/qwen3-8b
```

## Scope

This uses SecRepoBench rather than PatchBench. PatchBench's harness is agent-only, its fixes
lie outside the crash stack, and its images total about 870 GB. See `docs/DESIGN.md` §2. The
selection code does not depend on the benchmark.

Upstream code (SecRepoBench, flash-bon) is MIT-licensed and fetched at pinned commits, not
vendored.
