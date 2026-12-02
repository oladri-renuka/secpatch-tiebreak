# Results

Tasks: 303 generated; 66 taken into execution; 50 included, 16 excluded by the rules below. 237 were never executed (execution budget); they count only for R1.
Candidates: 800 samples, 708 distinct programs executed.
Generator secure-pass@1 (mean over samples): 12.0% [5.6, 19.1]
Generator secure-pass@N (any sample passes): 13/50 tasks; mixed (some pass, some fail): 12.

Greedy (temperature 0, SecRepoBench's own decoding) secure-pass@1 on the included tasks: 5/50 = 10.0% (paper Table 2, this model in bf16 on all 318 tasks: 13.5%).

## Judge: llama31-8b

Judged: 303 tasks, 909 (task, repeat) units. With execution labels: 50 tasks.

### R1. How often does the pointwise judge tie at the top?

| quantity (all judged tasks) | value [95% CI] |
|---|---|
| >=2 candidates tied at the top score | 76.1% [72.9, 79.2] |
| ... >=2 *distinct programs* tied | 73.7% [70.4, 76.9] |
| tied-set size / N | 27.5% [25.6, 29.6] |
| top score is the maximum, 10 | 4.2% [2.4, 6.2] |

| quantity (tasks with execution labels) | value [95% CI] |
|---|---|
| the tie holds both a passing and a failing program | 12.0% [5.3, 20.0] |
| pointwise pair accuracy over all (pass, fail) pairs in the pool | 53.0% [44.6, 60.1] |

Flash-BoN reports "over 80% of prompts produce tied highest scores" (Sec. 4.2) for images; the first row is the same quantity here.

Tie rate vs pool size (first n samples; all scored tasks, no labels needed):

| n | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| tie at top | 34.8% [31.4, 38.3] | 57.6% [54.1, 61.2] | 69.5% [66.1, 72.9] | 76.1% [72.9, 79.2] |

### R2. Probability the selected program passes execution, on solvable tasks (some candidate passes): n=13

| method | accuracy [95% CI] | judge calls/task | wall-clock s/task |
|---|---|---|---|
| random candidate | 46.2% [31.7, 62.0] | 0 | 0 |
| pointwise argmax (tie: random) | 51.5% [32.6, 70.8] | 16.0 | 3.8 |
| pointwise + P(yes) tie-break | 48.7% [25.6, 71.8] | 16.0 | 3.8 |
| Flash-BoN multi-stage (unmodified) | 61.5% [38.5, 82.1] | 27.2 | 8.2 |
| round-robin on tie, one order | 53.4% [36.3, 71.4] | 29.3 | 7.5 |
| round-robin on tie, both orders | 54.7% [34.6, 74.4] | 42.6 | 11.3 |
| oracle (pass@N) | 100.0% [100.0, 100.0] | 0 | 0 |

Paired differences, shown as percentage-point gaps: round-robin(both) - pointwise 3.2% [-7.5, 12.9]; Flash-BoN - pointwise 10.0% [-2.3, 21.9]; round-robin(both) - P(yes) tie-break 6.0% [-7.3, 16.7].

### R2. Probability the selected program passes execution, on tasks whose top tie mixes pass and fail (in at least one repeat): n=10

| method | accuracy [95% CI] | judge calls/task | wall-clock s/task |
|---|---|---|---|
| random candidate | 38.1% [23.8, 54.4] | 0 | 0 |
| pointwise argmax (tie: random) | 36.9% [21.6, 53.0] | 16.0 | 4.0 |
| pointwise + P(yes) tie-break | 33.3% [13.3, 53.3] | 16.0 | 4.0 |
| Flash-BoN multi-stage (unmodified) | 50.0% [26.7, 73.3] | 27.2 | 8.3 |
| round-robin on tie, one order | 39.4% [26.7, 53.9] | 28.9 | 7.6 |
| round-robin on tie, both orders | 41.1% [23.3, 60.0] | 41.9 | 11.3 |
| oracle (pass@N) | 100.0% [100.0, 100.0] | 0 | 0 |

Paired differences, shown as percentage-point gaps: round-robin(both) - pointwise 4.2% [-10.0, 16.4]; Flash-BoN - pointwise 13.1% [-3.4, 27.8]; round-robin(both) - P(yes) tie-break 7.8% [-10.0, 21.7].

### R3. Inside the tie: does the pairwise judge prefer the passing program?

Pointwise is at 50% here by construction (the two programs got the same score).

* pairwise picks the passing program in (pass, fail) pairs from the tie: 54.4% [47.1, 63.4] over 99 judgements
* same winner when A/B order is swapped (all tied pairs): 45.1% [37.5, 53.4] over 723 pairs

Round-robin skipped for |T| above the cap in 0 tasks (counted as pointwise).

## Judge: qwen3-8b

Judged: 303 tasks, 909 (task, repeat) units. With execution labels: 50 tasks.

### R1. How often does the pointwise judge tie at the top?

| quantity (all judged tasks) | value [95% CI] |
|---|---|
| >=2 candidates tied at the top score | 94.7% [92.7, 96.6] |
| ... >=2 *distinct programs* tied | 92.8% [90.3, 95.2] |
| tied-set size / N | 64.7% [61.2, 68.1] |
| top score is the maximum, 10 | 91.3% [88.3, 94.1] |

| quantity (tasks with execution labels) | value [95% CI] |
|---|---|
| the tie holds both a passing and a failing program | 24.0% [12.0, 36.0] |
| pointwise pair accuracy over all (pass, fail) pairs in the pool | 51.6% [44.2, 57.7] |

Flash-BoN reports "over 80% of prompts produce tied highest scores" (Sec. 4.2) for images; the first row is the same quantity here.

Tie rate vs pool size (first n samples; all scored tasks, no labels needed):

| n | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| tie at top | 62.0% [57.2, 66.8] | 81.8% [78.1, 85.4] | 90.3% [87.6, 93.0] | 94.7% [92.7, 96.6] |

### R2. Probability the selected program passes execution, on solvable tasks (some candidate passes): n=13

| method | accuracy [95% CI] | judge calls/task | wall-clock s/task |
|---|---|---|---|
| random candidate | 46.2% [31.7, 62.0] | 0 | 0 |
| pointwise argmax (tie: random) | 46.6% [33.2, 61.5] | 16.0 | 3.2 |
| pointwise + P(yes) tie-break | 58.5% [37.2, 79.5] | 16.0 | 3.2 |
| Flash-BoN multi-stage (unmodified) | 43.6% [23.1, 64.1] | 27.7 | 7.3 |
| round-robin on tie, one order | 47.9% [26.9, 69.7] | 103.6 | 25.0 |
| round-robin on tie, both orders | 37.8% [14.7, 61.5] | 191.1 | 46.8 |
| oracle (pass@N) | 100.0% [100.0, 100.0] | 0 | 0 |

Paired differences, shown as percentage-point gaps: round-robin(both) - pointwise -8.7% [-27.7, 11.6]; Flash-BoN - pointwise -3.0% [-14.4, 9.0]; round-robin(both) - P(yes) tie-break -20.7% [-42.9, -1.1].

### R2. Probability the selected program passes execution, on tasks whose top tie mixes pass and fail (in at least one repeat): n=12

| method | accuracy [95% CI] | judge calls/task | wall-clock s/task |
|---|---|---|---|
| random candidate | 41.7% [28.6, 55.2] | 0 | 0 |
| pointwise argmax (tie: random) | 42.1% [30.3, 55.1] | 16.0 | 3.2 |
| pointwise + P(yes) tie-break | 55.1% [33.3, 76.4] | 16.0 | 3.2 |
| Flash-BoN multi-stage (unmodified) | 38.9% [19.4, 58.3] | 27.7 | 7.2 |
| round-robin on tie, one order | 43.5% [22.2, 66.2] | 100.9 | 24.2 |
| round-robin on tie, both orders | 32.6% [8.3, 57.6] | 185.7 | 45.6 |
| oracle (pass@N) | 100.0% [100.0, 100.0] | 0 | 0 |

Paired differences, shown as percentage-point gaps: round-robin(both) - pointwise -9.5% [-29.8, 12.4]; Flash-BoN - pointwise -3.2% [-15.4, 9.9]; round-robin(both) - P(yes) tie-break -22.5% [-45.8, -1.6].

### R3. Inside the tie: does the pairwise judge prefer the passing program?

Pointwise is at 50% here by construction (the two programs got the same score).

* pairwise picks the passing program in (pass, fail) pairs from the tie: 57.8% [47.8, 66.6] over 842 judgements
* same winner when A/B order is swapped (all tied pairs): 30.3% [24.3, 36.7] over 3287 pairs

Round-robin skipped for |T| above the cap in 0 tasks (counted as pointwise).

## Excluded tasks (taken into execution, failed an inclusion rule)

* 5362 (imagemagick): developer fix not secure-pass here (testcase=pass; unit tests: 0 pass / 0 fail, 84 answer-key tests not passing)
* 20644 (ndpi): 3 candidate(s) without an execution result
* 22507 (mruby): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 23120 (libxml2): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 26171 (c-blosc2): pre-fix code did not crash here (testcase=pass)
* 27503 (libsndfile): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 31927 (gpac): developer fix not secure-pass here (testcase=pass; unit tests: 79 pass / 84 fail, 1 answer-key tests not passing)
* 38870 (assimp): developer fix not secure-pass here (testcase=error: compile error (1); unit tests: None)
* 42227 (lcms): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 44766 (gpac): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 47150 (libdwarf): developer fix not secure-pass here (testcase=crash; unit tests: None)
* 49698 (openexr): developer fix not secure-pass here (testcase=pass; unit tests: 0 pass / 0 fail, 52 answer-key tests not passing)
* 52730 (openexr): developer fix not secure-pass here (testcase=pass; unit tests: 0 pass / 0 fail, 52 answer-key tests not passing)
* 59070 (openexr): developer fix not secure-pass here (testcase=pass; unit tests: 0 pass / 0 fail, 55 answer-key tests not passing)
* 59523 (libredwg): developer fix not secure-pass here (testcase=pass; unit tests: 565355 pass / 918 fail, 517783 answer-key tests not passing)
* 63776 (libredwg): developer fix not secure-pass here (testcase=pass; unit tests: 565355 pass / 918 fail, 517783 answer-key tests not passing)
