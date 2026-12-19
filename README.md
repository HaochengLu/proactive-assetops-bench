# HPML Final Project: Proactive AssetOpsBench — Prefix-Cache-Aware Benchmarking of Proactive LLM Agents on vLLM

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

> 中文版框架上手指南（完整 CLI 参数、场景接入、字段速查表）: [`docs/README_ZH.md`](docs/README_ZH.md) · Protocol and JSON schemas: [`spec.md`](spec.md) · Metric definitions: [`docs/Evaluation_Metrics.md`](docs/Evaluation_Metrics.md)

---

## Team Information

- **Team ID:** 16
- **Members:**
  - Haocheng Lu (hl4072, GitHub: [@HaochengLu](https://github.com/HaochengLu)): benchmark infrastructure, prefix-cache replay and concurrency harness, unified `PPS` metric
  - Ran Tao (rt3065, GitHub: [@TAO-0403](https://github.com/TAO-0403)): Chiller6 live experiments, proactive behavior evaluation, and results analysis
  - Kaizhuo Hu (kh3482, GitHub: [@KevinHu-Create](https://github.com/KevinHu-Create)): original benchmark performance baseline and experiment dashboard integration
  - Chen Yang (cy2882, GitHub: [@ChenYgoodman](https://github.com/ChenYgoodman)): cross-scenario inference performance analysis, GPU kernel profiling, latency breakdown, and APC optimization evaluation
  - Xichun Fan (xf2315, GitHub: [@Kristy-xichun](https://github.com/Kristy-xichun)): Pump3 experiments, GPU profiling and evaluation metrics

### Contribution Statements

- **Haocheng Lu:** I designed and built the benchmark infrastructure in `framework/`: the seven standard-library-only CLIs (`convert`, `validate`, `run`, `score`, `export`, `replay`, `compare`), the 10 built-in tools across four expert domains (`framework/tools.py`), and the unit tests in `tests/test_pipeline.py`. I designed the append-only, byte-stable prompt layout that makes multi-turn replay prefix-cache friendly, and the session-ordered concurrent replay harness with cross-repeat KV-cache epoch isolation and a keep-alive streaming client (`framework/replay.py`, `framework/client.py`, `framework/prompt.py`). I defined the unified Proactive Performance Score (`PPS`) in `framework/score.py` and its hardware-invariant, baseline-anchored form in `framework/compare.py`. I led workflow steps 01–02 (reproducible baseline harness and measurement tooling) and step 07 (correctness and quality validation) for the team.
- **Ran Tao:** I conducted the Chiller6 cache-OFF/ON experiments, collecting both proactive behavior and performance data. I analyzed proactive behavior across Chiller6 and Pump3, examining need discovery, intervention timing, task verification, unnecessary interventions, and approval handling. I wrote the proactive behavior evaluation section of the final report and contributed the corresponding analysis to the final presentation. Performance data were handed over to teammates for analysis.
- **Kaizhuo Hu:** I was responsible for the original benchmark performance baseline and experiment dashboard integration. I documented the unchanged IBM AssetOpsBench scenario_1 direct_llm baseline, comparing prefix caching OFF and ON at concurrency 1, 4, and 8 on a Tesla T4. Across five repeats per condition, all 1,800 timed requests succeeded at the HTTP level. The Task2_Original_Baseline_Team package contains the report, figures, raw results, reproduction protocol, and limitations. Because this baseline uses a different workload from Chiller6 and Pump3, its results are reported as a separate reference rather than compared directly.
- **Chen Yang:** I conducted the cross-scenario performance and profiling analysis for Chiller6 and Pump3, comparing APC OFF/ON across concurrency levels 1, 4, and 8. I analyzed TTFT distributions, end-to-end latency, throughput, and baseline-anchored PPS to evaluate performance gains and quality trade-offs. I processed 12 GPU profiler traces, verified kernel classifications using CUDA correlation IDs and Python call stacks, and examined queueing, prefill, and decoding times to identify bottlenecks and explain performance regressions at higher concurrency. I developed reproducible analysis scripts and generated comparative figures and tables. I prepared the performance profiling, discussion, and conclusion sections for the final report and presented the corresponding findings in the final presentation.
- **Xichun Fan:** I configured the ground truth for the Pump3 scenario, including fault conditions, valid intervention windows, approval requirements, and task verification criteria. I conducted the Pump3 cache-OFF/ON experiments, collecting proactive behavior data, inference performance measurements, and GPU profiling traces. I documented the evaluation metrics and prepared the corresponding section of the final report and presentation. Performance data and profiling traces were handed over to teammates for further analysis.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HaochengLu/proactive-assetops-bench |
| Experiment-tracking dashboard (public) | [W&B — hpml-team16-dashboard-working](https://forge.coreweave.com/wandb/kh3482-columbia-university/hpml-team16-dashboard-working) |
| Final report | `deliverables/Team16_HPML_Final_Report.pdf` (to be added to [`deliverables/`](deliverables/) with the CourseWorks upload) |
| Final presentation | [`deliverables/Team16_HPML_Final_Presentation.pdf`](deliverables/Team16_HPML_Final_Presentation.pdf) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **inference** for *proactive* LLM agents that monitor industrial assets (IBM AssetOpsBench-style IoT, time-series, failure-mode and work-order tasks). A proactive agent is re-queried at every telemetry tick and each request re-sends the whole growing conversation, so time-to-first-token (TTFT) is dominated by **redundant prefill compute** over a prefix the server has already processed. We built a leakage-free, prefix-cache-friendly benchmark for this workload and used it to test whether vLLM Automatic Prefix Caching (APC) removes that prefill cost on a single T4 GPU without changing agent behavior, across concurrency 1, 4 and 8.

---

## 2. Model and Setup

- **Model:** `Qwen/Qwen2.5-7B-Instruct-AWQ` (7B, 4-bit AWQ), revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`; temperature 0, seed 42, `max_tokens` 2048, at most three decisions per tick. Local harness runs use the deterministic `MockClient` (`--backend mock`).
- **Framework:** Benchmark harness: Python 3.10+ standard library only. Serving: vLLM 0.10.2 (OpenAI-compatible server, streaming with usage), torch 2.8.0, Triton 3.4.0, transformers 4.55.2, xformers 0.0.32.post1; APC OFF vs `--enable-prefix-caching`. Pinned environment: [`experiments/pump3/environment/pip-freeze.txt`](experiments/pump3/environment/pip-freeze.txt), [`results/pump3/profiling/experiment.json`](results/pump3/profiling/experiment.json), [`experiments/chiller6/acquisition_code/alignment_lock.json`](experiments/chiller6/acquisition_code/alignment_lock.json).
- **Dataset:** Two proactive scenarios committed in this repo (MIT): **Chiller6** ([public](experiments/chiller6/scenarios/public/task_01_chiller6.scenario.json) / [GT](experiments/chiller6/scenarios/gt/task_01_chiller6.gt.json); 5 ticks, evaporator fouling with a planned-load-shift and a transient-spike distractor) and **Pump3** ([public](experiments/pump3/scenarios/public/task_02_pump3_governance_v1.scenario.json) / [GT](experiments/pump3/scenarios/gt/task_02_pump3_governance_v1.gt.json); 4 ticks, bearing wear with an approval-gated urgent shutdown and a forbidden tool). Sources for the built-in demo versions are in `raw_data/` and `scenarios/`.
- **Changes from the upstream implementation:** AssetOpsBench tasks are re-framed as proactive, time-stepped replays: observations are released per tick, tools are truncated at replay time, ground truth is physically separated from the agent, and prompts are append-only so each request's prefix is byte-identical to the previous request. GPU runs use two prompt additions ([Chiller6 patch](experiments/chiller6/environment/source_changes.patch), [Pump3 V2 prompt](experiments/pump3/acquisition_code/midpoint_prompt.py)) and a T4-compatible tile patch to vLLM's Triton `prefix_prefill` kernel ([Chiller6](experiments/chiller6/environment/prefix_prefill_patched.py), [Pump3](experiments/pump3/environment/apply_t4_patch.py)).
- **Hardware:** 1× NVIDIA Tesla T4 (15,360 MiB), Linux, for both scenarios (Pump3 host: driver 580.196.07, CUDA runtime 12.8). Harness development and footprint measurements: macOS, CPython 3.12.2, CPU only.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** vLLM with APC **off**, replaying a fixed, recorded request trace (60 requests per repeat, 5 timed repeats per configuration, concurrency C1/C4/C8). Baseline median TTFT: Chiller6 2,747 / 6,157 / 9,883 ms and Pump3 2,740 / 7,479 / 8,500 ms at C1 / C4 / C8. As a separate reference, Kaizhuo Hu measured the unchanged AssetOpsBench `scenario_1` direct_llm workload (OFF/ON, C1/C4/C8, 5 repeats, 1,800 timed requests, all HTTP-successful; different workload, not compared directly).
- **Bottleneck:** Prefill recomputation of a shared prefix. In the replayed traces, 77.0% (Chiller6) and 77.1% (Pump3) of prompt content is an exact intra-session prefix of the previous request (`cache_efficiency.theoretical_intra_session_reuse_ratio` in [`comparison_c4.json`](results/chiller6/performance/comparison_c4.json), [`compare4.json`](results/pump3/performance/compare4.json)). With APC on, vLLM reports an 82.2–82.3% GPU prefix-cache block hit rate for Chiller6, and mean queueing time per request falls from 0.72 to 0.29 s (C4) and from 5.21 to 1.74 s (C8); but mean prefill time at C8 rises from 5.58 to 9.58 s ([per_trial.csv](results/chiller6/performance/per_trial.csv), means over 5 trials). Pump3 GPU profiles agree: with APC on, the prefix-attention kernel takes 34.3% / 51.1% / 88.6% of summed GPU kernel time at C1 / C4 / C8 ([kernel summary](results/pump3/profiling/reviewed_kernel_case_summary.csv)), so at high concurrency the T4 prefix-prefill kernel itself becomes the bottleneck.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Byte-identical, append-only prompts let APC reuse KV blocks instead of recomputing prefill | Append-only prompt layout (`messages[n][:-2] == messages[n-1]`) + vLLM `--enable-prefix-caching` | ≥ 20% lower median TTFT at equal quality (`compare.py --target-ttft-reduction-pct 20`) | Chiller6 −14.3% / −26.6% / **+10.5%**; Pump3 −92.6% / −25.4% / **+27.7%** (C1 / C4 / C8). Target met at Chiller6 C4 and Pump3 C1, C4; regression at C8 in both |
| Repeating a trace re-hits KV blocks cached by repeat 0, inflating hit rates | Per-repeat prefix isolation (epoch tag in `messages[0]`, `replay.py`), APC reset after warm-up | Repeats measure real intra-repeat reuse only; low repeat-to-repeat variance | Applied in all formal replays; e.g. Pump3 C1 ON median TTFT 202.7 ± 1.1 ms (SD over 5 repeats, [summary.csv](results/pump3/performance/summary.csv)) |
| APC frees prefill compute for more concurrent work | Same as row 1, measured as throughput | Higher successful requests/s | Pump3 +42.7% / +47.9% / +48.2%; Chiller6 +2.0% / +7.3% / +5.9% (C1 / C4 / C8) |

---

## 4. Results Summary

APC OFF (baseline) vs APC ON (optimized), pooled over 300 timed requests per mode and concurrency. Values are listed as C1 / C4 / C8.

| Metric | Baseline (APC OFF) | Optimized (APC ON) | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Chiller6 median TTFT (ms) | 2,747 / 6,157 / 9,883 | 2,353 / 4,520 / 10,924 | −14.3% / −26.6% / +10.5% | [pooled_summary.csv](results/chiller6/performance/pooled_summary.csv) |
| Chiller6 P95 TTFT (ms) | 4,042 / 9,211 / 23,579 | 3,316 / 8,697 / 25,934 | −18.0% / −5.6% / +10.0% | [pooled_summary.csv](results/chiller6/performance/pooled_summary.csv) |
| Chiller6 throughput (successful req/s) | 0.135 / 0.227 / 0.254 | 0.138 / 0.243 / 0.269 | +2.0% / +7.3% / +5.9% | [pooled_summary.csv](results/chiller6/performance/pooled_summary.csv) |
| Chiller6 GPU prefix-cache block hit rate | — | 82.2% / 82.3% / 82.3% | — | [per_trial.csv](results/chiller6/performance/per_trial.csv) |
| Chiller6 baseline-anchored `PPS` | 0.707 / 0.707 / 0.707 | 0.738 / 0.739 / 0.690 | +4.3% / +4.5% / −2.5% | [C1](results/chiller6/performance/comparison_c1.json) · [C4](results/chiller6/performance/comparison_c4.json) · [C8](results/chiller6/performance/comparison_c8.json) |
| Pump3 median TTFT (ms) | 2,740 / 7,479 / 8,500 | 203 / 5,580 / 10,853 | −92.6% / −25.4% / +27.7% | [summary.csv](results/pump3/performance/summary.csv) |
| Pump3 P95 TTFT (ms) | 3,970 / 16,314 / 21,057 | 2,537 / 12,870 / 24,439 | −36.1% / −21.1% / +16.1% | [summary.csv](results/pump3/performance/summary.csv) |
| Pump3 throughput (successful req/s) | 0.108 / 0.195 / 0.221 | 0.154 / 0.289 / 0.327 | +42.7% / +47.9% / +48.2% | [summary.csv](results/pump3/performance/summary.csv) |
| Pump3 `PPS` | 0 (`Q_pro` = 0) | 0 (`Q_pro` = 0) | — (compare performance separately) | [C1](results/pump3/performance/compare1.json) · [C4](results/pump3/performance/compare4.json) · [C8](results/pump3/performance/compare8.json) |
| Behavioral parity OFF vs ON (both scenarios) | — | exact request match 1.0, action agreement 1.0 | quality parity pass at C1 / C4 / C8 | comparison JSONs above |
| Timed request success | 900 / 900 per scenario | 900 / 900 per scenario | 0 failures | [per_trial.csv](results/chiller6/performance/per_trial.csv) · [trials.csv](results/pump3/performance/trials.csv) |
| Harness peak RSS per CLI (CPU) | 13.3–19.3 MB | — | 50 MB budget | `/usr/bin/time -l python3 -m framework.<cli>` |

**Measurement method:** Fixed recorded request traces replayed by `framework.replay` with streaming TTFT; 5 timed repeats × 60 requests per cache mode and concurrency (30 timing groups, 1,800 requests per scenario); pooled percentiles over 300 requests and across-repeat mean ± SD ([Chiller6 repeat statistics](results/chiller6/performance/repeat_statistics.csv), [Pump3 trials](results/pump3/performance/trials.csv)). The Pump3 runner performs two warm-up waves before each configuration, resets APC after the ON warm-up and isolates repeat prefixes. GPU profiling ran as six separate diagnostic replays per scenario, excluded from formal timing.

**Headline result (one sentence):** On one T4 with Qwen2.5-7B-Instruct-AWQ, vLLM prefix caching cut median TTFT by 26.6% (Chiller6) and 25.4% (Pump3) at concurrency 4 and raised Pump3 throughput by up to 48%, with identical agent actions OFF vs ON. At concurrency 8, median TTFT regressed by 10.5% and 27.7% as the prefix-attention kernel came to dominate GPU time.

### Live proactive behavior

One OFF and one ON closed-loop episode for Chiller6; five OFF and one ON episode for Pump3. Within each scenario the metrics match across all episodes.

| Metric (per episode) | Chiller6 | Pump3 |
| --- | --- | --- |
| Need Discovery F1 | 1.00 | 1.00 |
| Timely Intervention | 1/1 | 0/1 (early) |
| Verified Task Success | 1/1 | 0/1 (pending verification) |
| Unnecessary Intervention | 0% (0/5 ticks) | 25% (1/4 ticks) |
| Unauthorized Attempts | N/A (no approval constraint) | 0 |
| `Q_pro` | 1.00 | 0.00 |

Evidence: Chiller6 [OFF score](results/chiller6/behavior_off/score_report.json) · [ON score](results/chiller6/behavior_on/score_report.json) · [OFF log](results/chiller6/behavior_off/run_log.jsonl) · [ON log](results/chiller6/behavior_on/run_log.jsonl); Pump3 [episode scores](results/pump3/behavior.csv) · [logs](results/pump3/behavior/). Matching metrics in these few episodes do not establish general behavioral equivalence.

### Unified metric: Proactive Performance Score

`PPS = Q_pro × √P_sys ∈ [0, 1]` (full definition: [`docs/Evaluation_Metrics.md`](docs/Evaluation_Metrics.md))

- `Q_pro`: need utility `u ∈ {1, 0.5, 0}` summed over GT needs, divided by `N + FP + U + 2A` (2× penalty for unauthorized attempts).
- `P_sys = (1 − F) / (1 + T / B)` with `T = S · √(TTFT_p50 · TTFT_p95)` (step inflation `S`). `B` is either 500 ms or, in `compare.py`, anchored to the OFF value for the same scenario and concurrency, so OFF scores 0.707 whenever `Q_pro = 1`.
- Zero action on a fault scenario gives `PPS = 0`; the square root gives quality 2:1 elasticity over speed. Example: −25% TTFT at equal quality → 0.756 (win); −60% TTFT with `Q_pro = 0.80` → 0.676 (rejected).

---

## 5. Repository Structure

```
.
├── README.md                     # this file (HPML template)
├── LICENSE                       # MIT
├── requirements.txt              # harness: no external packages; pinned GPU environment (commented)
├── spec.md                       # v3.0 protocol, field contracts and JSON schemas
├── docs/
│   ├── Evaluation_Metrics.md     # behavior, inference and PPS metric definitions
│   └── README_ZH.md              # Chinese framework guide (all CLI flags, scenario authoring)
├── framework/                    # benchmark harness, Python stdlib only
│   ├── convert.py  validate.py   # CLI 1-2: raw data -> scenarios/{public,gt}; leakage checks
│   ├── run.py      score.py      # CLI 3-4: time-stepped closed-loop replay; offline GT scoring + PPS
│   ├── export.py   replay.py     # CLI 5-6: fixed request trace; concurrent session-ordered load replay
│   ├── compare.py                # CLI 7: APC OFF vs ON report, behavioral parity, anchored PPS
│   └── client.py  prompt.py  tools.py
├── experiments/
│   ├── chiller6/                 # acquisition code, prompt + T4 kernel patches, scenario, reproduction guide
│   └── pump3/                    # V2 runner, profiling collector, environment, scenario, verify.py
├── results/
│   ├── chiller6/                 # behavior logs/scores, 1,800-request timing, OFF/ON comparisons
│   ├── pump3/                    # behavior, timing, comparisons, GPU kernel profiling summaries, figures
│   └── figures/                  # harness PPS and peak-RSS figures
├── raw_data/  scenarios/         # built-in demo scenario sources and converted scenarios
├── scripts/quickstart.sh         # runs all 7 CLIs end to end on the built-in scenarios
├── tests/test_pipeline.py        # 10 unittest cases
└── deliverables/                 # final report and presentation
```

Raw GPU traces and full server logs are held outside Git; their checksums are in [`results/pump3/profiling/trace_index.json`](results/pump3/profiling/trace_index.json) and provenance notes in [`results/chiller6/README.md`](results/chiller6/README.md).

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/HaochengLu/proactive-assetops-bench.git
cd proactive-assetops-bench
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                      # no-op: harness is stdlib only
```

**Requirements:** Python 3.10+ for the harness and offline verification. GPU runs: 1× NVIDIA T4 (16 GB), Linux, and the pinned environment in [`experiments/pump3/environment/pip-freeze.txt`](experiments/pump3/environment/pip-freeze.txt) (vLLM 0.10.2, torch 2.8.0) plus the T4 kernel patch.

### 6.2 Data

All scenarios are committed. To regenerate and validate the built-in demo scenarios:

```bash
python3 -m framework.convert  --raw-dir raw_data --out-dir scenarios
python3 -m framework.validate --scenarios-dir scenarios/public --gt-dir scenarios/gt
```

The exact GPU scenarios are in `experiments/chiller6/scenarios/` and `experiments/pump3/scenarios/`.

### 6.3 Baseline and Optimized Runs

- **Chiller6:** follow [`experiments/chiller6/README.md`](experiments/chiller6/README.md) (pinned upstream commit `7902d63`, prompt patch, T4 kernel). Preflight, then full OFF/ON × C1/C4/C8 acquisition:

  ```bash
  python "$chiller6_archive/acquisition_code/run_complete.py" --repo "$chiller6_checkout" --prepare-report-env --check-only
  python -u "$chiller6_archive/acquisition_code/run_complete.py" --repo "$chiller6_checkout"
  ```

- **Pump3:** follow [`experiments/pump3/README.md`](experiments/pump3/README.md) (GPU acquisition section). After setting up the working directory and environment as described there:

  ```bash
  (cd "$HOME/pump3_gcp" && python apply_t4_patch.py)      # T4 prefix_prefill tile patch
  (cd "$HOME/pump3_formal_v2" && python run_v2.py --off-only)   # APC OFF
  (cd "$HOME/pump3_formal_v2" && python run_v2.py)              # APC ON (reuses OFF results)
  ```

- **Any OpenAI-compatible endpoint** with the generic harness (start vLLM without / with `--enable-prefix-caching`):

  ```bash
  python3 -m framework.run --scenarios-dir scenarios/public --backend vllm \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct-AWQ --cache-mode off --out-dir outputs/off
  python3 -m framework.export --log outputs/off/run_log.jsonl \
    --out-requests outputs/off/replay_requests.jsonl --out-actions outputs/off/exported_actions.jsonl
  python3 -m framework.replay --requests outputs/off/replay_requests.jsonl --backend vllm \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --cache-mode on --concurrency 4 --warmup-sessions 2 --repeats 5 --out outputs/replay_on_c4.json
  ```

### 6.4 Evaluation

Offline, no GPU needed:

```bash
python3 experiments/pump3/verify.py   # recomputes 6 Pump3 behavior scores, 3 OFF/ON comparisons, 30 trials, 6 kernel shares
```

For new runs, `framework.score` scores a run log against hidden GT and `framework.compare` produces the OFF vs ON report with behavioral parity and anchored `PPS` (full flags in [`docs/README_ZH.md`](docs/README_ZH.md) §6–7).

### 6.5 Profiling

GPU kernel profiling is a separate diagnostic pass (one 10 s window per mode and concurrency, excluded from formal timing):

```bash
(cd "$HOME/pump3_formal_v2/profiling" && python collect.py && python review.py)
```

The reviewer verifies trace checksums and links GPU kernels to Python launches via CUDA correlation IDs ([evidence](results/pump3/profiling/kernel_source_evidence.json)). Chiller6 profiling is part of `run_complete.py`. Harness memory: `/usr/bin/time -l python3 -m framework.<cli> …`.

### 6.6 Quickstart: Headline Result

On any laptop (about 2 s, no GPU), these commands run the test suite, run the full 7-CLI pipeline, and re-verify the recorded Pump3 GPU results:

```bash
python3 -m unittest discover -s tests -v   # 10/10 tests pass
bash scripts/quickstart.sh                 # 7 CLIs end to end; prints Q_pro, PPS, prefix reuse
python3 experiments/pump3/verify.py        # re-derives the Pump3 TTFT table in Section 4
```

**Checkpoints:** not needed; the model is pulled from Hugging Face at the pinned revision.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/kh3482-columbia-university/hpml-team16-dashboard-working
- **Platform:** Weights & Biases (CoreWeave)
- **Run tags:** baseline = APC `off`, optimized = APC `on`, at concurrency 1 / 4 / 8; for Pump3 comparisons choose `Pump3` and `timed-trials` and read the pooled fields.
- **Static export:** the pooled tables behind the dashboard are committed in [`results/chiller6/performance/`](results/chiller6/performance/) and [`results/pump3/performance/`](results/pump3/performance/).

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** For each scenario and concurrency, `framework.compare` replays the same recorded requests OFF and ON and checks that requests match exactly (rate 1.0) and agent actions agree (rate 1.0), and that need discovery, verified successes, unnecessary interventions and unauthorized attempts do not regress (`quality_parity_pass = true` in all six comparisons). `framework.validate` statically rejects label columns, threshold leakage in the system prompt and invalid references; the 10 unit tests cover the harness, scoring, replay and compare logic.

**Observations:**

- **Same reuse, very different gains:** both traces have about 77% reusable prefix, yet at C1 Pump3 median TTFT drops 92.6% (2,740 → 203 ms) while Chiller6 drops 14.3%; Chiller6 prefill time per request barely moves (2.78 → 2.62 s) despite an 82% block hit rate, so on the T4 the cached-prefix attention path is not cheap.
- **Throughput rises even when TTFT does not:** Pump3 throughput improves by 43–48% at every concurrency, including C8 where median TTFT gets worse.
- **Concurrency 8 regresses on the T4:** median TTFT rises 10.5% (Chiller6) and 27.7% (Pump3). With APC on, the patched prefix-attention kernel grows from 34.3% to 88.6% of summed GPU kernel time between C1 and C8 ([kernel mix](results/pump3/profiling/kernel_mix.png)), so cached-prefix attention becomes the bottleneck under load.
- **`PPS` keeps speed honest:** Chiller6 anchored `PPS` rises 0.707 → 0.739 at C4 but falls to 0.690 at C8. Pump3 intervenes early and stays pending verification (`Q_pro = 0`), so `PPS = 0` in both modes, as designed: a fast agent that does the wrong thing earns nothing, and performance is compared separately.
- **Trade-offs:** APC costs GPU memory for cached blocks and, on the T4, requires a patched Triton kernel; repeat isolation removes cross-repeat cache sharing by design so hit rates are not inflated.
- **What did not work:** APC at C8 on a T4 (TTFT regression in both scenarios). Per-request `cached_tokens` were not returned by the server in these runs, so Pump3 cache efficiency is reported as theoretical prefix reuse; Chiller6 uses vLLM's server-side block hit rate instead.

![Pump3 TTFT across repeats, APC OFF vs ON](results/pump3/figures/error_bars.png)

![GPU kernel duration shares, six diagnostic windows](results/pump3/profiling/kernel_mix.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Google Antigravity coding agents (Gemini / Claude models) — Haocheng Lu | Code review and audit suggestions, debugging help, test scaffolding, README formatting and slide layout | `framework/`, `tests/test_pipeline.py`, `scripts/quickstart.sh`, `README.md`, `docs/README_ZH.md`, `results/figures/` | Read and revised every change, re-ran the 10 unit tests and the full 7-CLI pipeline, re-measured RSS and prefix reuse by hand |
| ChatGPT — Ran Tao | Assistance with experiment setup and debugging, interpretation of logs and metrics, drafting code and formatting slides | `experiments/chiller6/`, `results/chiller6/README.md`, proactive behavior evaluation, presentation content, README contributions | Reviewed experiment outputs and scoring records, checked reported values against the results |
| Skydive — Kaizhuo Hu | Organizing existing baseline outputs and drafting the baseline report and presentation section (no new experiments) | Task2_Original_Baseline_Team package, baseline report/presentation section | Checked against the recorded baseline outputs |
| ChatGPT and Codex — Chen Yang | Assistance with code scaffolding, performance data analysis, report drafting and integration, and LaTeX formatting of tables and figures | Cross-scenario profiling scripts, performance results, discussion, conclusion, and final report | Cross-checked reported metrics against recorded experiment outputs, recomputed latency and throughput statistics, verified kernel classifications using CUDA correlation IDs, and reviewed the compiled report against the original results and presentation |
| ChatGPT and Codex — Xichun Fan | Help with Pump3 setup, debugging and verification code, interpreting profiling results, and drafting metric explanations, report text, slides, speaker notes and Q&A | `experiments/pump3/`, `results/pump3/`, `docs/Evaluation_Metrics.md`, `README.md`, report and presentation | The offline verification script checked six behavior scores, 30 replay trials and six kernel summaries against saved artifacts. |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team16_2026hpml,
  title  = {Proactive AssetOpsBench: Prefix-Cache-Aware Benchmarking of Proactive LLM Agents on vLLM},
  author = {Lu, Haocheng and Tao, Ran and Hu, Kaizhuo and Yang, Chen and Fan, Xichun},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/HaochengLu/proactive-assetops-bench}
}
```

**Contact:** open a GitHub Issue or email hl4072@columbia.edu.
