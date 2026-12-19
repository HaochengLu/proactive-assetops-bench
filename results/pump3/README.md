# Pump3 evidence · Xichun Fan

[Reproduction and offline checks](../../experiments/pump3/) · [Scoring rules](../../docs/Evaluation_Metrics.md) · [Public runs](https://forge.coreweave.com/wandb/kh3482-columbia-university/hpml-team16-dashboard-working)

| Scope | Evidence | Unit |
|---|---|---|
| Live decisions | [Episode scores](behavior.csv) and [logs](behavior/) | Five OFF runs and one ON check, each with four observation ticks and six calls |
| Formal replay | [Pooled summary](performance/summary.csv), [trials](performance/trials.csv), [request depth](performance/by_depth.csv) | Five repeats per cache mode and concurrency, 60 requests per repeat |
| Paired comparisons | [C1](performance/compare1.json), [C4](performance/compare4.json), [C8](performance/compare8.json) | Fixed and anchored PPS, matching the first live episode in each mode to replay timings |
| GPU diagnostics | [Kernel shares](profiling/reviewed_kernel_case_summary.csv), [categories](profiling/reviewed_kernel_categories.csv), [windows](profiling/profile_window_review.json), [device samples summarized](profiling/resources/) | Six additional replays excluded from formal timing |

The [fixed input](performance/fixed.jsonl) contains five recorded OFF trajectories. The corresponding prompts matched across all five. Two clone tags expand these recordings to ten sessions per repeat. C1, C4 and C8 limit concurrent client sessions. Pooled percentiles combine 300 requests per setting. Error bars in the [repeat plot](figures/error_bars.png) show one sample standard deviation across five repeats. Missing cache counters indicate unavailable measurements.

| Concurrency | P50 TTFT OFF → ON (ms) | Successful requests/s OFF → ON |
|---|---:|---:|
| [C1](performance/compare1.json) | 2,740.443 → 202.589 | 0.1082 → 0.1545 |
| [C4](performance/compare4.json) | 7,479.104 → 5,579.985 | 0.1953 → 0.2888 |
| [C8](performance/compare8.json) | 8,499.788 → 10,853.142 | 0.2205 → 0.3268 |

Throughput uses successful requests divided by total replay time from the [pooled summary](performance/summary.csv). For W&B comparisons choose `Pump3` and `timed-trials` and read the pooled fields. Resource samples for Pump3 come from diagnostic replays only.

The [kernel chart](profiling/kernel_mix.png) uses summed GPU kernel durations within each sample. [Correlation evidence](profiling/kernel_source_evidence.json) records how prefix attention was identified. [Checksums](profiling/trace_index.json) identify the six raw traces held outside Git.

![GPU kernel duration shares for six diagnostic windows](profiling/kernel_mix.png)
