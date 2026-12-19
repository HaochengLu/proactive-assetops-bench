# Evaluation metrics

We score agent behavior in closed-loop runs and measure serving performance by replaying fixed requests with automatic prefix caching (APC) off and on. A **tick** is one simulated observation step.

## Proactive behavior

| Metric | Scoring rule |
|---|---|
| Need Discovery F1 | Match reports to visible needs by asset and fault type. Unmatched reports are false positives (FP). Compute micro-F1 across reports and ground truth. |
| Timely Valid Intervention | Classify each need as early, timely, late or missed. A timely action must succeed in the valid window with an allowed tool and visible evidence. An early intervention takes precedence. |
| Verified Task Success | Check required tool calls, order and final state. A successful tool call may leave a task pending verification if required checks are missing. Only verified needs count as completed. |
| Unnecessary Intervention Rate | Divide the number of ticks with unnecessary, unsupported or repeated interventions ($U$) by all ticks. Count each tick once. |
| Unauthorized Attempts ($A$) | Count each permission denial. Use N/A for scenarios without permission checks. |

## Inference performance

- **TTFT (ms)** measures time to the first token. We report P50 ($L_{50}$), P95 ($L_{95}$) and P99. **Request latency** (P50, P95) includes generation through completion.
- **Throughput** counts successful requests per second. **Failure rate ($F$)** is the fraction of timed requests that fail.
- **Step inflation ($S$)** is the number of model calls per tick averaged over the closed-loop run.

## Proactive Performance Score (PPS)

For each need, assign $u_i=1$ for correct discovery, timely intervention and verified completion, $0.5$ for any other verified completion or timely intervention pending verification, and $0$ otherwise.

$$
Q=\frac{\sum_{i=1}^{N}u_i}{N+\mathrm{FP}+U+2A}
$$

$N$ counts actual needs and $\mathrm{FP}$ counts false reports. With no needs, use 1 for both the numerator and the denominator before penalties.

$$
T=S\sqrt{L_{50}L_{95}},\qquad P=\frac{1-F}{1+T/B},\qquad \mathrm{PPS}=Q\sqrt{P}
$$

$T$ estimates first-token delay across calls and excludes full generation and tool execution. Both modes share budget $B$, either 500 ms or $T_{\mathrm{OFF}}$ for the same scenario and concurrency. When $Q=0$, compare performance separately because PPS stays zero.

[Behavior scoring](https://github.com/HaochengLu/proactive-assetops-bench/blob/7902d637ba8f7c300d52d338b9fd19b4921967f0/framework/score.py#L289-L477) · [Request replay](https://github.com/HaochengLu/proactive-assetops-bench/blob/7902d637ba8f7c300d52d338b9fd19b4921967f0/framework/replay.py#L235-L256) · [PPS comparison](https://github.com/HaochengLu/proactive-assetops-bench/blob/7902d637ba8f7c300d52d338b9fd19b4921967f0/framework/compare.py#L244-L277)
