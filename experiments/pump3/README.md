# Pump3 · Scenario B · Xichun Fan

Pump3 V2 uses the [public observation stream](scenarios/public/) and [hidden evaluation rules](scenarios/gt/). The original run used the [team framework at 7902d63](https://github.com/HaochengLu/proactive-assetops-bench/tree/7902d637ba8f7c300d52d338b9fd19b4921967f0/framework) with [the V2 prompt](acquisition_code/midpoint_prompt.py). See the [evidence directory](../../results/pump3/) and [metric definitions](../../docs/Evaluation_Metrics.md).

## Verify recorded results locally

Run from the repository root with Python 3.10+ and the standard library.

```bash
python3 experiments/pump3/verify.py
```

This recomputes all six live scores and three OFF/ON comparisons, checks the fixed input hash, reconciles pooled TTFT and throughput with the recorded replay reports, and recomputes the six kernel shares from their category table. It does not launch a model.

To regenerate the timing plots, install Matplotlib (tested with 3.10.3) and run from the repository root.

```bash
repo="$PWD"
work=$(mktemp -d)
cp -R results/pump3/performance "$work/results"
cp -R results/pump3/behavior/. "$work/results/"
(cd "$work" && python3 "$repo/experiments/pump3/acquisition_code/analyze.py")
echo "$work/results/analysis"
```

The original plotter uses the rounded framework RPS. Use the archived CSV fields `rps_pooled` and `rps_exact` for numerical comparisons.

## GPU acquisition

Use a fresh Linux T4 environment. The original scripts assume the following home-directory layout. Run these commands from the repository root on an isolated GPU host with those paths unused. The tile patch checks the exact vLLM source hash before modifying the isolated installation. Use `apply_t4_patch.py --restore` there to reverse it.

```bash
set -eu
x="$PWD/experiments/pump3"
w="$HOME/pump3_formal_v2"
g="$HOME/pump3_gcp"
mkdir "$w" "$g"
cp -R framework "$w/"
cp -R "$x/scenarios" "$w/pump3"
cp -R "$x/acquisition_code/." "$w/"
cp "$x/environment/"* "$g/"
python3 -m venv "$g/.venv"
source "$g/.venv/bin/activate"
python -m pip install -r "$g/pip-freeze.txt"
(cd "$g" && python apply_t4_patch.py)
(cd "$w" && python run_v2.py --off-only)
(cd "$w" && python run_v2.py)
```

Use the same working directory for both modes. The second invocation reuses the completed OFF results. The recorded experiment ran the two modes in separate VM sessions. The launcher binds to localhost and pins model and tokenizer revisions. See [versions and hashes](../../results/pump3/profiling/experiment.json). The original runner performs two warm-up waves before each replay configuration, resets APC after ON warm-up and isolates repeat prefixes.

## Independent profiling

For the six diagnostic runs, use the same prepared GPU environment. The collector requires the exact archived request file and the patched kernel. Start from the repository root. If a new live run produced a different workload, use a separate fresh working directory with the archived file at the expected path.

```bash
source "$HOME/pump3_gcp/.venv/bin/activate"
w="$HOME/pump3_formal_v2"
mkdir -p "$w/results"
cp -n results/pump3/performance/fixed.jsonl "$w/results/"
cmp results/pump3/performance/fixed.jsonl "$w/results/fixed.jsonl"
(cd "$w/profiling" && python collect.py && python review.py)
```

The collector writes one PyTorch trace per mode and concurrency under `profiling/package/cases/`. The reviewer verifies each trace checksum and links candidate GPU kernels to Python launches. [Archived summaries](../../results/pump3/profiling/) cover one sampled window per condition. Full raw traces are omitted from Git.
