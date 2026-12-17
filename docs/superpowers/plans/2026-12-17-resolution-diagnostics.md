# Resolution diagnostics, experiments 3.5 and 4

Run from the project root in the fastvlm environment. These are paired diagnostics of a frozen model. Never use GT geometry, signed margins or hindsight choices as deployable predictions.

## 3.5 — existing E3 shards, CPU only

1. Test overlapping boxes, clipped boxes, missed targets, rescue overlap and CE decomposition in `tests/test_resolution_diagnostics.py`.
2. Implement the common geometry in `scripts/resolution_geometry.py` and read validated E3 shards in `scripts/ablation/check_resolution35.py`. Stratify gains within each split by target inclusion and visible box union area projected into the 400-cell grid. Report full-box and centre inclusion separately. Projected area is a continuous proxy, not a count of active tokens. Use the existing image bootstrap for paired gains.
3. Check both splits and require the requested mode. For single-letter MC, split vocabulary CE into conditional option CE and the negative log probability assigned to all valid letters. Report recoveries and regressions vs single, overlapping rescues and hindsight MC ceilings. VisCoT has CE only.

Use the saved pointer from the earlier cluster session if available. Otherwise set `D3` to the directory containing `mode`, `world` and `rank-*.json`, for example `/data/oss_bucket_0/wangziyi/vldat_experiments/sa1b_ldat/ablation/resolution3_v1/<run-id>`. E3 does not create a pointer automatically.

```bash
set -o pipefail
D3=${D3:-$(cat /tmp/ablation/resolution3.last)} &&
test -f "$D3/mode" &&
python scripts/ablation/check_resolution35.py "$D3" --expect full | tee /tmp/ablation/resolution35.txt
```

## 4 — centre and extent interventions

1. Test mixed-centre windows, edge handling, paired interaction signs, real tiny-model scores, checker rejection and cluster launch. Run `python -m pytest -q tests/test_resolution*.py` and the project suite before committing.
2. Extend `scripts/resolution_probe.py` with an opt-in factorial mode. Recompute all controls together because E3 lacks a question/answer digest. Hold the LR preview, question, prompt and 20×20 second grid fixed within each pair. A is the tight GT union. D is the unchanged E3 CenterNet union. B uses A's centre and D's size. C uses D's centre and A's size. E doubles A's sides. F halves D's sides after union. Cap oversized sides and translate inward to preserve size. Report both all rows and unchanged-geometry subsets. Only D and F are label-free crop policies.
3. Verify exact geometry, token budgets, finite scores, repeated views and both splits with `scripts/ablation/check_resolution4.py`. Report paired LR, native and native-minus-LR effects with 95% image bootstrap intervals. Positive gains favour the first arm in comparisons. B−D and A−C measure centre correction, C−D and A−B measure size correction. A−B−C+D measures interaction. Interpret groups as exploratory. PASS checks integrity, not effect size.

```bash
CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 SMOKE=1 bash scripts/ablation/resolution4.sh &&
python scripts/ablation/check_resolution4.py "$(cat /tmp/ablation/resolution4.smoke.last)" --expect smoke &&
CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 SMOKE=0 bash scripts/ablation/resolution4.sh &&
python scripts/ablation/check_resolution4.py "$(cat /tmp/ablation/resolution4.last)" --expect full
```

Smoke runs use eight questions per split, full runs use 400. Pointers are updated only after validation and successful full archival where applicable. The log and full archive paths are printed by the launcher. To use multiple GPUs, match the elastic allocation, visible devices and EVAL_NPROC.
