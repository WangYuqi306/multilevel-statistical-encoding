# Day 3B-2B — matched width Aer experiment

Base: ba42999. Four architectures, two conditions, ten independent calibration blocks per cell. Each block uses one calibration batch (2000 shots per circuit) and four independently sampled 20-label panels (100, 500, 1000, 2000 shots). Three replicated residue positions. HC primary; EC and fixed reference. No parameter optimization. Identity is a formal reference despite the historical driver metadata label. 5Q+basis is outside this protocol.

## Run (PowerShell, repository root)

```powershell
python -m pytest -q test/test_width_comparison.py
python -m pytest -q test/
$protocol = 'configs/encoding_width/width_comparison_protocol.json'
$out = 'results/width/day3b2b'
python scripts/run_width_comparison.py --protocol $protocol --output $out --dry-run
python scripts/run_width_comparison.py --protocol $protocol --output $out --pilot
```

Dry-run expects 80 blocks, 320 groups, 400 jobs, 2940 calibration circuits, 6400 test circuits, 11640000 circuit-shots. Pilot expects 8 passed, 0 failed, complete=false. Inspect audit_summary.json before continuing. Pilot acceptance is integrity only, never recovery performance.

```powershell
python scripts/run_width_comparison.py --protocol $protocol --output $out --resume
python scripts/run_width_comparison.py --protocol $protocol --output $out --audit-only
```

Final audit must report 80 passed, no missing/failed, complete=true. Audit-only before full completion deliberately returns nonzero. Do not run concurrent drivers on the same output. Resume reaudits existing blocks and refuses corrupt or incomplete folders; archive a failed folder outside blocks before retrying the same planned seed. Preserve execution logs. A changed commit, source hash, configuration byte hash, protocol or dependency version requires a new output directory. Commit the four files before pilot; do not commit between pilot and full run. Predicted job seeds are reconstructed from the existing backend rule, not independently observed. The canonical configuration hash permits line-ending differences at initial setup; byte hash remains fixed within a run. Exact centroid/metric comparisons require the same numerical environment.

The driver does not modify existing source files. Historical reference file and Day 3B-1A CSV comparisons remain separate checks. Statistical inference and 95% threshold/resource analysis are deferred to Day 3B-2C; retain block structure. No hardware execution.
