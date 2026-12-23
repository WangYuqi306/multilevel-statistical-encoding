# Day 3B-2A

Candidate integration based on archived benchmark_width.py; verify against local commit 64182ae before replacing. Preserve your existing config if its metadata differs; gate_order must match the structured schema.

Run `python -m pytest -q test/test_width_config.py test/test_width_config_integration.py` then `python -m pytest -q test/`.

PowerShell smoke tests (not publication data):

```powershell
foreach ($s in @("1q20p","2q5p","3q3p","5qbinary")) {
  python benchmark_width.py --scheme $s --condition identity --test-shots 100 --cal-shots 2000 --seed 20260907 --output results/width/day3b2a_smoke
  if ($LASTEXITCODE -ne 0) { throw "identity failed" }
  python benchmark_width.py --scheme $s --condition post-encoding --width-config configs/encoding_width/prespecified_post_encoding_parameters.json --test-shots 100 --cal-shots 2000 --seed 20260907 --output results/width/day3b2a_smoke
  if ($LASTEXITCODE -ne 0) { throw "post-encoding failed" }
}
```

Expected calibration circuits: 60,30,27,30; test circuits: 20 each. Check run.json hashes and counts. Legacy --layers remains supported without --condition. No hardware or batch runner changes. Historical source hashes and Day3B1A centroid CSV must still be checked before formal runs.
