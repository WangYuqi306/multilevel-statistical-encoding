# Day 3C-2B — frozen MQ02 batch protocol

Base: a6dc2a0, revision-experiments. No changes to existing files. Run from repository root in tqeb. The protocol is fixed to three rounds, four schemes, post-encoding only, 2000 calibration shots and independent 100/500/1000/2000 test shots. 1401 circuits, 1746000 circuit-shots; pilot 467 circuits, 582000 shots. No performance-based exclusion. The 95% threshold is an analysis target, not an integrity gate.

PowerShell:

```powershell
python -m pytest -q test/test_width_hardware_comparison.py
python -m pytest -q test/
$out = 'results/width/day3c2b_mq02'
python scripts/run_width_hardware_comparison.py --output $out --dry-run
# Only after local tests, dry-run and Git commit are accepted:
python scripts/run_width_hardware_comparison.py --output $out --pilot --execute
python scripts/run_width_hardware_comparison.py --output $out --audit-only
# Only after pilot audit and review:
python scripts/run_width_hardware_comparison.py --output $out --resume --execute
python scripts/run_width_hardware_comparison.py --output $out --audit-only
python scripts/run_width_hardware_comparison.py --output $out --status
```

Dry-run initializes the experiment manifest and plan, and invokes all twelve offline block preflights on first initialization. Use the same output directory throughout. Status reads the last audit, not live cloud state. Pilot can be continued with the same pilot command after a clean interruption. Resume requires an independent pilot acceptance receipt. Completed blocks are replayed from raw journal and their saved run compared with recomputed results; existing receipts are checked before any regeneration. Global task IDs are checked before each block and after completion (not during individual SDK submissions). A duplicate detected after submission halts the experiment; it cannot undo consumed shots. Partial valid blocks are resumed via the single-block entry. Ambiguous tasks, malformed journals, stale locks, or changed files require manual investigation; never delete journal entries or blindly retry. Do not run the standalone block entry concurrently with the batch driver. Locks are cooperative and stale locks require confirming no process is alive before removal. Do not change checkout, source files, line endings, Python environment, or diagnostic files during the experiment. Source hashes are byte hashes. Keep original result directories and back them up. Receipts detect accidental changes, not adversarial rewriting of all files. No provider-side physical mapping or shot-event verification is claimed. The batch driver does not recover unknown provider task IDs automatically.

Outputs: experiment_manifest.json, block_plan.csv, experiment_checkpoint.json, execution_log.jsonl, audit_summary.json, block_summary.csv, resource_summary.csv, pilot_acceptance.json (after independent audit), and blocks/round_XX/scheme/. Partial report counts completed blocks only; submitted task count may include incomplete blocks. Pilot audit acceptance is integrity-only. No hardware calls are made by the unit tests.
