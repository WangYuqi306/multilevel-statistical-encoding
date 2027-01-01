# Encoding-width comparison on MQ02 hardware

This experiment runs the four encoding architectures of the simulator
comparison (see [width_comparison.md](width_comparison.md)) on the LQCloud
MQ02 processor. It has two stages: a readout diagnostic that validates the
qubit mapping, and the benchmark itself. Both record every submitted task
in a journal so that each result can be traced back to its task.

Run all commands from the repository root in an environment with the
LQCloud SDK and credentials.

## Stage 1: Readout diagnostic

`scripts/verify_width_hardware_mapping.py` measures how the candidate
device qubits respond in the basis states before the benchmark uses them.
It runs 41 single circuits of 500 shots each (20500 circuit-shots) on the
candidate pool of physical qubit IDs 0 to 14. Each residue position uses
the first IDs of its group of five. Tasks are not retried automatically.

The diagnostic passes when, in every circuit, the expected bitstring is
the unique mode, every logical qubit set to one is read as one in at least
80% of the shots, and every other logical qubit is read as one in at most
20% of the shots.

```powershell
python -m pytest -q test/test_width_mapping.py
python scripts/verify_width_hardware_mapping.py --output results/width/mq02_diagnostic --dry-run
python scripts/verify_width_hardware_mapping.py --output results/width/mq02_diagnostic --execute
python scripts/verify_width_hardware_mapping.py --output results/width/mq02_diagnostic --audit-only
```

`--dry-run` builds all circuits without contacting the SDK or writing
output. `--execute` submits the tasks. `--audit-only` reanalyses the
journal without submitting tasks. `--reference-layout` takes 15
comma-separated device qubit IDs; use the same arguments for the audit and
for resuming. `--shots` is fixed to 500.

The validated mapping is written only when the audit passes. It describes
the logical readout at the time of the diagnostic. The benchmark of stage
2 requires this directory and checks the hashes of its files.

### Output files

`diagnostic_manifest.json`, `diagnostic_plan.json`, `software.json`,
`hardware_tasks.jsonl`, `checkpoint.json`, `raw_counts.json`,
`diagnostic_summary.csv`, `qubit_readout_summary.csv`,
`response_matrix_{1,2,3,5}q.csv`, `audit_summary.json` and
`validated_mapping.json`.

A successful audit reports `expected=41`, `completed=41`, an empty list of
ambiguous tasks, `complete=true` and `passed=true`. `raw_counts.json`
holds the normalized logical counts; the SDK counts before normalization
are in the journal.

The diagnostic that the benchmark was validated against is stored in
`configs/diagnostic/`.

### Resume

Resume with `--execute --resume` and the same output directory, source
files and software versions. The journal is authoritative: every intent
is written before its submission, and a record that is incomplete or
failed blocks the resume. Do not delete journal entries to retry a task;
reconcile its status with the provider instead. A `.execution.lock` left
behind by a crash may be removed only after confirming that no process is
running.

## Stage 2: Benchmark

The experiment is defined in
`configs/encoding_width/width_hardware_protocol_mq02.json` and runs
through `scripts/run_width_hardware_comparison.py`; each block is executed
by `benchmark_width_hardware.py`. Three rounds of four architectures are
run in a different order each. Every block takes a fresh isolated
calibration of 2000 shots per circuit, followed by independent
20-amino-acid test batches at 100, 500, 1000 and 2000 shots, with three
positions and one trial per setting. HC is the primary decoder; EC and
fixed are references. In total the experiment runs 1401 circuits and
1746000 circuit-shots; the pilot runs 467 circuits and 582000 shots.

The driver verifies that the diagnostic directory matches the hash
recorded in the protocol.

```powershell
python -m pytest -q test/test_benchmark_width_hardware.py test/test_width_hardware_comparison.py
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --dry-run
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --pilot --execute
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --audit-only
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --resume --execute
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --audit-only
python scripts/run_width_hardware_comparison.py --output results/width/mq02_benchmark --status
```

`--dry-run` initializes the experiment manifest and plan and runs the
offline checks of all twelve blocks. `--pilot` runs the four blocks of the first round.
`--resume` continues the experiment and requires the pilot acceptance
receipt. `--audit-only` reanalyses the recorded data. `--status` reports
the result of the last audit.

Use one output directory throughout. Do not change the checkout, the
source files, the line endings, the Python environment or the diagnostic
files while the experiment runs; the resume and the audit compare byte
hashes of the source and fail when they differ. Do not run
`benchmark_width_hardware.py` on its own while the batch driver is running.

Completed blocks are replayed from their journal and their saved results
are compared with the recomputed ones. Task IDs are checked for duplicates
before each block and after the experiment. A duplicate found after a
submission stops the experiment.

### Single blocks

`benchmark_width_hardware.py` runs one block. The four architectures take
140, 110, 107 and 110 circuits (192000, 132000, 126000 and 132000
circuit-shots) per block.

```powershell
python benchmark_width_hardware.py --scheme 3q3p --block 0 --mapping configs/diagnostic/validated_mapping.json --output results/width/mq02_blocks/round_01/3q3p --dry-run
python benchmark_width_hardware.py --scheme 3q3p --block 0 --mapping configs/diagnostic/validated_mapping.json --output results/width/mq02_blocks/round_01/3q3p --execute
python benchmark_width_hardware.py --scheme 3q3p --block 0 --mapping configs/diagnostic/validated_mapping.json --output results/width/mq02_blocks/round_01/3q3p --resume --execute
python benchmark_width_hardware.py --scheme 3q3p --block 0 --mapping configs/diagnostic/validated_mapping.json --output results/width/mq02_blocks/round_01/3q3p --audit-only
```

Use one output directory per block. Pass the validated mapping explicitly
with `--mapping configs/diagnostic/validated_mapping.json`; without it the
script looks for the diagnostic in the results directory.

### Output files

The experiment directory holds `experiment_manifest.json`,
`block_plan.csv`, `experiment_checkpoint.json`, `execution_log.jsonl`,
`audit_summary.json`, `block_summary.csv`, `resource_summary.csv` and,
after the pilot audit, `pilot_acceptance.json`. Each block is stored under
`blocks/round_<NN>/<scheme>/` with `block_manifest.json`, `software.json`,
`hardware_tasks.jsonl`, `run.json` and `summary.csv`. Partial reports
count completed blocks only.
