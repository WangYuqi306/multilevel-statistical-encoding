# Controlled longitudinal-bias encoding

`benchmark_bias.py` runs the controlled longitudinal-bias experiment. It
prepares each codeword, applies the digital bias evolution, and then executes
the post-encoding rotation layers before measurement. The bias
is switched off (OFF) and on (ON) in two otherwise identical conditions, so
the effect of the bias on recovery can be measured on the same device.

## Parameters

OFF and ON share the same transverse drive and differ only in the
longitudinal term: `--b 0` and `--b 1`. The evolution time is
`--tau 0.09817477042468103` (pi/32 rad). With three positions and the
20-amino-acid codebook, each condition runs 27 calibration circuits and 20
test circuits at 2000 shots each. The two conditions together take 94
circuits and 188000 circuit-shots.

The rotation layers are given by `--layers configs/post_encoding_3q_v4_large.json`.

## Dry run

A dry run builds the circuits and reports their counts without contacting
any backend:

```powershell
python benchmark_bias.py --backend lqcloud_mq02 --profile pair --tau 0.09817477042468103 --b 1 --positions 3 --labels 20aa --layers configs/post_encoding_3q_v4_large.json --lqcloud-layout 0,1,2,3,4,5,6,7,8 --cal-shots 2000 --test-shots 2000 --trials 1 --output results/bias/lqcloud_mq02_block1 --dry-run
```

It reports 54 calibration circuits, 40 test circuits and 188000
circuit-shots.

## Readout preflight (LQCloud)

Before the paired experiment, check the readout order and the qubit mapping
of the device with eleven basis-state circuits: all zeros, nine one-hot
states and all ones. Each circuit runs 200 shots, 2200 circuit-shots in
total. The preflight passes when the expected bitstring is the unique mode
of every circuit and every logical qubit is read correctly in more than
50% of the shots.

```powershell
python scripts/verify_lqcloud_readout.py --backend lqcloud_mq02 --layout 0,1,2,3,4,5,6,7,8 --shots 200 --output results/diagnostics/lqcloud_mq02.jsonl --execute
```

Without `--execute` the script only checks the configuration. The output
file must not already exist; use a new file name to repeat the preflight.

## Hardware run

Hardware submission requires `--execute`. The LQCloud backend needs an
explicit `--lqcloud-layout` and the `pair` profile.

```powershell
python benchmark_bias.py --backend lqcloud_mq02 --profile pair --tau 0.09817477042468103 --b 1 --positions 3 --labels 20aa --layers configs/post_encoding_3q_v4_large.json --lqcloud-layout 0,1,2,3,4,5,6,7,8 --cal-shots 2000 --test-shots 2000 --trials 1 --lqcloud-timeout 1800 --batch-size 9 --max-retries 0 --recovery-rounds 0 --output results/bias/lqcloud_mq02_block1 --execute
```

Each condition runs its calibration first and its test circuits afterwards,
so the device may drift between the OFF and ON measurements.

`--batch-size 9` submits at most nine tasks at a time. With
`--max-retries 0` and `--recovery-rounds 0` no task is resubmitted
automatically; check the task status on the provider side before resuming.

On LQCloud, every result from the SDK is checked before it is used: it
must be non-empty, contain binary keys of one legal width and non-negative
integer counts, and sum to the requested shots. Results that fail the check
are not decoded. Counts are never rescaled, rounded or padded.

## Output files

| File | Content |
|---|---|
| `raw_counts.json` | Normalized logical counts of every circuit and the checkpoint settings |
| `lqcloud_raw.jsonl` | One record per task with the task ID, the SDK counts, the circuit index, the mapping, the requested shots and the normalized counts |
| `bias_benchmark.json` | Settings and the per-condition metrics, including the per-position recovery |
| `bias_benchmark.csv` | Recovery of every decoder and shot budget |
| `bias_centroids.csv` | EC and HC centroids, their spacings and order, and their drift relative to OFF |

The EC, HC-Frozen and HC-Recalibrated decoders use the same test counts of
a condition. EC-Frozen is a diagnostic and needs no additional test
circuits.

## Resume

```powershell
python benchmark_bias.py <same arguments> --resume results/bias/lqcloud_mq02_block1 --execute
```

Resume submits only the circuits whose counts are missing or invalid. The
backend, layout, `--tau`, `--b`, the content of the layers file, the
codebook, the calibration and test shot budgets and the batch mode must be
the same as in the original run; the timeout and retry settings may differ.
Use a new output directory to change any of the former.
