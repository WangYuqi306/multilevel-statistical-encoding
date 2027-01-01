# Day 2C Experiment A: LQCloud AGate-100 longitudinal-bias benchmark.
#
# Same locked parameters as MQ02 (tau = pi/32, b = 1), independent device.
# Layout 0..8 must be re-verified on this device before the real run:
#   python scripts/verify_lqcloud_readout.py --backend lqcloud_agate100 --layout 0,1,2,3,4,5,6,7,8 --shots 200 --output results/diagnostics/lqcloud_agate100_day2c.jsonl --execute
# Calibration centroids are NOT shared with MQ02; every device recalibrates.

param(
    [ValidateSet("dry-run", "execute", "resume")]
    [string]$Mode = "dry-run"
)

$common = @(
    "--backend", "lqcloud_agate100",
    "--profile", "pair",
    "--tau", "0.09817477042468103",
    "--b", "1",
    "--positions", "3",
    "--labels", "20aa",
    "--layers", "configs/post_encoding_3q_v4_large.json",
    "--lqcloud-layout", "0,1,2,3,4,5,6,7,8",
    "--cal-shots", "2000",
    "--test-shots", "2000",
    "--trials", "1",
    "--lqcloud-timeout", "1800",
    "--batch-size", "9",
    "--max-retries", "0",
    "--recovery-rounds", "0"
)

$output = "results/bias/lqcloud_agate100_block1"

switch ($Mode) {
    "dry-run" {
        python benchmark_bias.py @common --output $output --dry-run
    }
    "execute" {
        python benchmark_bias.py @common --output $output --execute
    }
    "resume" {
        python benchmark_bias.py @common --resume $output --execute
    }
}

exit $LASTEXITCODE
