# Day 2C Experiment A: LQCloud MQ02 longitudinal-bias benchmark.
#
# Parameters locked in Day 2B (weak-drive candidate):
#   tau = pi/32 = 0.09817477042468103, b = 1 (OFF is b = 0).
# Layout 0..8 verified by verify_lqcloud_readout.py (PASS, 11/11).
# 2000 shots per circuit, 20 amino-acid codewords, 3 positions (9 qubits).
# Default LQCloud retries are 0 to avoid duplicate billing on timeout.

param(
    [ValidateSet("dry-run", "execute", "resume")]
    [string]$Mode = "dry-run"
)

$common = @(
    "--backend", "lqcloud_mq02",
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

$output = "results/bias/lqcloud_mq02_block1"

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
