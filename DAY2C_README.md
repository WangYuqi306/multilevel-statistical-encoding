# Day 2C: LQCloud 偏置场真机适配补丁

适用于已上传的 `multilevel-statistical-encoding (2).zip` 中包含 Day 2B
`benchmark_bias.py` 的版本，建议继续在 `revision-experiments` 分支开发。
此补丁不包含任何旧结果、密钥、SDK 或新真机结果。

## 1. 应用补丁

先在本地仓库执行 `git status --short` 并保存自己的未提交改动。
压缩包已按仓库相对路径组织，可以将以下文件复制到仓库根目录对应位置
（覆盖前四个已有文件，新增诊断脚本和本文档）：

- `benchmark_bias.py`
- `src/tqeb/backends/lqcloud.py`
- `test/test_benchmark_bias.py`
- `test/test_lqcloud.py`
- `scripts/verify_lqcloud_readout.py`
- `DAY2C_README.md`

**二选一**：也可以把包内 `day2c_lqcloud.patch` 解压到仓库之外，
从仓库根目录运行 `git apply --check <patch的路径>`，成功后再
`git apply <patch的路径>`。不要先覆盖文件再 apply。同一补丁只应用一次。
统一 diff 包含上列 6 个文件，不含 diff 本身。不要用新的完整仓库覆盖已有结果。

无须修改 `benchmark.py`、`encoding.py`、`decoding.py`、
`perturbation.py`、`subsampling.py`、TianYan adapter 或原有结果。
LQCloud 严格计数模式为 Day 2C 显式启用；旧 benchmark 默认仍使用旧的
计数规范化方式。共享 adapter 的部分失败保留、进度和可选日志功能获修复。

## 2. 本地测试（PowerShell，仓库根目录）

    conda activate tqeb
    python -m pytest -q test/test_benchmark_bias.py test/test_lqcloud.py
    python -m pytest -q

如果目标环境没有 pytest，可按项目依赖说明在你的本地环境安装。
模拟器及测试不需要 LQCloud 账户；真机需要你原有可用的 lqcloud SDK
和账户。使用已有 `LQCLOUD_API_KEY` / `LQCLOUD_TOKEN` 或 SDK 保存的
账户配置，不要把 key 放进 Git、结果或命令记录。不要在看到正常测试
结果之前提交任务。

本次开发环境没有真实 Qiskit/Aer/pytest/lqcloud，故未完成真实依赖下的
全量回归。已通过 12 项可直接运行的 unittest（10 项因依赖缺失跳过）；
使用最小 circuit/pytest 替身和模拟 LQ SDK 检查了 4 项流水线场景和 28 项
adapter 测试函数，包括部分提交/计数失败、原始日志索引、续跑、旧
TianYan checkpoint 行为以及 94-circuit dry-run 预算。替身测试不是
真实 Qiskit/Aer 回归或真实 SDK 验证。未执行云任务。

## 3. 冻结参数，先 dry-run

沿用 Day 2B 锁定的弱驱动，不改变偏置模型或解码器。OFF 与 ON
拥有相同的 transverse drive，分别为 b=0 / b=1，
tau=pi/32=0.09817477042468103 rad。使用原 V4-large JSON；
3 位置、9 qubits、20 个氨基酸码本、每个码字在三个位置重复，
每个条件 27 个校准电路及 20 个测试电路，均为 2000 shots。
两个条件合计 **94 个电路 / 188000 circuit-shots**（不含诊断及可能的重试）。

下面以 MQ02、设备 ID 0..8 为预先选定的布局。MQ02 优先是基于旧项目
运行记录，不代表已确认其当前可用，也不代表服务端物理布线已核实。
如 MQ02 在提交前不可用，可预先决定改用 AGate-100；同时更换
backend、诊断文件、结果目录，并先在新的设备和映射上通过诊断。
不能依据恢复率结果决定换平台、换布局或选择性保留 block。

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

    python benchmark_bias.py @common --output results/bias/lqcloud_mq02_block1 --dry-run

检查输出：

    "calibration_circuits": 54
    "test_circuits": 40
    "circuit_shots": 188000
    LQCloud biased circuit gate check passed.
    Dry run; no backend connection or submissions.

dry-run 不连接 SDK，不创建输出目录。LQCloud 需要显式固定映射和
`--profile pair`，并且仅 `--execute` 能发任务。默认不使用 SDK 的
订阅级 batch 提交（`--lqcloud-batch` 可以显式启用，但本轮不建议）。
`--batch-size 9` 表示每组最多 9 个独立任务，减少同时排队任务数。
没有自动重试时，超时后可人工查证任务状态再继续，避免盲目重复计费。
LQCloud 的默认 max-retries/recovery-rounds 也置为 0；TianYan 原默认值不变。

## 4. 真机读出顺序预检

在正式配对实验之前，以同一设备、同一映射做 11 个基态电路：
全 0、9 个 one-hot、全 1。每个 200 shots，共额外 2200
circuit-shots。200 shots 为本补丁建议的诊断预算，可显式修改。
每个电路预期 bitstring 必须为唯一众数，且每个逻辑 qubit 的
正确读取比例必须超过 50%。这仅是读出方向/映射的 sanity check，
不是读取保真度认证，也不证明 SDK 是否重构了概率计数。

    $diag = @(
        "--backend", "lqcloud_mq02",
        "--layout", "0,1,2,3,4,5,6,7,8",
        "--shots", "200",
        "--output", "results/diagnostics/lqcloud_mq02_day2c.jsonl"
    )
    python scripts/verify_lqcloud_readout.py @diag

确认后，以下命令会产生真实云任务：

    python scripts/verify_lqcloud_readout.py @diag --execute

应显示 11 个诊断通过及最终 PASS。若 FAIL/超时/宽度或计数异常，
先查看 JSONL，**不要启动完整偏置场实验**；诊断输出文件不可覆盖，
复查请使用新的文件名。MQ02 的旧 reversal 约定沿用；AGate-100
的位序需独立验证。非连续布局仍使用旧 adapter 的宽位串/按物理
ID 排序的短位串假设，不应在未经本布局 one-hot 验证时使用。
这里 CLI 只检查配置中的 ID 范围（MQ02 0..23、AGate-100 0..99），
并不获取当前设备可用量子比特列表或服务端实际布局。

## 5. 首个完整真机 block

诊断通过并确认设备及任务预算后，沿用第 3 节 `$common`：

    python benchmark_bias.py @common --output results/bias/lqcloud_mq02_block1 --execute

OFF: cal -> test；ON: cal -> test。原有运行顺序未改动，
因此设备随时间漂移仍可能影响配对比较；不应将所有 OFF/ON 差异都
解释为理想偏置演化。

严格模式在 bitstring 规范化之前检查 SDK 结果：
非空、二进制 key、宽度合法且同一结果不混用宽度、非负整数计数
（浮点、布尔、字符串均拒绝）、总计数恰等于请求 shots。
规范化后再次检查逻辑宽度、总计数和主流程的计数规则；不能用
近似概率、补齐、乘 shots、round 或 subsampling 来修复。
坏结果不会进入解码或作为有效 checkpoint，已成功回收的电路仍保存。

输出目录：

| 文件 | 内容 |
|---|---|
| raw_counts.json | 实际解码用规范化逻辑计数及 checkpoint 设置 |
| lqcloud_raw.jsonl | 每个任务提交/结果/异常事件、task_id、原始 SDK counts（若返回）、原逻辑电路索引、映射、请求 shots、SDK 报告的时间（若提供）和规范化计数 |
| bias_benchmark.json | 完成后生成，实验设置、计数来源及逐条件指标，包括逐位置恢复 |
| bias_benchmark.csv | 完成后生成，各 decoder、恢复率、shot budget |
| bias_centroids.csv | 完成后生成，EC/HC 质心、间距、顺序和相对 OFF 漂移 |

`lqcloud_raw.jsonl` 是 SDK 边界的审计记录而不是服务端完整响应或
逐 shot 原始事件。结果元数据标记
`counts_source = lqcloud_sdk_counts_unverified`；严格验证通过并不
证明 provider-native shot provenance。所有 gate count 仍为逻辑线路
统计，不代表后端实际物理门数。OFF 校准与 ON 校准独立获得，三个主
decoder（EC、HC-Frozen、HC-Recalibrated）使用相同条件的相同测试计数；
EC-Frozen 仍列为诊断，不额外执行测试电路。

## 6. 失败和续跑

任务超时/提交失败不一定表示服务端没有执行；先用日志中的 task ID
和平台任务列表确认。断点续跑只重发缺失或无效计数，不会接管仍在运行
的云任务；若任务状态不明，不要盲目续跑（可能再次计费）。不要同时
运行同一个输出目录，也不要手改 checkpoint 或混入旧数据。

    python benchmark_bias.py @common --resume results/bias/lqcloud_mq02_block1 --execute

必须使用同一 backend、layout、tau、b、layers 实际内容、码本和
cal/test shots、trials、SDK batch 模式；否则拒绝续跑。timeout、
retry 配额等非电路设置允许调整。若必须调整实验参数，则新建 block，
不要 resume。若完整 block 已结束，不需要 resume。

## 7. 论文候选数据

先保留首个完整 block 为内部结果，不因效果大小而决定是否保留。
若预先决定将 LQCloud 用于正文，建议另用新目录独立启动两次完整 block
（重新采集 OFF/ON 校准和测试），固定同一设备、布局和模型。在设备
可用和预算允许时，三块共 564000 nominal circuit-shots（额外诊断与
重试不计）。三次独立 block 不等价于 `--trials 3`，后者复用条件校准。
假如间隔很长、SDK 或设备映射变化，应重新读出诊断并记录时间。

不改 Fig S5 历史数据，不与原实验的不同设备、参数或 shot 口径混合。
这里测量的是 digital controlled effective longitudinal bias evolution，
不是外部磁场强度设置或 BF-DCQO 真机实验。真实偏置影响及重新校准收益
必须由所得数据判断，不能预设 HC-Recalibrated 优于 HC-Frozen。
