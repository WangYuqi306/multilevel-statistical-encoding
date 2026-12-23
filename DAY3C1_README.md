# Day 3C-1B — MQ02 logical mapping preflight

Baseline: revision-experiments, 4e700b1. Additive patch only. The candidate pool is physical IDs 0–14 (MQ02 nominal capacity 24); each residue takes the first w IDs of its five-ID group. 41 independent single-circuit tasks, 500 shots each, 20,500 nominal circuit-shots. No automatic retries. No amino-acid recovery criterion. All-zero P1 <= .20, all-one P1 >= .80, walking-one target P1 >= .80 and all other P1 <= .20; target must be unique maximum. These are engineering gates, not scientific performance claims. Report baseline-subtracted response D[i,j] and exact-string rate (descriptive only).

From repository root in the existing tqeb environment (PowerShell):

```powershell
python -m pytest -q test/test_width_mapping.py
python -m pytest -q test/
$out = 'results/width/day3c1_mq02'
python scripts/verify_width_hardware_mapping.py --output $out --dry-run
git add src/tqeb/width_mapping.py scripts/verify_width_hardware_mapping.py test/test_width_mapping.py DAY3C1_README.md
git commit -m "feat: add nested physical mapping and hardware readout diagnostics"
# Only after reviewing offline checks, with existing SDK credentials:
python scripts/verify_width_hardware_mapping.py --output $out --execute
python scripts/verify_width_hardware_mapping.py --output $out --audit-only
```

Dry-run constructs all logical circuits without contacting the SDK or writing output. Conversion is checked using a fake SDK in tests. Do not use concurrent runs. `--reference-layout` accepts 15 comma-separated IDs; use identical arguments for audit/resume. `--shots` is fixed to 500. Do not tune layout based on amino-acid recovery. If engineering gates fail, preserve the complete attempt and investigate before a separately documented new candidate run.

Resume only with `--execute --resume` and the same output directory, source files and software versions. Journal is authoritative; each intent is fsynced before submission and SDK events are fsynced on callback. A complete intent/submitted/result sequence is independently normalized from SDK counts. An incomplete or failed sequence blocks resume, including uncertain submission status. Do not delete journal entries to retry. Reconcile with provider manually; this patch does not implement provider job retrieval or ambiguous-task repair. A stale `.execution.lock` after a crash requires manual confirmation that no process is running before removal. Preserve all failed attempts and account for their possible cost separately. Audit-only writes derived summaries but does not submit tasks. Audit requires unchanged source hashes. A malformed journal fails closed.

Expected successful audit: expected=41, completed=41, ambiguous=[], complete=true, passed=true, failed_diagnostics=[]. Outputs: diagnostic_manifest.json, diagnostic_plan.json, software.json, hardware_tasks.jsonl, checkpoint.json, raw_counts.json, diagnostic_summary.csv, qubit_readout_summary.csv, response_matrix_{1,2,3,5}q.csv, audit_summary.json, validated_mapping.json. Raw counts JSON contains normalized logical counts; pre-normalization SDK counts are in journal. The validated mapping is emitted only on passing audit; it establishes logical readout behavior at the diagnostic time, not proof of server physical compilation or future stability. SDK declared width is max(layout)+1, not active width. No provider-native shot provenance is asserted. No actual server compilation record is available through this adapter. Keep original logs and validated mapping for Day 3C-2.
