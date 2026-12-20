"""Day 2B tests. Real Qiskit/Aer checks are skipped only if unavailable."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import benchmark_bias as bb

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None
HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


class TestBiasPlan(unittest.TestCase):
    def test_screen_conditions_and_matched_off(self):
        conditions = bb.make_conditions("screen")
        self.assertEqual(len(conditions), 9)
        self.assertEqual(len({c.name for c in conditions}), 9)
        expected = ["R0", "A0", "A0", "A0", "B0", "B0", "B0", "B0", "B0"]
        self.assertEqual([bb.off_reference(c, conditions).name for c in conditions], expected)
        self.assertEqual(conditions[-1].phi_z, -math.pi/4)
        with self.assertRaises(ValueError):
            bb.off_reference(conditions[2], [conditions[0]])

    def test_pair_and_invalid_parameters(self):
        off, on = bb.make_conditions("pair", math.pi/4, -0.5)
        self.assertEqual(off.tau, on.tau)
        self.assertEqual(off.kind, "OFF")
        self.assertEqual(on.kind, "ON")
        self.assertEqual(on.phi_z, -math.pi/8)
        for params in [(0, 1), (1, 0), (-1, 1), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                bb.make_conditions("pair", *params)

    def test_budget_no_decoder_multiplier(self):
        self.assertEqual(bb.count_budget(2, 27, 20, 2000, [2000], 1),
                         {"calibration_circuits": 54, "test_circuits": 40,
                          "circuit_shots": 188000})
        self.assertEqual(bb.count_budget(2, 27, 20, 2000, [500,1000,2000], 1),
                         {"calibration_circuits": 54, "test_circuits": 120,
                          "circuit_shots": 248000})

    def test_layout(self):
        self.assertEqual(bb.parse_layout("0,6,12", 3), [0,6,12])
        for s in ("", "0,6", "0,6,6", "0,6,-1", "0,6,Q12"):
            with self.assertRaises(ValueError):
                bb.parse_layout(s, 3)

    def test_count_validation_fails_closed(self):
        bb.validate_counts({"000": 2, "111": 8}, 3, 10)
        for counts in ({}, {"00":10}, {"abc":10}, {"000":9}, {"000":10.0},
                       {"000":True}, {"000":11,"111":-1}):
            with self.assertRaises(ValueError):
                bb.validate_counts(counts, 3, 10)

    def test_cli_hardware_dry_run_and_guards(self):
        base = ["--backend","tianyan176","--profile","pair","--tianyan-layout",
                "0,6,12,7,1,8,2,9,3"]
        self.assertTrue(bb.parse_args(base).dry_run)
        self.assertFalse(bb.parse_args(base+["--execute","--output","foo"]).dry_run)
        for args in (["--backend","tianyan176","--dry-run"],
                     ["--backend","aer","--dry-run","--execute"],
                     ["--dry-run","--test-shots","500","500"],
                     ["--dry-run","--b","1"],
                     base+["--execute","--dry-run"],
                     base+["--resume","old","--output","new"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bb.parse_args(args)

    def test_native_insertion_order_without_qiskit(self):
        class Circuit:
            def __init__(self):
                self.data = []
                self.num_qubits = 2
                self.global_phase = 0.0

            def copy_empty_like(self):
                return Circuit()

            def find_bit(self, bit):
                return SimpleNamespace(index=bit)

            def append(self, op, qs, cs):
                self.data.append(SimpleNamespace(operation=op, qubits=qs, clbits=cs))

            def rx(self, angle, q):
                self.append(SimpleNamespace(name="rx", params=[angle]), [q], [])

            def ry(self, angle, q):
                self.append(SimpleNamespace(name="ry", params=[angle]), [q], [])

            def rz(self, angle, q):
                self.append(SimpleNamespace(name="rz", params=[angle]), [q], [])

        original = Circuit()
        for q in (0, 1):
            original.ry(0.5, q)
            original.rz(0.7, q)
            original.rx(0.2, q)
            original.append(SimpleNamespace(name="measure"), [q], [q])
        condition = bb.Condition("ON", math.pi/4, 0.5)
        result = bb.insert_bias(original, condition)
        for q in (0, 1):
            self.assertEqual([i.operation.name for i in result.data if q in i.qubits],
                             ["ry", "rz", "ry", "rz", "rz", "rx", "measure"])
        self.assertEqual(len(original.data), 8)
        self.assertEqual(len(result.data), 14)

    def test_output_csv_exact_no_shots_or_wilson(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            cent = {"0": 0.1, "M": 0.5, "1": 0.9}
            row = {"position":0,"local_qubit":0,"logical_qubit":0,"centroids":cent,
                   "off_centroids":cent,"gap":0.4,"off_gap":0.4,"order":"0 < M < 1",
                   "mean_abs_drift_vs_off":0.0,"max_abs_drift_vs_off":0.0}
            metrics = {"all_position_recovery":1.0,"codeword_recovery":1.0,
                       "per_qubit_accuracy":1.0}
            condition = {**bb.Condition("R0",0,0).record(), "off_reference":"R0",
                         "geometry":{"EC":[row]},
                         "sweep":[{"shots":None,"n_trials":20,
                                   "decoders":{"EC":metrics}}]}
            bb.save_outputs(p, {"meta":{"data_kind":"exact_probability_weights"},
                                "conditions":[condition]})
            import csv
            with (p/"bias_benchmark.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["shots"], "")
            self.assertEqual(records[0]["wilson_95_lo"], "")
            with (p/"bias_centroids.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(records[0]["p_M"], "0.5")

    def test_settings_distinguish_shots_bias_layout_layers(self):
        base = ["--backend","tianyan176","--profile","pair","--tianyan-layout",
                "0,6,12,7,1,8,2,9,3","--dry-run"]
        a = bb.parse_args(base)
        layers = [[],[],[]]
        settings = bb.settings_for(a, layers, ["000"])
        for extra in (["--b","1"], ["--tau","0.4"], ["--cal-shots","1000"],
                      ["--test-shots","1000"], ["--trials","2"],
                      ["--tianyan-layout","6,0,12,7,1,8,2,9,3"]):
            self.assertNotEqual(settings,
                                bb.settings_for(bb.parse_args(base+extra), layers, ["000"]))
        self.assertNotEqual(settings, bb.settings_for(a, [[{"alpha":0,"phi":1}],[],[]], ["000"]))
        self.assertNotEqual(settings, bb.settings_for(a, layers, ["001"]))


@unittest.skipUnless(HAS_QISKIT, "Qiskit is required for circuit/decoder tests")
class TestBiasCircuits(unittest.TestCase):
    def setUp(self):
        self.layers = [[{"alpha":0.8,"phi":-0.4}],
                       [{"alpha":-0.2,"phi":1.2}], []]

    def test_reference_is_original_circuit_and_ec(self):
        from tqeb.encoding import build_codeword_circuit
        from tqeb.decoding import expected_centroids
        original = build_codeword_circuit("0M1", self.layers, n_pos=2)
        ref = bb.Condition("R0", 0, 0)
        self.assertEqual(bb.insert_bias(original, ref), original)
        expected = expected_centroids(self.layers, 2)
        actual = bb.expected_bias_centroids(self.layers, 2, ref)
        for p in range(2):
            for q in range(3):
                for s in expected[p][q]:
                    self.assertAlmostEqual(actual[p][q][s], expected[p][q][s], places=12)

    def test_bias_insertion_before_layers_and_calibration_spectators(self):
        from tqeb.encoding import build_all_calibration_circuits, build_codeword_circuit
        from tqeb.decoding import counts_to_p1_per_qubit
        from qiskit.quantum_info import Statevector
        c = bb.Condition("ON", math.pi/4, 0.5)
        orig = build_codeword_circuit("0M1", self.layers, n_pos=2)
        actual = bb.insert_bias(orig, c)
        self.assertEqual(actual.num_qubits, 6)
        self.assertEqual(actual.num_clbits, 6)
        q0_ops = [inst.operation.name for inst in actual.data
                  if actual.qubits[0] in inst.qubits]
        self.assertEqual(q0_ops, ["ry","rz","ry","rz","rz","rx","measure"])
        ec = bb.expected_bias_centroids(self.layers, 2, c)
        probs = Statevector.from_instruction(actual.remove_final_measurements(inplace=False)).probabilities_dict()
        got = counts_to_p1_per_qubit(probs, 6)
        want = [ec[p][q][s] for p in range(2) for q,s in enumerate("0M1")]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
        cal = build_all_calibration_circuits(self.layers, n_pos=2, K=3)
        base, tp, tq, label = cal[7]
        probs = bb.exact_distributions([bb.insert_bias(base, c)])[0]
        got = counts_to_p1_per_qubit(probs, 6)
        want = [ec[p][q][label if (p,q)==(tp,tq) else "0"] for p in range(2) for q in range(3)]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)

    def test_recovery_same_counts_different_references(self):
        nominal = [[{"0":0.0,"M":0.5,"1":1.0} for _ in range(3)]]
        actual = [[{"0":0.0,"M":0.8,"1":1.0} for _ in range(3)]]
        # Logical q0=M, q1=0, q2=1; q0=1 in 80/100 shots.
        test = [(0,0,{"100":20,"101":80})]
        r = bb.recovery(test, ["M01"], 1, actual, nominal, actual, nominal)
        rec = {k:v["all_position_recovery"] for k,v in r["decoders"].items()}
        self.assertEqual(rec, {"EC":1,"HC-Frozen":0,"HC-Recalibrated":1,"EC-Frozen":0})
        exact = bb.recovery(test, ["M01"], 1, actual, nominal, actual, nominal, exact=True)
        self.assertTrue(all("wilson_95" not in v for v in exact["decoders"].values()))

    def test_analytic_centroids_agree_with_day2a_identity(self):
        c = bb.Condition("ON", math.pi/4, 0.5)
        m = bb.expected_bias_centroids([[],[],[]], 1, c)[0][0]
        np.testing.assert_allclose(list(m.values()), [0.14455480794506476,
                                                    0.5722774039725325,
                                                    0.8554451920549352], atol=1e-12, rtol=0)


@unittest.skipUnless(HAS_QISKIT and HAS_AER, "Repository benchmark requires Qiskit and Aer")
class TestIntegration(unittest.TestCase):
    def test_exact_pair_outputs_and_no_fake_shots(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"exact"
            args = bb.parse_args(["--profile","pair","--positions","1","--codewords","0M1",
                                  "--output",str(out)])
            with contextlib.redirect_stdout(io.StringIO()):
                result = bb.run_benchmark(args)
            self.assertEqual(result["meta"]["data_kind"], "exact_probability_weights")
            self.assertEqual(result["meta"]["nominal_budget"]["circuit_shots"], 0)
            self.assertFalse((out/"raw_counts.json").exists())
            self.assertEqual(len(result["conditions"]), 2)
            for c in result["conditions"]:
                self.assertIsNone(c["sweep"][0]["shots"])
                self.assertEqual(c["off_reference"], "OFF")
                self.assertTrue(all("wilson_95" not in x for x in c["sweep"][0]["decoders"].values()))
            for f in ("bias_benchmark.json","bias_benchmark.csv","bias_centroids.csv"):
                self.assertTrue((out/f).is_file())

    def test_aer_direct_counts_and_independent_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"aer"
            args = bb.parse_args(["--backend","aer","--profile","pair","--positions","1",
                                  "--codewords","0M1","--cal-shots","64","--test-shots","32","64",
                                  "--trials","2","--output",str(out)])
            with contextlib.redirect_stdout(io.StringIO()):
                result = bb.run_benchmark(args)
            raw = json.loads((out/"raw_counts.json").read_text())
            calls = {k:v for k,v in raw.items() if k!="_settings"}
            self.assertEqual(len(calls), 10)
            for name, counts_list in calls.items():
                shots = int(name.split(":")[2])
                for counts in counts_list:
                    bb.validate_counts(counts, 3, shots)
            seeds = list(result["meta"]["call_seeds"].values())
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertEqual(result["meta"]["counts_source"], "native_counts")

    def test_tianyan_dry_run_does_not_connect(self):
        args=bb.parse_args(["--backend","tianyan176","--profile","pair","--positions","1",
                            "--tianyan-layout","0,6,12"])
        with patch("tqeb.backends.tianyan.make_tianyan_backend") as factory:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(bb.run_benchmark(args))
            factory.assert_not_called()

    def test_mocked_hardware_checkpoint_and_raw_log(self):
        class FakeSampler:
            adjacency = {0:[6],6:[0,12],12:[6]}
            on_progress = None
            on_result = None
            on_raw_result = None
            calls = 0

            def run(self, circuits, shots=None):
                counts = []
                for i,c in enumerate(circuits):
                    self.calls += 1
                    d = {"0"*c.num_qubits:shots}
                    if self.on_raw_result:
                        self.on_raw_result({"circuit_index":i,"query_id":str(self.calls),
                                           "mapping":{0:0,1:6,2:12},"qcis":"fake",
                                           "requested_shots":shots,"response":{"fake":True}})
                    if self.on_result:
                        self.on_result(i,d)
                    counts.append(d)
                return counts

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"hardware"
            args = ["--backend","tianyan176","--profile","pair","--positions","1",
                    "--codewords","0M1","--tianyan-layout","0,6,12","--cal-shots","20",
                    "--test-shots","10","--batch-size","2","--execute"]
            sampler = FakeSampler()
            with patch("tqeb.backends.tianyan.make_tianyan_backend",
                       return_value=(sampler,{"backend":"tianyan176","simulator":False})) as factory:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = bb.run_benchmark(bb.parse_args(args+["--output",str(out)]))
                self.assertEqual(factory.call_args.kwargs["fixed_mapping"],{0:0,1:6,2:12})
                self.assertEqual(sampler.calls,20)
                raw = [json.loads(line) for line in (out/"tianyan_raw.jsonl").read_text().splitlines()]
                self.assertEqual(len(raw),20)
                self.assertEqual([r["original_circuit_index"] for r in raw
                                  if r["call_id"]=="OFF:calibration:20"],list(range(9)))
                self.assertEqual(result["meta"]["counts_source"],"tianyan_adapter_unverified")
                with contextlib.redirect_stdout(io.StringIO()):
                    bb.run_benchmark(bb.parse_args(args+["--resume",str(out)]))
                self.assertEqual(sampler.calls,20)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    bb.run_benchmark(bb.parse_args(args+["--b","1","--resume",str(out)]))
                self.assertEqual(factory.call_count,2)


if __name__ == "__main__":
    unittest.main()
