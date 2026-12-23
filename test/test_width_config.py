import sys
from pathlib import Path
from copy import deepcopy
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from tqeb.width_config import load_width_config, validate, SCHEMES
PATH = Path(__file__).resolve().parents[1]/"configs/encoding_width/prespecified_post_encoding_parameters.json"
class TestConfig(unittest.TestCase):
    def test_valid(self):
        c,h = load_width_config(PATH)
        self.assertEqual(len(h),64)
        self.assertEqual(set(c["architectures"]),set(SCHEMES))
    def test_invalid(self):
        c,_ = load_width_config(PATH)
        for key in ("depth","gate_order","architectures"):
            bad=deepcopy(c); del bad[key]
            with self.assertRaises(ValueError): validate(bad)
        for value in (float("nan"),float("inf"),True,0.123):
            bad=deepcopy(c); bad["architectures"]["1q20p"]["layers_per_qubit"][0][0]["alpha"]=value
            with self.assertRaises(ValueError): validate(bad)
