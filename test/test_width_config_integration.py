import sys
from pathlib import Path
import unittest
import numpy as np
from qiskit.quantum_info import Statevector
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from tqeb.width_config import load_width_config, SCHEMES
from tqeb.encoding import build_codeword_circuit, state_labels
class TestIntegration(unittest.TestCase):
    def test_centroids_and_mapping(self):
        cfg,_=load_width_config(ROOT/"configs/encoding_width/prespecified_post_encoding_parameters.json")
        for name,(w,k) in SCHEMES.items():
            layers=cfg["architectures"][name]["layers_per_qubit"]
            for level,label in enumerate(state_labels(k)):
                circuit=build_codeword_circuit(label*w,layers,n_pos=3,K=k,qubits_per_pos=w)
                circuit.remove_final_measurements()
                sv=Statevector.from_instruction(circuit)
                for q,row in enumerate(layers):
                    prob=level/(k-1)
                    psi=np.array([np.sqrt(1-prob),np.sqrt(prob)],complex)
                    for l in row:
                        a,f=l["alpha"],l["phi"]
                        psi=np.array([[np.cos(f/2),-1j*np.sin(f/2)],[-1j*np.sin(f/2),np.cos(f/2)]]) @ np.diag([np.exp(-1j*a/2),np.exp(1j*a/2)]) @ psi
                    for pos in range(3):
                        self.assertAlmostEqual(sv.probabilities([pos*w+q])[1],abs(psi[1])**2,places=12)
