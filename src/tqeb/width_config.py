"""Strict loader for the frozen matched-width rotation protocol."""
import hashlib
import json
import math
from pathlib import Path
from copy import deepcopy

SCHEMES = {"1q20p": (1,20), "2q5p": (2,5), "3q3p": (3,3), "5qbinary": (5,2)}
GATE_ORDER = {"layer_execution_order": [0,1,2], "within_layer_execution_order": ["Rz","Rx"], "layer_unitary": "L_j = Rx(phi_j) Rz(alpha_j)", "total_unitary": "U = L_2 L_1 L_0"}
INDICES = [[2,0,0],[1,1,1]]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def layers_digest(layers):
    return digest(json.dumps(layers, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

def require(ok, message):
    if not ok:
        raise ValueError(message)

def validate(config):
    require(isinstance(config, dict), "expected JSON object")
    require(config.get("depth") == 3 and config.get("gate_order") == GATE_ORDER, "invalid depth or gate order")
    a = config.get("architectures")
    require(isinstance(a, dict) and set(a) == set(SCHEMES), "invalid architecture set")
    for name, (width, k) in SCHEMES.items():
        entry = a[name]
        require(isinstance(entry, dict), name + ": invalid entry")
        require(entry.get("n_qubits_per_residue") == width and entry.get("K") == k, name + ": width/K mismatch")
        layers = entry.get("layers_per_qubit")
        require(isinstance(layers, list) and len(layers) == width, name + ": width mismatch")
        for row in layers:
            require(isinstance(row, list) and len(row) == 3, "invalid layer depth")
            for layer in row:
                require(isinstance(layer, dict) and set(layer) == {"alpha","phi"}, "invalid layer keys")
                require(all(type(v) in (int,float) and math.isfinite(v) for v in layer.values()), "invalid angle")
    base = a["3q3p"]["layers_per_qubit"]
    for name in ("1q20p","2q5p","5qbinary"):
        n = min(SCHEMES[name][0],3)
        require(a[name]["layers_per_qubit"][:n] == base[:n], name + ": prefix mismatch")
    ext = config.get("five_qubit_extension", {})
    require(ext.get("seed") == 20260907, "extension seed mismatch")
    require(ext.get("sampled_reference_indices", INDICES) == INDICES, "extension indices mismatch")
    require(a["5qbinary"]["layers_per_qubit"][3:] == [[base[i][j] for j,i in enumerate(row)] for row in INDICES], "extension mismatch")
    return config

def load_width_config(path):
    raw = Path(path).read_bytes()
    return validate(json.loads(raw.decode("utf-8-sig"))), digest(raw)

def get_architecture_layers(config, scheme):
    return deepcopy(config["architectures"][scheme]["layers_per_qubit"])

def resolve_layers(args, width, legacy_loader):
    condition = getattr(args, "condition", None)
    path = getattr(args, "width_config", None)
    legacy = getattr(args, "layers", None)
    require(not (path and legacy), "--width-config and --layers are mutually exclusive")
    require(not (condition == "identity" and (path or legacy)), "identity cannot accept rotation parameters")
    require(not (condition == "post-encoding" and not path), "post-encoding requires --width-config")
    require(not (path and condition != "post-encoding"), "--width-config requires --condition post-encoding")
    if path:
        config, sha = load_width_config(path)
        require(SCHEMES[args.scheme][0] == width, "scheme width mismatch")
        layers = get_architecture_layers(config, args.scheme)
        meta = {"condition": condition, "parameter_source": "unified_width_config", "config_path": str(path), "config_sha256": sha, "gate_order": config["gate_order"], "matching_rule": config.get("matching_rule"), "reference": config.get("reference"), "depth": 3}
    else:
        layers = legacy_loader(legacy, qubits_per_pos=width)
        meta = {"condition": "legacy" if legacy else "identity", "parameter_source": "legacy_layers" if legacy else "none", "config_path": str(legacy) if legacy else None, "config_sha256": digest(Path(legacy).read_bytes()) if legacy else None}
    meta.update(architecture=args.scheme, selected_layers_sha256=layers_digest(layers), layers_per_qubit=layers)
    return layers, meta
