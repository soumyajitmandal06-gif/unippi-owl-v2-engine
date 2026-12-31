#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Tier-2 Structure-Aware pLM Residual Inference Engine (v2.1.3 Hardened)
Extracts 6.0 A interface sequences directly from unippi_v1_core structures (zero BioPython required),
computes symmetry-invariant ESM-2 interface embeddings on GPU (or CPU fallback), and applies the
trained Ridge+MLP residual head to refine Tier-1 dG_v1 -> dG_v2_tier2 & Kd_v2_tier2_nM.
Security & robustness upgrades (v2.1.3):
  - Restricted safe Unpickler whitelist (blocks arbitrary code execution in untrusted .pkl files)
  - Interface-centered 1022-aa sliding window for long chains (>1022 aa) with explicit truncation flag
  - Overflow-safe exp clamping for Kd_v2_tier2_nM
"""
from __future__ import annotations
import io
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H",
}
R_GAS_KCAL = 0.00198720425864083

_SAFE_PICKLE_MODULES = {
    "builtins": {"dict", "list", "tuple", "set", "frozenset", "slice", "str", "int", "float", "bool", "bytes", "complex"},
    "collections": {"OrderedDict"},
    "numpy": {"ndarray", "dtype", "float64", "float32", "int64", "int32", "bool_"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy.core.numeric": {"_frombuffer"},
    "numpy._core.numeric": {"_frombuffer"},
    "numpy.dtypes": {"Float64DType", "Float32DType", "Int64DType", "Int32DType", "BoolDType"},
    "sklearn.linear_model._ridge": {"Ridge"},
    "sklearn.neural_network._multilayer_perceptron": {"MLPRegressor"},
    "sklearn.preprocessing._data": {"StandardScaler"},
    "sklearn.utils._bunch": {"Bunch"},
    "sklearn.neural_network._stochastic_optimizers": {"AdamOptimizer", "SGDOptimizer"},
    "sklearn.preprocessing._label": {"LabelBinarizer"},
}


class _SafeTier2Unpickler(pickle.Unpickler):
    """Restricted Unpickler permitting only NumPy + scikit-learn Ridge/MLP/StandardScaler objects."""

    def find_class(self, module: str, name: str):
        allowed = _SAFE_PICKLE_MODULES.get(module)
        if allowed and name in allowed:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Blocked unsafe pickle global '{module}.{name}' in Tier-2 model bundle. "
            "Only NumPy arrays and scikit-learn Ridge/MLPRegressor/StandardScaler objects are permitted."
        )


def safe_load_tier2_bundle(model_path: str | Path) -> Dict:
    """Safely deserialize a Tier-2 model bundle without allowing arbitrary code execution."""
    raw = Path(model_path).read_bytes()
    return _SafeTier2Unpickler(io.BytesIO(raw)).load()


def extract_interface_seqs_from_chains(chains: Dict, chain_a: str, chain_b: str, cutoff: float = 6.0) -> Tuple[str, str, List[int], List[int]]:
    """Extract partner sequences and 0-based interface residue indices directly from unippi_v1_core chains."""
    def collect(cid_expr: str):
        seq, coords = [], []
        for cid in cid_expr.split("+"):
            for r in chains.get(cid, []):
                rn = str(getattr(r, "res_name", "")).strip().upper()
                if rn not in AA3_TO_1:
                    continue
                pts = [[a.x, a.y, a.z] for a in getattr(r, "atoms", []) if str(getattr(a, "element", "")).upper() != "H"]
                if not pts:
                    continue
                seq.append(AA3_TO_1[rn])
                coords.append(np.asarray(pts, dtype=np.float32))
        return "".join(seq), coords

    s1, c1 = collect(chain_a)
    s2, c2 = collect(chain_b)
    if not s1 or not s2:
        return "", "", [], []

    cent1 = np.array([c.mean(axis=0) for c in c1], dtype=np.float32)
    cent2 = np.array([c.mean(axis=0) for c in c2], dtype=np.float32)
    d_cent = np.linalg.norm(cent1[:, None, :] - cent2[None, :, :], axis=-1)
    i1, i2 = set(), set()
    for i, j in zip(*np.where(d_cent <= cutoff + 12.0)):
        if np.linalg.norm(c1[i][:, None, :] - c2[j][None, :, :], axis=-1).min() <= cutoff:
            i1.add(int(i)); i2.add(int(j))
    return s1, s2, sorted(i1), sorted(i2)


def _select_interface_window(seq: str, iface_idxs: List[int], max_len: int = 1022) -> Tuple[str, List[int], int, bool]:
    """
    Select a max_len window maximizing covered interface residues when len(seq) > max_len,
    preventing midpoint centering from dropping split N-/C-terminal interfaces.
    """
    if len(seq) <= max_len:
        return seq, iface_idxs, 0, False
    valid_sorted = sorted(set(i for i in iface_idxs if 0 <= i < len(seq)))
    if valid_sorted:
        best_l = 0
        best_r = 0
        l = 0
        for r in range(len(valid_sorted)):
            while valid_sorted[r] - valid_sorted[l] >= max_len:
                l += 1
            if (r - l) > (best_r - best_l):
                best_l, best_r = l, r
        center = int(round(0.5 * (valid_sorted[best_l] + valid_sorted[best_r])))
        start = max(0, min(len(seq) - max_len, center - max_len // 2))
    else:
        start = 0
    end = start + max_len
    remapped = [idx - start for idx in iface_idxs if start <= idx < end]
    return seq[start:end], remapped, start, True


def run_tier2_inference_on_records(
    records: List[Dict],
    chains_by_complex: Dict[str, Dict],
    model_path: str | Path,
    temp_k: float = 298.15,
) -> List[Dict]:
    """Run Tier-2 residual inference (full ESM-2 GPU/CPU if available, or physics-only fallback)."""
    bundle = safe_load_tier2_bundle(model_path)

    backbone = bundle.get("backbone", "UNKNOWN")
    phys_cols = bundle["physics_cols"]
    is_full_plm = ("ridge" in bundle and "sc_plm" in bundle and backbone != "DRY_RUN")

    tokenizer = model = device = None
    if is_full_plm:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(backbone)
            model = AutoModel.from_pretrained(backbone).to(device).eval()
        except Exception as e:
            return [{
                "status": "SKIPPED_MISSING_TORCH_TRANSFORMERS",
                "backbone": backbone,
                "error": f"Install torch + transformers to run full {backbone} inference: {e}",
            }]

    def _embed_partner(seq: str, iface_idxs: List[int], max_len: int = 1022) -> Tuple[np.ndarray, bool, int]:
        import torch
        seq_t, win_idxs, offset, truncated = _select_interface_window(seq, iface_idxs, max_len=max_len)
        toks = tokenizer(seq_t, return_tensors="pt", truncation=True, max_length=max_len + 2).to(device)
        with torch.no_grad():
            reps = model(**toks).last_hidden_state[0, 1:1 + len(seq_t), :].float().cpu().numpy()
        valid = [idx for idx in win_idxs if 0 <= idx < len(reps)]
        vecs = reps[valid] if valid else reps
        return np.concatenate([vecs.mean(axis=0), vecs.max(axis=0)], axis=0), truncated, offset

    outputs = []
    try:
        _tk = float(temp_k if temp_k is not None else 298.15)
        safe_temp = max(200.0, min(500.0, _tk)) if math.isfinite(_tk) else 298.15
    except (TypeError, ValueError):
        safe_temp = 298.15
    for r in records:
        if r.get("modality") != "PROTEIN-PROTEIN":
            continue
        cid = str(r.get("complex_id") or "")
        cp = str(r.get("chain_pair") or "")
        if str(r.get("incomplete_atoms_warning") or "").startswith("BACKBONE_ONLY_TRACE") or r.get("energy_status") == "BACKBONE_ONLY_TRACE":
            continue
        _raw_dg = r.get("dG_uni_kcal")
        if _raw_dg is None:
            dg_v1 = 0.0
        else:
            try:
                dg_v1 = float(_raw_dg)
                if not math.isfinite(dg_v1):
                    continue
            except (TypeError, ValueError):
                continue

        def _safe_feat(val, default: float = 0.0) -> float:
            if val is None or isinstance(val, bool):
                return default
            try:
                fv = float(val)
                return fv if math.isfinite(fv) else default
            except (TypeError, ValueError):
                return default

        key_map = {
            "dG_uni_kcal": dg_v1,
            "UIS": _safe_feat(r.get("UIS", 0.0)),
            "wBSA_A2": _safe_feat(r.get("wBSA_A2", r.get("BSA_A2", 0.0))),
            "SB": _safe_feat(r.get("salt_bridges", r.get("SB", 0.0))),
            "HB": _safe_feat(r.get("h_bonds", r.get("HB", 0.0))),
            "HP": _safe_feat(r.get("hydrophobic_contacts", r.get("HP", 0.0))),
            "NIS": _safe_feat(r.get("nis_total", r.get("NIS", 0.0))),
        }
        xp = np.array([[key_map[c] for c in phys_cols]], dtype=np.float64)

        trunc_meta: Dict = {}
        if is_full_plm:
            ch_map = chains_by_complex.get(cid, {})
            if "-" not in cp:
                continue
            ca, cb = cp.split("-", 1)
            s1, s2, i1, i2 = extract_interface_seqs_from_chains(ch_map, ca, cb)
            if not s1 or not s2:
                continue
            e1, t1, off1 = _embed_partner(s1, i1)
            e2, t2, off2 = _embed_partner(s2, i2)
            if t1 or t2:
                trunc_meta = {"sequence_truncated": True, "window_offsets": [off1, off2]}
            x_plm = np.concatenate([0.5 * (e1 + e2), np.abs(e1 - e2)], axis=0)[None, :]
            x_all = np.hstack([bundle["sc_phys"].transform(xp) * 2.0, bundle["sc_plm"].transform(x_plm)])
            res_pred = float(0.65 * bundle["ridge"].predict(x_all)[0] + 0.35 * bundle["mlp"].predict(x_all)[0])
        else:
            sd_arr = np.asarray(bundle["sd"], dtype=np.float64)
            safe_sd = np.where(np.isfinite(sd_arr) & (np.abs(sd_arr) > 1e-12), sd_arr, 1.0)
            z = (xp - np.asarray(bundle["mu"], dtype=np.float64)) / safe_sd
            res_pred = float(bundle["ym"] + (z @ bundle["w_r"])[0])

        if not math.isfinite(res_pred):
            continue
        dg_v2 = dg_v1 + res_pred
        if not math.isfinite(dg_v2):
            continue
        exp_arg = max(-700.0, min(680.0, dg_v2 / (R_GAS_KCAL * safe_temp)))
        kd_nm = math.exp(exp_arg) * 1e9
        row_out = {
            "complex_id": cid,
            "chain_pair": cp,
            "dG_v1_kcal": round(dg_v1, 2),
            "residual_shift_kcal": round(res_pred, 2),
            "dG_v2_tier2_kcal": round(dg_v2, 2),
            "Kd_v2_tier2_nM": round(kd_nm, 3) if kd_nm < 1e9 else float(f"{kd_nm:.3e}"),
            "backbone": backbone,
        }
        row_out.update(trunc_meta)
        outputs.append(row_out)
    return outputs
