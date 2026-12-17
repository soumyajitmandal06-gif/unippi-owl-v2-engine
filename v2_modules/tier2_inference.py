#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Tier-2 Structure-Aware pLM Residual Inference Engine
Extracts 6.0 A interface sequences directly from unippi_v1_core structures (zero BioPython required),
computes symmetry-invariant ESM-2 interface embeddings on GPU (or CPU fallback), and applies the
trained Ridge+MLP residual head to refine Tier-1 dG_v1 -> dG_v2_tier2 & Kd_v2_tier2_nM.
"""
from __future__ import annotations
import math, pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

AA3_TO_1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
    "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
    "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","HID":"H","HIE":"H","HIP":"H",
}
R_GAS_KCAL = 0.00198720425864083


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


def run_tier2_inference_on_records(
    records: List[Dict],
    chains_by_complex: Dict[str, Dict],
    model_path: str | Path,
    temp_k: float = 298.15,
) -> List[Dict]:
    """Run Tier-2 residual inference (full ESM-2 GPU/CPU if available, or physics-only fallback)."""
    with open(model_path, "rb") as mf:
        bundle = pickle.load(mf)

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

    def _embed_partner(seq: str, iface_idxs: List[int], max_len: int = 1022) -> np.ndarray:
        import torch
        seq_t = seq[:max_len]
        toks = tokenizer(seq_t, return_tensors="pt", truncation=True, max_length=max_len + 2).to(device)
        with torch.no_grad():
            reps = model(**toks).last_hidden_state[0, 1:1 + len(seq_t), :].float().cpu().numpy()
        valid = [idx for idx in iface_idxs if idx < len(reps)]
        vecs = reps[valid] if valid else reps
        return np.concatenate([vecs.mean(axis=0), vecs.max(axis=0)], axis=0)

    outputs = []
    for r in records:
        if r.get("modality") != "PROTEIN-PROTEIN":
            continue
        cid = str(r.get("complex_id") or "")
        cp = str(r.get("chain_pair") or "")
        dg_v1 = float(r.get("dG_uni_kcal", 0.0))
        # Map v1 record keys cleanly to training PHYSICS_COLS
        key_map = {
            "dG_uni_kcal": dg_v1,
            "UIS": float(r.get("UIS", 0.0) or 0.0),
            "wBSA_A2": float(r.get("wBSA_A2", r.get("BSA_A2", 0.0)) or 0.0),
            "SB": float(r.get("salt_bridges", r.get("SB", 0.0)) or 0.0),
            "HB": float(r.get("h_bonds", r.get("HB", 0.0)) or 0.0),
            "HP": float(r.get("hydrophobic_contacts", r.get("HP", 0.0)) or 0.0),
            "NIS": float(r.get("nis_total", r.get("NIS", 0.0)) or 0.0),
        }
        xp = np.array([[key_map[c] for c in phys_cols]], dtype=np.float64)

        if is_full_plm:
            ch_map = chains_by_complex.get(cid, {})
            if "-" not in cp:
                continue
            ca, cb = cp.split("-", 1)
            s1, s2, i1, i2 = extract_interface_seqs_from_chains(ch_map, ca, cb)
            if not s1 or not s2:
                continue
            e1, e2 = _embed_partner(s1, i1), _embed_partner(s2, i2)
            x_plm = np.concatenate([0.5 * (e1 + e2), np.abs(e1 - e2)], axis=0)[None, :]
            x_all = np.hstack([bundle["sc_phys"].transform(xp) * 2.0, bundle["sc_plm"].transform(x_plm)])
            res_pred = float(0.65 * bundle["ridge"].predict(x_all)[0] + 0.35 * bundle["mlp"].predict(x_all)[0])
        else:
            z = (xp - bundle["mu"]) / bundle["sd"]
            res_pred = float(bundle["ym"] + (z @ bundle["w_r"])[0])

        dg_v2 = dg_v1 + res_pred
        kd_nm = math.exp(dg_v2 / (R_GAS_KCAL * temp_k)) * 1e9
        outputs.append({
            "complex_id": cid,
            "chain_pair": cp,
            "dG_v1_kcal": round(dg_v1, 2),
            "residual_shift_kcal": round(res_pred, 2),
            "dG_v2_tier2_kcal": round(dg_v2, 2),
            "Kd_v2_tier2_nM": round(kd_nm, 3) if kd_nm < 1e9 else float(f"{kd_nm:.3e}"),
            "backbone": backbone,
        })
    return outputs
