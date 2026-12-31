#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Tier-1 Biophysical Upgrade Modules (v2.1.3 Forensic-Audit Hardened)
1. Confidence-Calibrated In-Silico Alanine Scanning (exact per-channel energy + weight/PAE flags)
2. Multi-Seed AF3 Ensemble Contact-Jaccard Stability (model_0..model_4)
3. Molecular Glue Ternary Bridge Cooperativity Audit (dG_ternary - dG_binary)
4. Cooperative Oligomeric RNA Avidity (per-complex_id true RNA-chain grouping + subunit deduplication)
5. Large-Ligand & Ternary-Glue Torsional Entropy (H_rot) & Metal Coordination Geometry
"""
from __future__ import annotations
import math
import numbers
import re
from collections import Counter
from typing import Dict, List, Tuple, Any


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


MUTABLE_AA = {
    "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
}
HOTSPOT_CANONICAL_AA = {
    "MSE": "MET", "HID": "HIS", "HIE": "HIS", "HIP": "HIS",
    "SEP": "SER", "TPO": "THR", "PTR": "TYR",
    "CSO": "CYS", "CME": "CYS", "CSD": "CYS", "OCS": "CYS", "CAS": "CYS", "CSS": "CYS", "SEC": "CYS",
    "MLY": "LYS", "M3L": "LYS", "ALY": "LYS", "KCX": "LYS", "LLP": "LYS", "PYL": "LYS",
    "HYP": "PRO", "TYS": "TYR", "PCA": "GLU", "CGU": "GLU", "FME": "MET", "M3R": "ARG", "SNN": "ASN",
    "DAR": "ARG", "DAS": "ASP", "DCY": "CYS", "DGL": "GLU", "DGN": "GLN", "DHI": "HIS",
    "DIL": "ILE", "DLE": "LEU", "DLY": "LYS", "MED": "MET", "DPN": "PHE", "DPR": "PRO",
    "DSN": "SER", "DTH": "THR", "DTR": "TRP", "DTY": "TYR", "DVA": "VAL",
}


def _contact_energy_kcal(c: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Compute exact per-contact energy from UniPPI numeric channel counts."""
    sb = max(0.0, _safe_float(c.get("sb"), 0.0))
    hb = max(0.0, _safe_float(c.get("hb"), 0.0))
    pi = max(0.0, _safe_float(c.get("pi"), 0.0))
    catpi = max(0.0, _safe_float(c.get("catpi") if c.get("catpi") is not None else c.get("cat_pi"), 0.0))
    hp = max(0.0, _safe_float(c.get("hp"), 0.0))
    xb = max(0.0, _safe_float(c.get("xb") if c.get("xb") is not None else c.get("x_bond"), 0.0))
    mcoord = max(0.0, _safe_float(c.get("mcoord") if c.get("mcoord") is not None else c.get("metal_coord"), 0.0))
    e = 1.60 * sb + 0.75 * hb + 1.10 * pi + 1.25 * catpi + 0.45 * hp + 0.85 * xb + 2.10 * mcoord
    tags = []
    if sb: tags.append("SB")
    if hb: tags.append("HB")
    if pi: tags.append("PI")
    if catpi: tags.append("CATPI")
    if hp: tags.append("HP")
    if xb: tags.append("XB")
    if mcoord: tags.append("METAL")
    if e <= 0.0:
        return 0.15, ["VDW"]
    return e, tags


def compute_alanine_hotspots(pair_record: Dict[str, Any], top_n: int = 15) -> List[Dict[str, Any]]:
    contacts = pair_record.get("contacts") or pair_record.get("contact_list") or []
    if not isinstance(contacts, (list, tuple)):
        contacts = []
    res_map: Dict[str, Dict[str, Any]] = {}

    for c in contacts:
        if not isinstance(c, dict):
            continue
        base_e, tags = _contact_energy_kcal(c)
        raw_w = c.get("weight")
        if raw_w is None:
            raw_w = c.get("weight_w")
        if raw_w is None:
            raw_w = c.get("w_ij", 1.0)
        w_conf = max(0.0, min(1.0, _safe_float(raw_w, 1.0)))
        pae = c.get("pae") if c.get("pae") is not None else c.get("pae_A")
        pae_val = _safe_opt_float(pae)
        if pae_val is not None and pae_val < 0.0:
            pae_val = 0.0

        for side in ("A", "B"):
            raw_lbl = c.get(f"res_{side.lower()}") or c.get(f"res{side}")
            if not raw_lbl or ":" not in str(raw_lbl):
                continue
            chain, rn_part = str(raw_lbl).split(":", 1)
            m_rn = re.match(r"^([A-Za-z]+)(-?\d+.*)$", rn_part.strip())
            resname = m_rn.group(1).upper() if m_rn else rn_part.strip().upper()
            resnum = m_rn.group(2) if m_rn else ""
            canon_rn = HOTSPOT_CANONICAL_AA.get(resname, resname)
            if canon_rn not in MUTABLE_AA:
                continue
            rkey = f"{chain}:{resname}{resnum}"
            if rkey not in res_map:
                res_map[rkey] = {
                    "residue": rkey, "chain": chain, "resname": resname, "resseq": resnum,
                    "ddG_ala_raw_kcal": 0.0, "ddG_ala_conf_kcal": 0.0, "n_contacts": 0,
                    "weights": [], "pae_vals": [], "types": set(),
                }
            e = res_map[rkey]
            e["ddG_ala_raw_kcal"] += base_e
            e["ddG_ala_conf_kcal"] += base_e * w_conf
            e["n_contacts"] += 1
            e["weights"].append(w_conf)
            e["types"].update(tags)
            if pae_val is not None:
                e["pae_vals"].append(pae_val)

    results = []
    for e in res_map.values():
        mean_w = sum(e["weights"]) / len(e["weights"]) if e["weights"] else 1.0
        mean_pae = sum(e["pae_vals"]) / len(e["pae_vals"]) if e["pae_vals"] else None
        ddg_raw = round(e["ddG_ala_raw_kcal"], 2)
        ddg_conf = round(e["ddG_ala_conf_kcal"], 2)
        low_conf = (mean_w < 0.35) or (mean_pae is not None and mean_pae > 8.0)
        if ddg_raw >= 1.5 and low_conf:
            flag = "LOW_CONF_AF3_ARTIFACT"
        elif ddg_conf >= 2.0:
            flag = "HIGH_CONF_HOTSPOT"
        elif ddg_conf >= 1.0:
            flag = "MODERATE_HOTSPOT"
        else:
            flag = "NEUTRAL"
        results.append({
            "residue": e["residue"], "chain": e["chain"], "resname": e["resname"], "resseq": e["resseq"],
            "ddG_ala_raw_kcal": ddg_raw, "ddG_ala_conf_kcal": ddg_conf,
            "n_contacts": e["n_contacts"], "mean_weight": round(mean_w, 3),
            "mean_pae": round(mean_pae, 2) if mean_pae is not None else None,
            "interaction_types": sorted(e["types"]), "reliability_flag": flag,
        })
    results.sort(key=lambda x: (-x["ddG_ala_conf_kcal"], -x["ddG_ala_raw_kcal"], x["residue"]))
    return results[:top_n]


def extract_ensemble_family(complex_id: str) -> str:
    """Normalize AF3/Boltz/Chai seed/model/rank suffixes to group only true ensemble replicates together."""
    s = str(complex_id or "").strip()
    if not s:
        return "default"
    s = re.sub(r"(?:[_\-.]?(?:model|sample|seed|rank|pred|frame)[_\-.]?\d+)+$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[_\-.]+\d+$", "", s)
    return s or str(complex_id or "default")


def compute_ensemble_jaccard(
    model_records: List[Dict[str, Any]],
    chain_pair: str,
    ensemble_family: str | None = None,
) -> Dict[str, Any]:
    seed_sets: List[Tuple[str, set]] = []
    uis_vals, dg_vals = [], []
    families_seen = set()
    for rec in model_records:
        if rec.get("chain_pair") != chain_pair:
            continue
        model_id = str(rec.get("complex_id") or f"seed_{len(seed_sets)}")
        fam = extract_ensemble_family(model_id)
        if ensemble_family is not None and fam != ensemble_family:
            continue
        families_seen.add(fam)
        contacts = rec.get("contacts") or []
        if not isinstance(contacts, (list, tuple)):
            contacts = []
        cset = {
            f"{c.get('res_a') or c.get('resA')}-{c.get('res_b') or c.get('resB')}"
            for c in contacts
            if isinstance(c, dict) and (c.get("res_a") or c.get("resA"))
        }
        seed_sets.append((model_id, cset))
        for _k, _dst in (("UIS", uis_vals), ("dG_uni_kcal", dg_vals)):
            _v = rec.get(_k)
            if _v is not None:
                try:
                    _fv = float(_v)
                    if math.isfinite(_fv):
                        _dst.append(_fv)
                except (TypeError, ValueError):
                    pass
    n = len(seed_sets)
    if ensemble_family is None and len(families_seen) > 1:
        return {"chain_pair": chain_pair, "n_models": n, "mean_jaccard": None, "min_jaccard": None,
                "core_conserved_contacts": 0, "stability_tier": "MULTI_COMPLEX_BATCH",
                "uis_mean": round(sum(uis_vals) / len(uis_vals), 4) if uis_vals else None,
                "dg_mean": round(sum(dg_vals) / len(dg_vals), 2) if dg_vals else None}
    if n < 2:
        return {"chain_pair": chain_pair, "n_models": n, "mean_jaccard": None, "min_jaccard": None,
                "core_conserved_contacts": len(seed_sets[0][1]) if n == 1 else 0, "stability_tier": "SINGLE_MODEL",
                "uis_mean": round(sum(uis_vals) / len(uis_vals), 4) if uis_vals else None,
                "dg_mean": round(sum(dg_vals) / len(dg_vals), 2) if dg_vals else None}
    jacs = []
    for i in range(n):
        for j in range(i + 1, n):
            u = len(seed_sets[i][1] | seed_sets[j][1])
            jacs.append(len(seed_sets[i][1] & seed_sets[j][1]) / u if u else 0.0)
    counts = Counter(k for _, s in seed_sets for k in s)
    min_req = max(2, math.ceil(0.8 * n))
    core = sum(1 for v in counts.values() if v >= min_req)
    mean_j = sum(jacs) / len(jacs)
    tier = "CONSERVED_INTERFACE" if mean_j >= 0.65 else ("MODERATE_FLEXIBILITY" if mean_j >= 0.35 else "UNSTABLE_ENSEMBLE")
    return {"chain_pair": chain_pair, "n_models": n, "mean_jaccard": round(mean_j, 4), "min_jaccard": round(min(jacs), 4),
            "core_conserved_contacts": core, "stability_tier": tier,
            "uis_mean": round(sum(uis_vals) / len(uis_vals), 4) if uis_vals else None,
            "dg_mean": round(sum(dg_vals) / len(dg_vals), 2) if dg_vals else None}


def audit_ternary_glue_cooperativity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compare joint ternary/quaternary pocket dG(P1+P2[+...]-Lig) strictly against same-complex binary affinities min(dG(Pi-Lig))."""
    by_model_pair = {(r.get("complex_id"), r.get("chain_pair")): r for r in records}
    audits = []
    for r in records:
        cp = str(r.get("chain_pair") or "")
        mod = str(r.get("modality") or "").upper()
        if "+" not in cp or "-" not in cp:
            continue
        if mod and mod != "TERNARY-GLUE" and not ("GLUE" in mod or "TERNARY" in mod):
            continue
        left, lig = cp.rsplit("-", 1)
        parts = [p for p in left.split("+") if p]
        if len(parts) < 2:
            continue
        cid = r.get("complex_id")
        partner_bins = [
            by_model_pair.get((cid, f"{p}-{lig}")) or by_model_pair.get((cid, f"{lig}-{p}"))
            for p in parts
        ]
        dg_tern = _safe_opt_float(r.get("dG_uni_kcal"))
        if dg_tern is None:
            continue
        partner_dgs = [_safe_opt_float(b.get("dG_uni_kcal")) if b else None for b in partner_bins]
        if any(b is not None and dg is None for b, dg in zip(partner_bins, partner_dgs)):
            continue
        cand = [x for x in partner_dgs if x is not None]
        if not cand:
            continue
        best_bin_lig = min(cand)
        gain = round(dg_tern - best_bin_lig, 2)
        hb_glue = int(_safe_float(r.get("h_bonds"), 0.0))
        partner_pair_lbls = [
            (b.get("chain_pair") if b and b.get("chain_pair") else f"{p}-{lig}")
            for p, b in zip(parts, partner_bins)
        ]
        dg_a = partner_dgs[0]
        dg_b = partner_dgs[1] if len(partner_dgs) > 1 else None
        audits.append({
            "complex_id": cid,
            "ternary_pair": cp,
            "binary_partner_pairs": partner_pair_lbls,
            "dG_ternary_kcal": round(dg_tern, 2),
            "dG_binary_partner_a_kcal": round(dg_a, 2) if dg_a is not None else None,
            "dG_binary_partner_b_kcal": round(dg_b, 2) if dg_b is not None else None,
            "best_binary_lig_dG_kcal": round(best_bin_lig, 2),
            "glue_bridge_gain_kcal": gain,
            "glue_h_bonds": hb_glue,
            "glue_driven": (gain <= -2.0 and hb_glue >= 1),
        })
    return audits


def score_oligomeric_rna_avidity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group strictly by (complex_id, true RNA chain) and deduplicate protein partner chains
    so multi-seed AF3 ensembles of a monomer Protein-RNA complex are never misclassified as oligomers.
    """
    by_model_rna: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for r in records:
        if r.get("modality") != "PROTEIN-RNA":
            continue
        if _safe_float(r.get("UIS"), 0.0) < 0.30 or _safe_float(r.get("dG_uni_kcal"), 0.0) > -2.0:
            continue
        cp = str(r.get("chain_pair") or "")
        if "-" not in cp or "+" in cp:
            continue
        uA = str(r.get("unit_a") or r.get("unitA") or "").lower()
        uB = str(r.get("unit_b") or r.get("unitB") or "").lower()
        # Use explicit chain_a/chain_b if present; otherwise split from right when RNA is partner B (handles hyphenated protein IDs like A-1-R)
        if r.get("chain_a") and r.get("chain_b"):
            cA, cB = str(r["chain_a"]), str(r["chain_b"])
        elif uB == "nt" and uA != "nt":
            cA, cB = cp.rsplit("-", 1)
        else:
            cA, cB = cp.split("-", 1)
        if uA == "nt" and uB != "nt":
            rna_c, prot_c = cA, cB
        elif uB == "nt" and uA != "nt":
            rna_c, prot_c = cB, cA
        else:
            continue
        cid = str(r.get("complex_id") or "default")
        slot = by_model_rna.setdefault((cid, rna_c), {})
        # Keep the strongest record per unique protein subunit within the same complex_id
        if prot_c not in slot or _safe_float(r.get("dG_uni_kcal"), 0.0) < _safe_float(slot[prot_c].get("dG_uni_kcal"), 0.0):
            slot[prot_c] = r

    oligomers = []
    for (cid, rna_c), prot_map in by_model_rna.items():
        if len(prot_map) < 2:
            continue
        sub_recs = sorted(prot_map.values(), key=lambda x: _safe_float(x.get("dG_uni_kcal"), 0.0))
        dgs = [_safe_float(x.get("dG_uni_kcal"), 0.0) for x in sub_recs]
        bsas = [_safe_float(x.get("BSA_A2"), 0.0) for x in sub_recs]
        dg_coop = dgs[0] + sum(0.55 * min(0.0, d) for d in dgs[1:]) - 0.85 * math.log(len(sub_recs))
        oligomers.append({
            "complex_id": cid,
            "rna_chain": rna_c,
            "n_protein_subunits": len(sub_recs),
            "subunit_pairs": [x.get("chain_pair") for x in sub_recs],
            "best_monomer_dG_kcal": round(dgs[0], 2),
            "cooperative_avidity_dG_kcal": round(dg_coop, 2),
            "total_bsa_A2": round(sum(bsas), 1),
        })
    return oligomers


def estimate_ligand_torsional_penalty(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        mod = str(r.get("modality") or "").upper()
        if not any(k in mod for k in ("LIGAND", "METAL", "ION", "TERNARY", "GLUE")):
            continue
        dg_v1 = _safe_opt_float(r.get("dG_uni_kcal"))
        ha = max(0, int(r.get("lig_heavy_atoms") or 0))
        est_rot = max(0, int(round(0.22 * max(0, ha - 8)))) if ha > 20 else 0
        h_rot = round(0.10 * max(0, est_rot - 6), 2) if ha >= 50 else 0.0
        mb = max(0, int(r.get("metal_coord_bonds") or 0))
        geom = "OCTAHEDRAL_LIKE" if mb >= 6 else ("TETRAHEDRAL_LIKE" if mb >= 4 else ("UNDER_COORDINATED" if mb >= 1 else "NONE"))
        out.append({
            "complex_id": r.get("complex_id"),
            "chain_pair": r.get("chain_pair"),
            "modality": mod,
            "heavy_atoms": ha,
            "est_rotatable_bonds": est_rot,
            "torsional_penalty_kcal": h_rot,
            "dG_v1_kcal": round(dg_v1, 2) if dg_v1 is not None else None,
            "dG_v2_adjusted_kcal": round(dg_v1 + h_rot, 2) if dg_v1 is not None else None,
            "metal_coord_bonds": mb,
            "metal_geometry_tier": geom,
        })
    return out


def compute_ipsae_from_pae_matrix(pae_mat, idx_a: List[int], idx_b: List[int], pae_cutoff: float = 10.0) -> float | None:
    """
    Dunbrack (2025/2026) ipSAE computed directly on the residue-aligned PAE matrix:
      ipSAE(A->B) = max_{i in A} mean_{j in B, 0 <= PAE_ij < cutoff} [ 1 / (1 + (PAE_ij / d0(n_i))^2) ]
      d0(L) = max(1.0, 1.24 * (max(L, 27) - 15)^(1/3) - 1.8)
    Validates index bounds strictly and returns None if no valid non-negative PAE entries exist.
    """
    if pae_mat is None or not idx_a or not idx_b:
        return None
    n_pae = len(pae_mat)
    if n_pae == 0:
        return None
    def _is_valid_idx(x) -> bool:
        return (not isinstance(x, bool)) and isinstance(x, numbers.Integral)

    norm_a = [int(i) for i in idx_a if _is_valid_idx(i)]
    norm_b = [int(j) for j in idx_b if _is_valid_idx(j)]
    if len(norm_a) != len(idx_a) or len(norm_b) != len(idx_b):
        raise ValueError("PAE indices must be non-boolean integers")
    if any(i < 0 or i >= n_pae for i in norm_a) or any(j < 0 or j >= n_pae for j in norm_b):
        raise ValueError(f"PAE index out of bounds for {n_pae}x{n_pae} matrix")

    def _directed(src, dst):
        best = 0.0
        any_valid_pae = False
        for i in src:
            row = pae_mat[i]
            if row is None or isinstance(row, (str, bytes)) or not hasattr(row, "__len__") or not hasattr(row, "__getitem__"):
                continue
            vals = []
            for j in dst:
                if j >= len(row):
                    raise ValueError(f"PAE column index {j} out of bounds for row {i} (len={len(row)})")
                v = _safe_opt_float(row[j])
                if v is None or v < 0.0:
                    continue
                any_valid_pae = True
                if v < pae_cutoff:
                    vals.append(v)
            nv = len(vals)
            if nv == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(nv, 27) - 15.0) ** (1.0 / 3.0)) - 1.8)
            sc = sum(1.0 / (1.0 + (v / d0) ** 2) for v in vals) / nv
            if sc > best:
                best = sc
        return best, any_valid_pae

    b1, ok1 = _directed(norm_a, norm_b)
    b2, ok2 = _directed(norm_b, norm_a)
    if not (ok1 or ok2):
        return None
    return round(max(b1, b2), 4)


def compute_quad_signal_verdict(
    uis_w: float | None,
    ipsae: float | None,
    pdockq2: float | None = None,
    mean_jaccard: float | None = None,
    mode: str = "MODE_C_EXP_CRYSTAL",
) -> str:
    """Quad-Signal Consensus Verdict combining UIS_weighted + Dunbrack ipSAE + Zhu pDockQ2 + Ensemble Jaccard."""
    uis_val = _safe_float(uis_w, 0.0)
    if "EXP" in str(mode or "").upper():
        return "EXPERIMENTAL_BIOPHYSICAL" if uis_val >= 0.45 else "EXPERIMENTAL_WEAK_OR_CRYSTAL"
    ip_v = _safe_opt_float(ipsae); pd2_v = _safe_opt_float(pdockq2); jac_v = _safe_opt_float(mean_jaccard)
    ip_ok = (ip_v is None) or (ip_v >= 0.45)
    pd2_ok = (pd2_v is None) or (pd2_v >= 0.23)
    jac_ok = (jac_v is None) or (jac_v >= 0.45)
    has_aux_signal = (ip_v is not None) or (pd2_v is not None) or (jac_v is not None)
    if uis_val >= 0.45 and not has_aux_signal:
        return "UIS_ONLY_PASS"
    if uis_val >= 0.45 and ip_ok and pd2_ok and jac_ok:
        return "HIGH_CONF_CONSENSUS"
    if uis_val >= 0.45 and (not ip_ok or not pd2_ok or not jac_ok):
        return "IDR_RESCUED_BINDER"
    if uis_val >= 0.25 or (ip_v is not None and ip_v >= 0.45) or (pd2_v is not None and pd2_v >= 0.23):
        return "BORDERLINE_FLEXIBLE"
    return "LIKELY_HALLUCINATION"


def compute_tri_signal_verdict(
    uis_w: float | None,
    ipsae: float | None,
    mean_jaccard: float | None,
    mode: str = "MODE_C_EXP_CRYSTAL",
    pdockq2: float | None = None,
) -> str:
    """Backward-compatible wrapper around compute_quad_signal_verdict."""
    return compute_quad_signal_verdict(uis_w, ipsae, pdockq2=pdockq2, mean_jaccard=mean_jaccard, mode=mode)
