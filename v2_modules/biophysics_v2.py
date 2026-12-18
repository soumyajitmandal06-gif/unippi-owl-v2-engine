#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Tier-1 Biophysical Upgrade Modules (Master-Audit Verified)
1. Confidence-Calibrated In-Silico Alanine Scanning (exact per-channel energy + weight/PAE flags)
2. Multi-Seed AF3 Ensemble Contact-Jaccard Stability (model_0..model_4)
3. Molecular Glue Ternary Bridge Cooperativity Audit (dG_ternary - dG_binary)
4. Cooperative Oligomeric RNA Avidity (true RNA-chain grouping + noise filter)
5. Large-Ligand Torsional Entropy (H_rot) & Metal Coordination Geometry
"""
from __future__ import annotations
import math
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
    "ARG","ASN","ASP","CYS","GLN","GLU","HIS","ILE","LEU","LYS",
    "MET","PHE","PRO","SER","THR","TRP","TYR","VAL"
}

def _contact_energy_kcal(c: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Compute exact per-contact energy from UniPPI numeric channel counts."""
    sb = float(c.get("sb", 0) or 0)
    hb = float(c.get("hb", 0) or 0)
    pi = float(c.get("pi", 0) or 0)
    catpi = float(c.get("catpi") if c.get("catpi") is not None else (c.get("cat_pi") or 0))
    hp = float(c.get("hp", 0) or 0)
    xb = float(c.get("xb") if c.get("xb") is not None else (c.get("x_bond") or 0))
    mcoord = float(c.get("mcoord") if c.get("mcoord") is not None else (c.get("metal_coord") or 0))
    e = 1.60*sb + 0.75*hb + 1.10*pi + 1.25*catpi + 0.45*hp + 0.85*xb + 2.10*mcoord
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
    res_map: Dict[str, Dict[str, Any]] = {}

    for c in contacts:
        base_e, tags = _contact_energy_kcal(c)
        raw_w = c.get("weight")
        if raw_w is None:
            raw_w = c.get("weight_w")
        if raw_w is None:
            raw_w = c.get("w_ij", 1.0)
        w_conf = max(0.0, min(1.0, _safe_float(raw_w, 1.0)))
        pae = c.get("pae") if c.get("pae") is not None else c.get("pae_A")
        pae_val = _safe_opt_float(pae)

        for side in ("A", "B"):
            raw_lbl = c.get(f"res_{side.lower()}") or c.get(f"res{side}")
            if not raw_lbl or ":" not in str(raw_lbl):
                continue
            chain, rn_part = str(raw_lbl).split(":", 1)
            m_rn = re.match(r"^([A-Za-z]+)(-?\d+.*)$", rn_part.strip())
            resname = m_rn.group(1).upper() if m_rn else rn_part.strip().upper()
            resnum = m_rn.group(2) if m_rn else ""
            if resname not in MUTABLE_AA:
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


def compute_ensemble_jaccard(model_records: List[Dict[str, Any]], chain_pair: str) -> Dict[str, Any]:
    seed_sets: List[Tuple[str, set]] = []
    uis_vals, dg_vals = [], []
    for rec in model_records:
        if rec.get("chain_pair") != chain_pair:
            continue
        model_id = str(rec.get("complex_id") or f"seed_{len(seed_sets)}")
        contacts = rec.get("contacts") or []
        cset = {f"{c.get('res_a') or c.get('resA')}-{c.get('res_b') or c.get('resB')}" for c in contacts if (c.get("res_a") or c.get("resA"))}
        seed_sets.append((model_id, cset))
        if rec.get("UIS") is not None: uis_vals.append(float(rec["UIS"]))
        if rec.get("dG_uni_kcal") is not None: dg_vals.append(float(rec["dG_uni_kcal"]))
    n = len(seed_sets)
    if n < 2:
        return {"chain_pair": chain_pair, "n_models": n, "mean_jaccard": None, "min_jaccard": None,
                "core_conserved_contacts": len(seed_sets[0][1]) if n == 1 else 0, "stability_tier": "SINGLE_MODEL",
                "uis_mean": round(sum(uis_vals)/len(uis_vals), 4) if uis_vals else None,
                "dg_mean": round(sum(dg_vals)/len(dg_vals), 2) if dg_vals else None}
    jacs = []
    for i in range(n):
        for j in range(i+1, n):
            u = len(seed_sets[i][1] | seed_sets[j][1])
            jacs.append(len(seed_sets[i][1] & seed_sets[j][1]) / u if u else 0.0)
    counts = Counter(k for _, s in seed_sets for k in s)
    min_req = max(2, math.ceil(0.8 * n))
    core = sum(1 for v in counts.values() if v >= min_req)
    mean_j = sum(jacs) / len(jacs)
    tier = "CONSERVED_INTERFACE" if mean_j >= 0.65 else ("MODERATE_FLEXIBILITY" if mean_j >= 0.35 else "UNSTABLE_ENSEMBLE")
    return {"chain_pair": chain_pair, "n_models": n, "mean_jaccard": round(mean_j, 4), "min_jaccard": round(min(jacs), 4),
            "core_conserved_contacts": core, "stability_tier": tier,
            "uis_mean": round(sum(uis_vals)/len(uis_vals), 4) if uis_vals else None,
            "dg_mean": round(sum(dg_vals)/len(dg_vals), 2) if dg_vals else None}


def audit_ternary_glue_cooperativity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compare joint ternary pocket dG(P1+P2-Lig) against strongest single-chain binary affinity min(dG(P1-Lig), dG(P2-Lig))."""
    by_model_pair = {(r.get("complex_id"), r.get("chain_pair")): r for r in records}
    by_pair_fallback = {r.get("chain_pair"): r for r in records}
    audits = []
    for r in records:
        cp = str(r.get("chain_pair") or "")
        mod = str(r.get("modality") or "").upper()
        if "+" not in cp or "-" not in cp:
            continue
        if mod and mod != "TERNARY-GLUE" and not ("GLUE" in mod or "TERNARY" in mod):
            continue
        left, lig = cp.split("-", 1)
        parts = left.split("+")
        if len(parts) != 2:
            continue
        p1, p2 = parts
        cid = r.get("complex_id")
        bin_a = (by_model_pair.get((cid, f"{p1}-{lig}")) or by_model_pair.get((cid, f"{lig}-{p1}"))
                 or by_pair_fallback.get(f"{p1}-{lig}") or by_pair_fallback.get(f"{lig}-{p1}"))
        bin_b = (by_model_pair.get((cid, f"{p2}-{lig}")) or by_model_pair.get((cid, f"{lig}-{p2}"))
                 or by_pair_fallback.get(f"{p2}-{lig}") or by_pair_fallback.get(f"{lig}-{p2}"))
        dg_tern = _safe_float(r.get("dG_uni_kcal"), 0.0)
        dg_a = _safe_float(bin_a.get("dG_uni_kcal"), 0.0) if bin_a else None
        dg_b = _safe_float(bin_b.get("dG_uni_kcal"), 0.0) if bin_b else None
        cand = [x for x in (dg_a, dg_b) if x is not None]
        if not cand:
            continue
        best_bin_lig = min(cand)
        gain = round(dg_tern - best_bin_lig, 2)
        hb_glue = int(_safe_float(r.get("h_bonds"), 0.0))
        audits.append({
            "ternary_pair": cp,
            "binary_partner_pairs": [f"{p1}-{lig}", f"{p2}-{lig}"],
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
    """Group strictly by true RNA chain (unit=='nt') and filter out crystal noise (UIS < 0.30 or dG > -2.0)."""
    by_rna: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        if r.get("modality") != "PROTEIN-RNA": continue
        if _safe_float(r.get("UIS"), 0.0) < 0.30 or _safe_float(r.get("dG_uni_kcal"), 0.0) > -2.0: continue
        cp = str(r.get("chain_pair") or "")
        if "-" not in cp or "+" in cp: continue
        cA, cB = cp.split("-", 1)
        uA = str(r.get("unit_a") or r.get("unitA") or "").lower()
        uB = str(r.get("unit_b") or r.get("unitB") or "").lower()
        rna_c = cA if uA == "nt" else (cB if uB == "nt" else None)
        if not rna_c: continue
        by_rna.setdefault(rna_c, []).append(r)

    oligomers = []
    for rna_c, sub_recs in by_rna.items():
        if len(sub_recs) < 2: continue
        sub_recs = sorted(sub_recs, key=lambda x: _safe_float(x.get("dG_uni_kcal"), 0.0))
        dgs = [_safe_float(x.get("dG_uni_kcal"), 0.0) for x in sub_recs]
        bsas = [_safe_float(x.get("BSA_A2"), 0.0) for x in sub_recs]
        dg_coop = dgs[0] + sum(0.55 * min(0.0, d) for d in dgs[1:]) - 0.85 * math.log(len(sub_recs))
        oligomers.append({"rna_chain": rna_c, "n_protein_subunits": len(sub_recs),
                          "subunit_pairs": [x.get("chain_pair") for x in sub_recs],
                          "best_monomer_dG_kcal": round(dgs[0], 2),
                          "cooperative_avidity_dG_kcal": round(dg_coop, 2),
                          "total_bsa_A2": round(sum(bsas), 1)})
    return oligomers


def estimate_ligand_torsional_penalty(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        mod = str(r.get("modality") or "")
        if "LIGAND" not in mod and "METAL" not in mod and "ION" not in mod: continue
        dg_v1 = _safe_float(r.get("dG_uni_kcal"), 0.0)
        ha = int(r.get("lig_heavy_atoms") or 0)
        est_rot = max(0, int(round(0.22 * max(0, ha - 8)))) if ha > 20 else 0
        h_rot = round(0.10 * max(0, est_rot - 6), 2) if ha >= 50 else 0.0
        mb = int(r.get("metal_coord_bonds") or 0)
        geom = "OCTAHEDRAL_LIKE" if mb >= 6 else ("TETRAHEDRAL_LIKE" if mb >= 4 else ("UNDER_COORDINATED" if mb >= 1 else "NONE"))
        out.append({"chain_pair": r.get("chain_pair"), "modality": mod, "heavy_atoms": ha,
                    "est_rotatable_bonds": est_rot, "torsional_penalty_kcal": h_rot,
                    "dG_v1_kcal": round(dg_v1, 2), "dG_v2_adjusted_kcal": round(dg_v1 + h_rot, 2),
                    "metal_coord_bonds": mb, "metal_geometry_tier": geom})
    return out


def compute_ipsae_from_pae_matrix(pae_mat, idx_a: List[int], idx_b: List[int], pae_cutoff: float = 10.0) -> float | None:
    """
    Dunbrack (2025/2026) ipSAE computed directly on the residue-aligned PAE matrix:
      ipSAE(A->B) = max_{i in A} mean_{j in B, PAE_ij < cutoff} [ 1 / (1 + (PAE_ij / d0(n_i))^2) ]
      d0(L) = max(1.0, 1.24 * (max(L, 27) - 15)^(1/3) - 1.8)
    Returns max(ipSAE(A->B), ipSAE(B->A)), or None if no PAE matrix is present.
    """
    if pae_mat is None or not idx_a or not idx_b:
        return None
    n_pae = len(pae_mat)
    ia = [i for i in idx_a if 0 <= i < n_pae]
    ib = [j for j in idx_b if 0 <= j < n_pae]
    if not ia or not ib:
        return None

    def _directed(src, dst):
        best = 0.0
        for i in src:
            row = pae_mat[i]
            vals = [v for j in dst if 0 <= j < len(row) for v in [_safe_opt_float(row[j])] if v is not None and 0.0 <= v < pae_cutoff]
            nv = len(vals)
            if nv == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(nv, 27) - 15.0) ** (1.0 / 3.0)) - 1.8)
            sc = sum(1.0 / (1.0 + (v / d0) ** 2) for v in vals) / nv
            if sc > best:
                best = sc
        return best

    return round(max(_directed(ia, ib), _directed(ib, ia)), 4)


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
