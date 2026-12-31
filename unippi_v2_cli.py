#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 CLI — Two-Tier Biophysical Auditing Engine (Tier 1 Local, v2.1.14 Hardened)
Wraps unippi_v1_core.py and appends all 5 Tier-1 v2.0 modules:
  1. Confidence-Calibrated Alanine-Scanning Hotspots (globally ranked)
  2. Multi-Seed AF3 Ensemble Contact-Jaccard Stability
  3. Molecular Glue Ternary Bridge Cooperativity
  4. Cooperative Oligomeric RNA Avidity (per-complex_id)
  5. Large-Ligand & Ternary-Glue Torsional Entropy (H_rot) & Metal Coordination Geometry
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import unippi_v1_core as v1
from v2_modules.tier2_inference import run_tier2_inference_on_records
from v2_modules.biophysics_v2 import (
    compute_alanine_hotspots,
    compute_ensemble_jaccard,
    extract_ensemble_family,
    audit_ternary_glue_cooperativity,
    score_oligomeric_rna_avidity,
    estimate_ligand_torsional_penalty,
    compute_tri_signal_verdict,
    compute_quad_signal_verdict,
)

MODEL_VERSION_V2 = "UniPPI-v2.1.14"


def _csv_safe_cell(val):
    """Neutralize Excel/Calc formula injection on string cells without altering numeric values."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "@", "\t", "\r"):
        return "'" + val
    if isinstance(val, str) and val.startswith("-"):
        try:
            float(val)
            return val
        except ValueError:
            return "'" + val
    return val


def run_v2_audit(input_path: str, out_dir: str, ph: float = 7.2, salt: float = 150.0, temp: float = 298.15, cutoff: float = 5.5, tier2_model_path=None, split_chains=None, force_mode: str = "auto"):
    import math as _m
    bad_params = []
    if not _m.isfinite(temp) or temp <= 0.0:
        bad_params.append(f"--temp={temp} (must be > 0 K)")
    if not _m.isfinite(ph) or ph < 0.0 or ph > 14.0:
        bad_params.append(f"--ph={ph} (must be in [0, 14])")
    if not _m.isfinite(salt) or salt < 0.0:
        bad_params.append(f"--salt={salt} (must be >= 0 mM)")
    if not _m.isfinite(cutoff) or cutoff <= 0.0:
        bad_params.append(f"--cutoff={cutoff} (must be > 0 A)")
    if bad_params:
        print(f"[{MODEL_VERSION_V2} ERROR] Physically invalid parameter(s): {', '.join(bad_params)}", file=sys.stderr)
        sys.exit(2)
    if not Path(input_path).exists():
        print(f"[{MODEL_VERSION_V2} ERROR] Input path not found: {input_path}", file=sys.stderr)
        sys.exit(2)
    if tier2_model_path and not Path(tier2_model_path).exists():
        raise FileNotFoundError(f"Tier-2 model file not found: {tier2_model_path}")

    import zipfile as _zf
    try:
        files, tmpz = v1._collect_struct_files(input_path)
    except _zf.BadZipFile as _bze:
        print(f"[{MODEL_VERSION_V2} ERROR] Invalid or corrupted ZIP archive: {input_path} ({_bze})", file=sys.stderr)
        sys.exit(1)
    if not files:
        if tmpz:
            shutil.rmtree(tmpz, ignore_errors=True)
        print(f"[{MODEL_VERSION_V2} ERROR] No structure files (.pdb/.cif/.zip) found in: {input_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    all_recs = []
    chains_by_complex = {}
    total_atoms_parsed = 0
    try:
        for sf in sorted(files):
            _chk_atoms, _ = v1.parse_structure_file(sf)
            total_atoms_parsed += len(_chk_atoms)
            recs = v1.process_structure_file(
                sf, out_dir, temp_k=temp, ionic_mM=salt, ph_val=ph, cutoff_a=cutoff,
                split_chain=split_chains, force_mode=force_mode,
            )
            all_recs.extend(recs)
            if tier2_model_path and recs and _chk_atoms:
                _, _chains = v1.build_residues(_chk_atoms, auto_split_monomer=(not bool(split_chains)))
                if split_chains and ":" in split_chains:
                    _sc_cid, _sc_spec = [x.strip() for x in split_chains.split(":", 1)]
                    if _sc_cid in _chains:
                        _src_list = _chains[_sc_cid]
                        _d1, _d2 = [], []
                        import re as _re_sc
                        if "," in _sc_spec:
                            _parts = [x.strip() for x in _sc_spec.split(",")]
                            if len(_parts) == 2:
                                _m1 = _re_sc.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", _parts[0])
                                _m2 = _re_sc.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", _parts[1])
                                if _m1 and _m2:
                                    _lo1, _hi1 = int(_m1.group(1)), int(_m1.group(2))
                                    _lo2, _hi2 = int(_m2.group(1)), int(_m2.group(2))
                                    for _res in _src_list:
                                        if _lo1 <= _res.res_seq <= _hi1:
                                            _d1.append(_res)
                                        elif _lo2 <= _res.res_seq <= _hi2:
                                            _d2.append(_res)
                        elif _re_sc.fullmatch(r"-?\d+", _sc_spec):
                            _cut_res = int(_sc_spec)
                            for _res in _src_list:
                                (_d1 if _res.res_seq <= _cut_res else _d2).append(_res)
                        if _d1 and _d2:
                            del _chains[_sc_cid]
                            _chains[f"{_sc_cid}_D1"] = _d1
                            _chains[f"{_sc_cid}_D2"] = _d2
                for _r in recs:
                    _cid = str(_r.get("complex_id") or "")
                    if _cid:
                        chains_by_complex[_cid] = _chains
    finally:
        if tmpz:
            shutil.rmtree(tmpz, ignore_errors=True)

    if total_atoms_parsed == 0:
        print(f"[{MODEL_VERSION_V2} ERROR] No valid atomic coordinates parsed from input: {input_path}", file=sys.stderr)
        sys.exit(1)

    # 1. Alanine-scanning hotspots across all protein interfaces (globally sorted for top_alanine_hotspots)
    hotspot_rows = []
    for r in all_recs:
        for h in compute_alanine_hotspots(r, top_n=12):
            hotspot_rows.append({"complex_id": r.get("complex_id"), "chain_pair": r.get("chain_pair"), **h})
    top_hotspots_sorted = sorted(
        hotspot_rows,
        key=lambda x: (
            -float(x.get("ddG_ala_conf_kcal", 0.0)),
            -float(x.get("ddG_ala_raw_kcal", 0.0)),
            str(x.get("complex_id") or ""),
            str(x.get("chain_pair") or ""),
            str(x.get("residue") or ""),
        ),
    )

    # 2. Multi-seed Jaccard stability grouped strictly by (ensemble_family, chain_pair)
    unique_fam_pairs = sorted(set(
        (extract_ensemble_family(r.get("complex_id") or ""), r.get("chain_pair"))
        for r in all_recs if r.get("chain_pair")
    ))
    jaccard_summary = []
    for fam, cp in unique_fam_pairs:
        jrec = compute_ensemble_jaccard(all_recs, cp, ensemble_family=fam)
        jrec["ensemble_family"] = fam
        jaccard_summary.append(jrec)

    # 3. Ternary glue bridge cooperativity
    glue_audits = audit_ternary_glue_cooperativity(all_recs)

    # 4. Oligomeric RNA avidity (strictly per-complex_id)
    rna_avidity = score_oligomeric_rna_avidity(all_recs)

    # 5. Ligand & ternary-glue torsional entropy & metal geometry
    lig_metal = estimate_ligand_torsional_penalty(all_recs)

    # Save structured v2 outputs
    jac_by_fam_pair = {(j.get("ensemble_family"), j["chain_pair"]): j["mean_jaccard"] for j in jaccard_summary}
    tri_audit = []
    for r in all_recs:
        mj = jac_by_fam_pair.get((extract_ensemble_family(r.get("complex_id") or ""), r.get("chain_pair")))
        v = compute_quad_signal_verdict(float(r.get("UIS", 0.0)), r.get("ipsae"), r.get("pdockq2"), mj, r.get("mode", "MODE_C_EXP_CRYSTAL"))
        tri_audit.append({"complex_id": r.get("complex_id"), "chain_pair": r.get("chain_pair"), "mode": r.get("mode"), "UIS": r.get("UIS"), "ipsae": r.get("ipsae"), "pdockq2": r.get("pdockq2"), "mean_jaccard": mj, "quad_signal_verdict": v, "tri_signal_verdict": v})
    report = {
        "model_version": MODEL_VERSION_V2,
        "input": input_path,
        "n_structures": len(files),
        "n_interfaces": len(all_recs),
        "ensemble_jaccard": jaccard_summary,
        "tri_signal_audit": tri_audit,
        "ternary_glue_bridges": glue_audits,
        "oligomeric_rna_avidity": rna_avidity,
        "ligand_torsional_and_metal": lig_metal,
        "top_alanine_hotspots": top_hotspots_sorted[:30],
    }
    rep_path = Path(out_dir) / "v2_full_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if tier2_model_path:
        t2_preds = run_tier2_inference_on_records(all_recs, chains_by_complex, tier2_model_path, temp_k=temp)
        report["tier2_plm_predictions"] = t2_preds
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  [Tier-2] Computed {len(t2_preds)} real Tier-2 prediction(s)")

    if hotspot_rows:
        hs_csv = Path(out_dir) / "v2_alanine_hotspots.csv"
        cols = ["complex_id", "chain_pair", "residue", "ddG_ala_conf_kcal", "ddG_ala_raw_kcal", "n_contacts", "mean_weight", "mean_pae", "reliability_flag"]
        with open(hs_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for row in hotspot_rows:
                w.writerow({k: _csv_safe_cell(row.get(k)) for k in cols})

    print(f"\n[{MODEL_VERSION_V2}] Audited {len(files)} structure(s), {len(all_recs)} interface(s) -> {rep_path}")
    for j in jaccard_summary[:5]:
        print(f"  [Jaccard] {j['chain_pair']:<16} models={j['n_models']} meanJ={j['mean_jaccard']} core={j['core_conserved_contacts']} tier={j['stability_tier']}")
    for h in top_hotspots_sorted[:5]:
        print(f"  [Hotspot] {h['chain_pair']} {h['residue']:<12} ddG_conf={h['ddG_ala_conf_kcal']:+.2f} kcal/mol [{h['reliability_flag']}]")
    for o in rna_avidity[:3]:
        print(f"  [RNA-Oligo] RNA={o['rna_chain']} subunits={o['n_protein_subunits']} mono={o['best_monomer_dG_kcal']} -> coop={o['cooperative_avidity_dG_kcal']} kcal/mol")
    return report


def main():
    ap = argparse.ArgumentParser(description="UniPPI-OWL v2.0 Tier-1 Biophysical Auditing CLI")
    ap.add_argument("-i", "--input", required=True, help="Input .cif, .pdb, .zip, or directory")
    ap.add_argument("-o", "--output", default="./unippi_v2_results", help="Output directory")
    ap.add_argument("--tier2", default=None, help="Optional path to trained unippi_v2_tier2_model.pkl")
    ap.add_argument("--ph", type=float, default=7.2)
    ap.add_argument("--salt", type=float, default=150.0)
    ap.add_argument("--temp", type=float, default=298.15)
    ap.add_argument("--cutoff", type=float, default=5.5)
    ap.add_argument("--split-chains", default=None, help="Optional domain split spec, e.g. 'A:1-38,39-76'")
    ap.add_argument("--mode", default="auto", choices=["auto", "exp", "pred", "MODE_A_PRED_FULL", "MODE_B_PRED_COORD", "MODE_C_EXP_CRYSTAL"], help="Confidence mode override (default: auto; use 'exp' for headerless Cryo-EM/X-ray PDBs)")
    args = ap.parse_args()
    try:
        run_v2_audit(args.input, args.output, ph=args.ph, salt=args.salt, temp=args.temp, cutoff=args.cutoff, tier2_model_path=args.tier2, split_chains=args.split_chains, force_mode=args.mode)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
