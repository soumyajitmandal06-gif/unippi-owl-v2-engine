#!/usr/bin/env python3
"""End-to-end verification suite for UniPPI-OWL v2.0 Tier-1 modules."""
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unippi_v1_core as v1
from v2_modules.biophysics_v2 import (
    compute_alanine_hotspots,
    compute_ensemble_jaccard,
    audit_ternary_glue_cooperativity,
)

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 1. Test Multi-Seed Jaccard & Alanine Hotspots on all 5 AF3 models of fold_vip1_bzip61.zip
    vip_zip = os.path.join(root, "benchmarks", "fold_vip1_bzip61.zip")
    with tempfile.TemporaryDirectory() as td:
        files, tmpz = v1._collect_struct_files(vip_zip)
        try:
            all_recs = []
            for sf in sorted(files):
                recs = v1.process_structure_file(sf, td)
                all_recs.extend(recs)
            jac = compute_ensemble_jaccard(all_recs, "A-B")
            assert jac["n_models"] == 5, f"Expected 5 models, got {jac['n_models']}"
            assert jac["mean_jaccard"] is not None and 0.0 <= jac["mean_jaccard"] <= 1.0
            print(f"[PASS] VIP1+bZIP61 5-Seed Jaccard: mean={jac['mean_jaccard']} min={jac['min_jaccard']} core={jac['core_conserved_contacts']} tier={jac['stability_tier']}")

            # Test Alanine Hotspots on model_0
            hotspots = compute_alanine_hotspots(all_recs[0], top_n=5)
            print(f"[PASS] VIP1+bZIP61 Alanine Hotspots (top {len(hotspots)}): {[(h['residue'], h['ddG_ala_conf_kcal'], h['reliability_flag']) for h in hotspots[:3]]}")
        finally:
            if tmpz:
                shutil.rmtree(tmpz, ignore_errors=True)

    # 2. Test Ternary Bridge Cooperativity on 5ZC9.cif
    z5 = os.path.join(root, "benchmarks", "5ZC9.cif")
    with tempfile.TemporaryDirectory() as td:
        recs5 = v1.process_structure_file(z5, td)
        bridges = audit_ternary_glue_cooperativity(recs5)
        assert len(bridges) >= 1, "Expected at least 1 ternary bridge on 5ZC9.cif"
        print(f"[PASS] 5ZC9 Ternary Bridge Audit ({len(bridges)} bridges): {bridges[0]}")

        g_rcg = [x for x in bridges if x["ternary_pair"] == "A+B-B_RCG600"]
        assert g_rcg and g_rcg[0]["glue_driven"] is True and g_rcg[0]["glue_bridge_gain_kcal"] <= -2.0, f"5ZC9 glue failed: {g_rcg}"
        print(f"[PASS] 5ZC9 Glue Cooperativity verified: {g_rcg[0]}")

    from v2_modules.biophysics_v2 import compute_quad_signal_verdict
    assert compute_quad_signal_verdict(0.107, None, None, None, mode="MODE_C_EXP_CRYSTAL") == "EXPERIMENTAL_WEAK_OR_CRYSTAL"
    assert compute_quad_signal_verdict(0.842, None, None, None, mode="MODE_C_EXP_CRYSTAL") == "EXPERIMENTAL_BIOPHYSICAL"
    assert compute_quad_signal_verdict(0.668, 0.508, 0.65, 0.619, mode="MODE_A_PRED_FULL") == "HIGH_CONF_CONSENSUS"
    assert compute_quad_signal_verdict(0.668, 0.508, 0.12, 0.619, mode="MODE_A_PRED_FULL") == "IDR_RESCUED_BINDER"
    print("[PASS] Quad-Signal verdict & experimental-mode regression assertions passed")
    print("\nALL UNIPPI-OWL V2.0 MODULE TESTS PASSED.")

if __name__ == "__main__":
    main()
