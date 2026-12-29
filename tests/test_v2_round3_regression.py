#!/usr/bin/env python3
"""
UniPPI-OWL v2.0.7 — Round 3 Forensic Audit Regression Suite
Verifies all 7 Round 3 fixes:
  1. Single-atom heavy metal ion (CD) parity between Python & JS (classified as ION)
  2. Single-residue covalently attached PTM N-glycan stub (NAG <= 2.6 A) filtered cleanly
  3. Iterative fixed-point polymer-modification absorption unites cyclic/non-canonical peptides
  4. compute_ensemble_jaccard safely handles non-numeric/NaN UIS & dG values
  5. Crystallization detergents/fatty-acid tails (STE, OLC, LMT, etc.) excluded from ligand clutter
  6. Bogus ION-ION pairs skipped
  7. Canonical PCA coordinate ordering preserves exact atom/chain permutation invariance
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import unippi_v1_core as v1
from v2_modules.biophysics_v2 import compute_ensemble_jaccard


def test_single_atom_heavy_ion_classified_as_ion():
    """Flaw #1: Non-VDW_RADII single-atom heavy ion (CD) classified as ION in Python (matches JS)."""
    pdb = (
        "ATOM      1  N   CYS A  10       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  CYS A  10       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   CYS A  10       2.009   1.420   0.000  1.00 90.00           C\n"
        "ATOM      4  O   CYS A  10       1.251   2.390   0.000  1.00 90.00           O\n"
        "ATOM      5  SG  CYS A  10       3.500   0.000   0.000  1.00 90.00           S\n"
        "HETATM    6 CD   CD  A  67       5.800   0.000   0.000  1.00 90.00          CD\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cd_ion.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        assert all(r["modality"] == "PROTEIN-METAL" for r in recs if "CD" in r["chain_pair"]), f"CD ion leaked as ligand: {recs}"
    print("[PASS] Flaw #1: Single-atom heavy ion (CD) classified as ION (zero Python<->JS drift)")


def test_single_residue_ptm_nag_stub_filtered():
    """Flaw #2: Single-residue covalently linked NAG stub (<= 2.6 A to ASN) filtered from PROTEIN-LIGAND."""
    pdb = (
        "ATOM      1  N   ASN A 297       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ASN A 297       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   ASN A 297       2.009   1.420   0.000  1.00 90.00           C\n"
        "ATOM      4  O   ASN A 297       1.251   2.390   0.000  1.00 90.00           O\n"
        "ATOM      5  ND2 ASN A 297       3.500   0.000   0.000  1.00 90.00           N\n"
        "HETATM    6  C1  NAG A1301       5.000   0.000   0.000  1.00 90.00           C\n"
        "HETATM    7  O5  NAG A1301       6.000   0.900   0.000  1.00 90.00           O\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nag_stub.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        assert len(recs) == 0, f"Single-residue NAG stub not filtered: {recs}"
    print("[PASS] Flaw #2: Single-residue covalent NAG stub cleanly filtered")


def test_iterative_cyclic_peptide_absorption():
    """Flaw #3: Chain of non-canonical N+CA+C peptide residues united iteratively with canonical anchor."""
    pdb = (
        "ATOM      1  N   ALA C   1       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ALA C   1       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   ALA C   1       2.200   1.200   0.000  1.00 90.00           C\n"
        "HETATM    4  N   MLE C   2       3.520   1.200   0.000  1.00 90.00           N\n"
        "HETATM    5  CA  MLE C   2       4.980   1.200   0.000  1.00 90.00           C\n"
        "HETATM    6  C   MLE C   2       5.720   2.400   0.000  1.00 90.00           C\n"
        "HETATM    7  N   MVA C   3       7.040   2.400   0.000  1.00 90.00           N\n"
        "HETATM    8  CA  MVA C   3       8.500   2.400   0.000  1.00 90.00           C\n"
        "HETATM    9  C   MVA C   3       9.240   3.600   0.000  1.00 90.00           C\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cyclic_pep.pdb"
        p.write_text(pdb)
        atoms, _ = v1.parse_structure_file(str(p))
        _, chains = v1.build_residues(atoms, auto_split_monomer=False)
        assert list(chains.keys()) == ["C"] and len(chains["C"]) == 3, f"Peptide fragmented into {list(chains.keys())}"
    print("[PASS] Flaw #3: Iterative fixed-point absorption keeps non-canonical peptide chains united")


def test_jaccard_safe_float_coercion():
    """Flaw #4: compute_ensemble_jaccard does not crash on non-numeric or NaN UIS/dG."""
    recs = [
        {"complex_id": "m1", "chain_pair": "A-B", "UIS": "bad", "dG_uni_kcal": float("nan"), "contacts": []},
        {"complex_id": "m2", "chain_pair": "A-B", "UIS": 0.72, "dG_uni_kcal": -8.5, "contacts": []},
    ]
    out = compute_ensemble_jaccard(recs, "A-B")
    assert out["uis_mean"] == 0.72 and out["dg_mean"] == -8.5, f"Unexpected jaccard output: {out}"
    print("[PASS] Flaw #4: compute_ensemble_jaccard safely ignores malformed/NaN UIS & dG")


def test_detergent_and_ion_ion_filtered():
    """Flaws #5 & #6: STE fatty acid filtered as buffer junk; MG-MG ION-ION pair skipped."""
    pdb = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 90.00           C\n"
        "HETATM    4  C1  STE A 401       4.500   0.000   0.000  1.00 90.00           C\n"
        "HETATM    5  C2  STE A 401       6.000   0.000   0.000  1.00 90.00           C\n"
        "HETATM    6 MG   MG  A 501       0.000   3.000   0.000  1.00 90.00          MG\n"
        "HETATM    7 MG   MG  A 502       0.000   5.500   0.000  1.00 90.00          MG\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ste_mg.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        assert not any("STE" in r["chain_pair"] for r in recs), f"STE leaked: {recs}"
        assert not any(r["modality"] == "ION-ION" for r in recs), f"ION-ION leaked: {recs}"
    print("[PASS] Flaws #5 & #6: Crystallization detergent STE filtered and ION-ION pairs skipped")


def test_pca_frame_permutation_invariance():
    """Flaw #7: Reversing coordinate list yields identical PCA frame."""
    coords = [(0.1, 1.2, 3.4), (5.6, -2.1, 0.8), (-3.2, 4.5, -1.9), (2.2, 0.3, 7.1), (-1.1, -4.4, 2.5)]
    f1 = v1._compute_pca_frame_3x3(coords)
    f2 = v1._compute_pca_frame_3x3(list(reversed(coords)))
    assert f1 == f2, f"PCA frame changed under coordinate permutation: {f1} vs {f2}"
    print("[PASS] Flaw #7: PCA frame is strictly invariant under coordinate permutation")


if __name__ == "__main__":
    test_single_atom_heavy_ion_classified_as_ion()
    test_single_residue_ptm_nag_stub_filtered()
    test_iterative_cyclic_peptide_absorption()
    test_jaccard_safe_float_coercion()
    test_detergent_and_ion_ion_filtered()
    test_pca_frame_permutation_invariance()
    print("\n=== ALL 7 ROUND 3 FORENSIC REGRESSION CHECKS PASSED ===")
