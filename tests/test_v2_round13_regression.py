#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.7 — Round 13 Forensic Regression & Parity Test Suite
Verifies all 8 Round 13 fixes across Python (unippi_v1_core.py, v2_modules/biophysics_v2.py)
and JavaScript (index.html via Node.js).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import unippi_v1_core as core
from v2_modules import biophysics_v2 as bp2


def _run_node(js_body: str):
    driver = f"""
const fs = require('fs');
const html = fs.readFileSync({json.dumps(str(ROOT / 'index.html'))}, 'utf8');
const scripts = [...html.matchAll(/<script(?![^>]*src=)(?![^>]*ld\\+json)[^>]*>([\\s\\S]*?)<\\/script>/gi)].map(m => m[1]);
global.window = {{ addEventListener: () => {{}}, location: {{ search: '', hash: '' }} }};
global.document = {{
  getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
  createElement: () => ({{ style: {{}}, setAttribute: () => {{}}, appendChild: () => {{}}, getContext: () => null }}),
  addEventListener: () => {{}}, body: {{ appendChild: () => {{}} }}
}};
global.navigator = {{ userAgent: 'node' }};
global.localStorage = {{ getItem: () => null, setItem: () => {{}} }};
global.performance = {{ now: () => Date.now() }};
eval(scripts.join('\\n;\\n'));
{js_body}
"""
    proc = subprocess.run(["node", "-e", driver], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Node execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_mmcif_nonint_auth_seq_id_parity():
    cif = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A 10A 10 0.0 0.0 0.0 1.0 90.0
ATOM 2 C CA GLY A UNK 11 3.8 0.0 0.0 1.0 90.0
ATOM 3 C CA VAL A -5 12 7.6 0.0 0.0 1.0 90.0
"""
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as tf:
        tf.write(cif)
        p = tf.name
    try:
        py_atoms, _ = core.parse_mmcif_file(p)
        py_sig = [(a.res_name, a.res_seq, a.ins_code) for a in py_atoms]
    finally:
        os.unlink(p)

    js_sig = _run_node(f"""
const r = parseStructureText({json.dumps(cif)}, 'nonint.cif');
console.log(JSON.stringify(r.atoms.map(a => [a.resName, a.resSeq, a.ins])));
""")
    expected = [("ALA", 10, "A"), ("GLY", 11, ""), ("VAL", -5, "")]
    assert py_sig == expected, f"PY non-int auth_seq_id failed: {py_sig}"
    assert [tuple(x) for x in js_sig] == expected, f"JS non-int auth_seq_id failed: {js_sig}"
    print("[PASS] #2 (MEDIUM): mmCIF non-integer auth_seq_id ('10A'->10+'A', 'UNK'->label 11, '-5'->-5) matches 100% in Python & JS")


def test_ipsae_js_python_parity_and_torsional_bounds():
    # Python vs JS ipSAE on NaN, negative PAE, all > cutoff, OOB, and normal
    assert bp2.compute_ipsae_from_pae_matrix([[1.0, float("nan")], [float("nan"), 1.0]], [0], [1]) is None
    assert bp2.compute_ipsae_from_pae_matrix([[1.0, -5.0], [-5.0, 1.0]], [0], [1]) is None
    assert bp2.compute_ipsae_from_pae_matrix([[1.0, 25.0], [25.0, 1.0]], [0], [1]) == 0.0
    py_norm = bp2.compute_ipsae_from_pae_matrix([[1.0, 3.0], [3.0, 1.0]], [0], [1])

    js_ipsae = _run_node("""
console.log(JSON.stringify({
  nan: computeIpsaeJS([[1.0, NaN], [NaN, 1.0]], [0], [1]),
  neg: computeIpsaeJS([[1.0, -5.0], [-5.0, 1.0]], [0], [1]),
  oob: computeIpsaeJS([[1.0, 2.0], [2.0, 1.0]], [0, 99], [1]),
  gt: computeIpsaeJS([[1.0, 25.0], [25.0, 1.0]], [0], [1]),
  norm: computeIpsaeJS([[1.0, 3.0], [3.0, 1.0]], [0], [1])
}));
""")
    assert js_ipsae["nan"] is None, f"JS ipSAE NaN should be null: {js_ipsae}"
    assert js_ipsae["neg"] is None, f"JS ipSAE neg should be null: {js_ipsae}"
    assert js_ipsae["oob"] is None, f"JS ipSAE OOB should be null: {js_ipsae}"
    assert js_ipsae["gt"] == 0.0, f"JS ipSAE >cutoff should be 0.0: {js_ipsae}"
    assert abs(js_ipsae["norm"] - py_norm) < 1e-4, f"ipSAE norm mismatch: PY={py_norm} JS={js_ipsae['norm']}"

    # estimate_ligand_torsional_penalty negative heavy atoms + None dG
    t_out = bp2.estimate_ligand_torsional_penalty([
        {"complex_id": "t1", "chain_pair": "A-L", "modality": "PROTEIN-LIGAND", "lig_heavy_atoms": -5, "dG_uni_kcal": None},
    ])
    assert t_out[0]["heavy_atoms"] == 0, f"Negative heavy_atoms not clamped: {t_out[0]}"
    assert t_out[0]["dG_v1_kcal"] is None and t_out[0]["dG_v2_adjusted_kcal"] is None, f"None dG coerced to 0.0: {t_out[0]}"
    print("[PASS] #1 & #8 (HIGH/LOW): computeIpsaeJS NaN/neg/OOB parity & estimate_ligand_torsional_penalty bounds/None verified")


def test_js_ptm_hotspot_afdb_smiles_azide_sdf():
    res = _run_node(r"""
// #3 PTM hotspot lookup in Tab 1 computeHotspotList
const pdb = [
  "EXPDTA    X-RAY DIFFRACTION",
  "HETATM    1  N   SEP A   5       0.000   0.000   0.000  1.00 90.00           N  ",
  "HETATM    2  CA  SEP A   5       1.450   0.000   0.000  1.00 90.00           C  ",
  "HETATM    3  P   SEP A   5       3.000   1.000   0.000  1.00 90.00           P  ",
  "HETATM    4  O1P SEP A   5       4.200   1.000   0.000  1.00 90.00           O  ",
  "ATOM      5  N   ARG B  20      10.000   1.000   0.000  1.00 90.00           N  ",
  "ATOM      6  CA  ARG B  20       8.600   1.000   0.000  1.00 90.00           C  ",
  "ATOM      7  NH1 ARG B  20       7.000   1.000   0.000  1.00 90.00           N  ",
  "END"
].join("\n");
const p = parseStructureText(pdb, "sep.pdb");
const { ordered, chains } = buildResidues(p.atoms);
const rmap = new Map();
ordered.forEach((r, i) => rmap.set(r.key, i));
const pca = computePcaFrameFromResiduesJS(ordered);
const sc = computeResidueSASA(ordered, pca);
const sa = computeResidueSASA(chains.A, pca);
const sb = computeResidueSASA(chains.B, pca);
const pair = analyzePairJS("sep", "A", "B", chains.A, chains.B, ordered, rmap, "MODE_C_EXP_CRYSTAL", {}, sc, sa, sb, 298.15, 8.0, true);
const v2hs = computeAlanineHotspotsJS(pair, 200);
const tab1hs = computeHotspotList(pair);
const sepV2 = v2hs.find(h => h.residue === "A:SEP5")?.ddgConf;
const sepTab1 = tab1hs.find(h => h.label.startsWith("A:SER5"))?.ddgEst;

// #4 evParseAfdbCifPlddt wrapped row + inline # + multi-block stop
const afCif = `data_AF_1
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.auth_seq_id
_atom_site.B_iso_or_equiv
ATOM CA 1 95.0 # inline comment
ATOM CA 2
  85.0
data_AF_2
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.auth_seq_id
_atom_site.B_iso_or_equiv
ATOM CA 3 40.0
`;
const afRes = evParseAfdbCifPlddt(afCif);

// #5 validateSmilesSyntaxJS malformed SMILES
const badList = ["C[]C", "CC=", "=CC", "C==C", "C=#C", ".CC", "CC.", "C(C=)C"];
const badVals = badList.map(s => [s, validateSmilesSyntaxJS(s)]);
const goodVals = ["c1ccccc1", "CN=[N+]=[N-]", "CC(=O)[O-].[Na+]"].map(s => [s, validateSmilesSyntaxJS(s)]);

// #6 Neutral azide not anionic
const azide = analyzeDrugPharmacophores("CN=[N+]=[N-]");

// #7 toLigandSDFString >999 atoms V2000 39-char counts line cap
const bigAtoms = Array.from({length: 1005}, (_, i) => ({ name: 'C' + i, x: i * 5.0, y: 0.0, z: 0.0, element: 'C' }));
const bigSdf = toLigandSDFString([{ entityType: 'LIGAND', resName: 'BIG', chainId: 'L', resSeq: 1, atoms: bigAtoms }]);
const countsLine = bigSdf.split('\n')[3];

console.log(JSON.stringify({ sepV2, sepTab1, afRes, badVals, goodVals, azideAnionic: azide.anionicHint, countsLine, countsLen: countsLine.length }));
""")
    assert res["sepV2"] is not None and res["sepTab1"] == res["sepV2"], f"PTM hotspot mismatch: {res['sepV2']} vs {res['sepTab1']}"
    assert res["afRes"]["nRes"] == 2 and res["afRes"]["meanPlddt"] == 90.0 and res["afRes"]["pctDisordered"] == 0.0, f"AFDB CIF parse fail: {res['afRes']}"
    for smi, msg in res["badVals"]:
        assert msg != "", f"Malformed SMILES '{smi}' accepted as valid!"
    for smi, msg in res["goodVals"]:
        assert msg == "", f"Valid SMILES '{smi}' rejected: {msg}"
    assert res["azideAnionic"] is False, f"Neutral azide falsely flagged anionic: {res}"
    assert res["countsLen"] == 39 and res["countsLine"].startswith("999"), f"SDF V2000 counts line overflow: {res['countsLine']!r} (len={res['countsLen']})"
    print("[PASS] #3, #4, #5, #6, #7 (MED/LOW): PTM Tab 1 hotspot parity, AFDB CIF wrapped/multi-block, 8 malformed SMILES checks, neutral azide, and SDF V2000 999-cap verified")


if __name__ == "__main__":
    test_mmcif_nonint_auth_seq_id_parity()
    test_ipsae_js_python_parity_and_torsional_bounds()
    test_js_ptm_hotspot_afdb_smiles_azide_sdf()
    print("\n=== ALL ROUND 13 (v2.1.7) FORENSIC REGRESSION CHECKS PASSED ===")
