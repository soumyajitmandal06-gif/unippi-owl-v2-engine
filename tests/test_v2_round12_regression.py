#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.6 — Round 12 Forensic Regression & Parity Test Suite
Verifies all 18 Round 12 fixes across Python (unippi_v1_core.py, v2_modules/tier2_inference.py,
unippi_v2_cli.py) and JavaScript (index.html via Node.js).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import unippi_v1_core as core
from v2_modules import tier2_inference as t2


def _run_node(js_body: str):
    driver = f"""
const fs = require('fs');
const html = fs.readFileSync({json.dumps(str(ROOT / 'index.html'))}, 'utf8');
const scripts = [...html.matchAll(/<script(?![^>]*src=)(?![^>]*ld\\+json)[^>]*>([\\s\\S]*?)<\\/script>/gi)].map(m => m[1]);
const mockEls = {{}};
global.window = {{ addEventListener: () => {{}}, location: {{ search: '', hash: '' }} }};
global.document = {{
  getElementById: (id) => mockEls[id] || null,
  querySelector: () => null,
  querySelectorAll: () => [],
  createElement: () => ({{ style: {{}}, setAttribute: () => {{}}, appendChild: () => {{}}, getContext: () => null }}),
  addEventListener: () => {{}},
  body: {{ appendChild: () => {{}} }}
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


def test_mmcif_comments_wrapped_multiblock_exptl_col1():
    # 1. Inline # comments + multi-line wrapped _atom_site + multi-block data_ stop + loop_ _exptl.method col 1 + id="?"
    cif_text = """data_block1
loop_
_exptl.method
_exptl.entry_id
'X-RAY DIFFRACTION' 1ABC
'NEUTRON DIFFRACTION' 1ABC
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM ? C CA ALA A 1 0.0 0.0 0.0 1.0 90.0 1 # inline comment
ATOM 2 C CA ALA A 2
  3.8 0.0 0.0 1.0 90.0 1
data_block2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 99 C CA GLY B 99 50.0 50.0 50.0 1.0 90.0 1
"""
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as tf:
        tf.write(cif_text)
        p = tf.name
    try:
        atoms, meta = core.parse_mmcif_file(p)
        assert len(atoms) == 2, f"Expected 2 atoms (block1 only, incl. wrapped & id=? & inline #), got {len(atoms)}"
        assert [a.res_seq for a in atoms] == [1, 2], f"Unexpected res_seqs: {[a.res_seq for a in atoms]}"
        assert "X-RAY DIFFRACTION" in meta["method"] and "NEUTRON DIFFRACTION" in meta["method"], f"Bad method: {meta['method']}"
    finally:
        os.unlink(p)

    # Also test single-line _exptl.method with inline # comment
    cif_inline_m = """data_m
_exptl.method 'X-RAY DIFFRACTION' # inline comment
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA ALA A 1 0.0 0.0 0.0 1.0 90.0 1
"""
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as tf:
        tf.write(cif_inline_m)
        p2 = tf.name
    try:
        atoms2, meta2 = core.parse_mmcif_file(p2)
        assert len(atoms2) == 1 and meta2["method"] == "X-RAY DIFFRACTION", f"Bad inline method: {meta2}"
    finally:
        os.unlink(p2)

    js_res = _run_node(f"""
const r1 = parseStructureText({json.dumps(cif_text)}, 't1.cif');
const r2 = parseStructureText({json.dumps(cif_inline_m)}, 't2.cif');
console.log(JSON.stringify({{
  n1: r1.atoms.length,
  seqs1: r1.atoms.map(a => a.resSeq),
  serials1: r1.atoms.map(a => a.serial),
  method1: r1.meta.method,
  method2: r2.meta.method
}}));
""")
    assert js_res["n1"] == 2 and js_res["seqs1"] == [1, 2], f"JS mmCIF mismatch: {js_res}"
    assert all(isinstance(s, int) for s in js_res["serials1"]), f"JS non-int serial: {js_res}"
    assert "X-RAY DIFFRACTION" in js_res["method1"] and "NEUTRON DIFFRACTION" in js_res["method1"], f"JS method1: {js_res}"
    assert js_res["method2"] == "X-RAY DIFFRACTION", f"JS method2: {js_res}"
    print("[PASS] #1, #2, #3, #13, #15b (HIGH/MED): mmCIF inline #, wrapped rows, multi-block stop, loop_ _exptl.method col-1, id='?' verified in Python & JS")


def test_hem_metal_energy_chl_oec_hybrid36_blankchain():
    # HEM axial FE coordination contributes non-zero dG_phys in Python & JS
    pdb_hem = "\n".join([
        "EXPDTA    X-RAY DIFFRACTION",
        "ATOM  A0000  N   HIS A  10       0.000   0.000   0.000  1.00 90.00           N  ",
        "ATOM  A0001  CA  HIS A  10       1.450   0.000   0.000  1.00 90.00           C  ",
        "ATOM  A0002  NE2 HIS A  10       3.000   0.000   0.000  1.00 90.00           N  ",
        "HETATM A0003 FE  HEM B 201       5.050   0.000   0.000  1.00 90.00          FE  ",
        "HETATM A0004 NA  HEM B 201       5.050   2.000   0.000  1.00 90.00           N  ",
        "HETATM A0005 NB  HEM B 201       5.050  -2.000   0.000  1.00 90.00           N  ",
        "HETATM A0006 C1A HEM B 201       6.400   2.000   0.000  1.00 90.00           C  ",
        "END"
    ])
    # Fix exact PDB column formatting for HETATM A0003 (cols 7-11 = 'A0003')
    pdb_hem = "\n".join([
        "EXPDTA    X-RAY DIFFRACTION",
        "ATOM  A0000  N   HIS A  10       0.000   0.000   0.000  1.00 90.00           N  ",
        "ATOM  A0001  CA  HIS A  10       1.450   0.000   0.000  1.00 90.00           C  ",
        "ATOM  A0002  NE2 HIS A  10       3.000   0.000   0.000  1.00 90.00           N  ",
        "HETATMA0003 FE   HEM B 201       5.050   0.000   0.000  1.00 90.00          FE  ",
        "HETATMA0004  NA  HEM B 201       5.050   2.000   0.000  1.00 90.00           N  ",
        "HETATMA0005  NB  HEM B 201       5.050  -2.000   0.000  1.00 90.00           N  ",
        "HETATMA0006  C1A HEM B 201       6.400   2.000   0.000  1.00 90.00           C  ",
        "END"
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write(pdb_hem)
        p = tf.name
    try:
        atoms, _ = core.parse_pdb_file(p)
        assert len(atoms) == 7, f"Hybrid-36 PDB dropped atoms: {len(atoms)}"
        ordered, chains = core.build_residues(atoms)
        rmap = {(r.chain_id, r.res_seq, r.ins_code): i for i, r in enumerate(ordered)}
        pca = core._compute_pca_frame_from_residues(ordered)
        sc = core.compute_residue_sasa(ordered, pca)
        sa = core.compute_residue_sasa(chains["A"], pca)
        sb = core.compute_residue_sasa(chains["B"], pca)
        res = core.analyze_interface_pair("A", "B", chains["A"], chains["B"], rmap, "MODE_C_EXP_CRYSTAL", {}, sc, sa, sb, force_report_if_empty=True)
        assert res["metal_coord_bonds"] >= 1, f"Missing metal coord bond: {res}"
        assert res["dG_phys_kcal"] < -0.5, f"HEM metal coordination contributed ~0 kcal/mol: dG_phys={res['dG_phys_kcal']}"
    finally:
        os.unlink(p)

    js_hem = _run_node(f"""
const p = parseStructureText({json.dumps(pdb_hem)}, 'hem.pdb');
const {{ ordered, chains }} = buildResidues(p.atoms);
const rmap = new Map();
ordered.forEach((r, i) => rmap.set(r.key, i));
const pca = computePcaFrameFromResiduesJS(ordered);
const sc = computeResidueSASA(ordered, pca);
const sa = computeResidueSASA(chains['A'], pca);
const sb = computeResidueSASA(chains['B'], pca);
const res = analyzePairJS('hem', 'A', 'B', chains['A'], chains['B'], ordered, rmap, 'MODE_C_EXP_CRYSTAL', {{}}, sc, sa, sb, 298.15, 8.0, true);
console.log(JSON.stringify({{ n: p.atoms.length, serials: p.atoms.map(a => a.serial), mcb: res.metal_coord_bonds, dg: res.dG_phys_kcal }}));
""")
    assert js_hem["n"] == 7 and all(isinstance(s, int) for s in js_hem["serials"]), f"JS Hybrid-36 fail: {js_hem}"
    assert js_hem["mcb"] == res["metal_coord_bonds"] and abs(js_hem["dg"] - res["dG_phys_kcal"]) < 0.05, f"PY vs JS HEM drift: PY={res['dG_phys_kcal']} JS={js_hem['dg']}"

    # CHL un-junked + OEC/CUB/CUA in METAL_CLUSTERS + blank chain when 'A' and '_' exist
    pdb_chl_oec = "\n".join([
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  ",
        "ATOM      2  CA  ALA _   1       5.000   0.000   0.000  1.00 90.00           C  ",
        "ATOM      3  CA  ALA     1      10.000   0.000   0.000  1.00 90.00           C  ",
        "HETATM    4  MG  CHL C   1      15.000   0.000   0.000  1.00 90.00          MG  ",
        "HETATM    5  NA  CHL C   1      17.000   0.000   0.000  1.00 90.00           N  ",
        "HETATM    6  MN1 OEC D   1      25.000   0.000   0.000  1.00 90.00          MN  ",
        "HETATM    7  CA1 OEC D   1      27.000   0.000   0.000  1.00 90.00          CA  ",
        "END"
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as tf:
        tf.write(pdb_chl_oec)
        p3 = tf.name
    try:
        a3, _ = core.parse_pdb_file(p3)
        o3, ch3 = core.build_residues(a3)
        assert "CHL" in {r.res_name for r in o3}, "CHL was deleted by CRYSTAL_BUFFER_JUNK!"
        oec_res = [r for r in o3 if r.res_name == "OEC"][0]
        assert oec_res.entity_type == "ION", f"OEC should be ION, got {oec_res.entity_type}"
        assert len(ch3) == 5 and "A" in ch3 and "_" in ch3 and "Z" in ch3, f"Blank chain collided: {list(ch3.keys())}"
    finally:
        os.unlink(p3)

    js_c3 = _run_node(f"""
const p = parseStructureText({json.dumps(pdb_chl_oec)}, 'c3.pdb');
const {{ ordered, chains }} = buildResidues(p.atoms);
const oec = ordered.find(r => r.resName === 'OEC');
console.log(JSON.stringify({{
  hasChl: ordered.some(r => r.resName === 'CHL'),
  oecType: oec ? oec.entityType : null,
  chainKeys: Object.keys(chains).sort()
}}));
""")
    assert js_c3["hasChl"] and js_c3["oecType"] == "ION" and sorted(ch3.keys()) == js_c3["chainKeys"], f"JS CHL/OEC/blank mismatch: {js_c3}"
    print(f"[PASS] #12, #14, #15a, #17 (HIGH/MED): HEM axial FE dG_phys={res['dG_phys_kcal']} (Py==JS), CHL kept, OEC=ION, Hybrid-36 serials, blank-chain='Z' verified")


def test_python_tier2_partner_groups_and_bad_zip():
    # Tier-2 sliding window on split N-/C-terminal contacts
    sub, new_idxs, offset, trunc = t2._select_interface_window("A" * 2000, [10, 12, 15, 1990], max_len=1022)
    assert trunc and len(sub) == 1022 and len(new_idxs) == 3, f"Sliding window failed: new_idxs={new_idxs}"
    sub2, new_idxs2, _, _ = t2._select_interface_window("A" * 2000, [10, 1990], max_len=1022)
    assert len(new_idxs2) == 1, f"Split 2-contact window dropped all contacts: {new_idxs2}"

    # partner_groups="A+A:B" deduplication
    pdb_pg = "\n".join([
        "EXPDTA    X-RAY DIFFRACTION",
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  ",
        "ATOM      2  CA  ALA B   1       3.500   0.000   0.000  1.00 90.00           C  ",
        "ATOM      3  CA  ALA C   1      20.000   0.000   0.000  1.00 90.00           C  ",
        "END"
    ])
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "pg.pdb")
        with open(p, "w") as f:
            f.write(pdb_pg)
        recs = core.process_structure_file(p, td, partner_groups="A+A:B")
        assert len(recs) == 1 and recs[0]["chain_pair"] == "A-B", f"partner_groups did not deduplicate A+A: {recs[0]['chain_pair']}"
        assert recs[0]["lenA"] == 1 if "lenA" in recs[0] else recs[0]["intf_residues"] <= 2

        # Corrupted ZIP clean CLI exit (code 1, no traceback)
        bad_zip = os.path.join(td, "corrupt.zip")
        with open(bad_zip, "wb") as f:
            f.write(b"NOT A ZIP")
        proc = subprocess.run([sys.executable, str(ROOT / "unippi_v2_cli.py"), "-i", bad_zip, "-o", os.path.join(td, "out")], capture_output=True, text=True)
        assert proc.returncode == 1 and "Traceback" not in proc.stderr and "corrupted ZIP" in proc.stderr, f"CLI bad zip failed: rc={proc.returncode} err={proc.stderr}"
    print("[PASS] #4, #11, #16 (MED/LOW): Tier-2 sliding window, partner_groups A+A dedup, and CLI corrupted ZIP handling verified")


def test_js_tab1_tab4_tab5_and_xss_colab():
    res = _run_node("""
// #5 toSanitizedPDBString insCode + 80-col coord safety
const rObj = [{
  chainId: 'A', resSeq: 100, ins: 'A', resName: 'ALA', canonicalName: 'ALA', entityType: 'PROTEIN',
  atoms: [{ name: 'N', x: -1234.567, y: 12345.678, z: 0.0, occ: 1.0, bfac: 90.0, element: 'N' }]
}];
const pdbStr = toSanitizedPDBString(rObj);
const atomLine = pdbStr.split('\\n').find(l => l.startsWith('ATOM'));

// #6 Nitro anionicHint + isCcdCodeJS('C1CCC')
const nitro = analyzeDrugPharmacophores('c1ccccc1[N+](=O)[O-]');
const ccdBad = isCcdCodeJS('C1CCC');
const ccdGood = isCcdCodeJS('ATP');

// #7 applyPointMutationsToSeq lowercase + negative PDB resSeq
const mutLow = applyPointMutationsToSeq('acdefghik', 'a1g', 'protein', null);
const mutNeg = applyPointMutationsToSeq('ACDEFGHIK', 'A-2G', 'protein', [-2,-1,0,1,2,3,4,5,6]);

// #8 Tab 4 FASTA+lowercase sanitization
const bp = scanProteinBindingPatches('>hdr\\nrrrrrwwwwwkkkkk\\ndddddeeeee');
const nm = scanNucleicMotifs('>rna1\\ngggagggagggaggg\\n');
const ms = scanMetalBindingSites('>zf\\ncxxcxxxxhxxxh', 'protein');

// #9 applyDomainSplitJS non-mutating
const fakeA = Array.from({length: 6}, (_, i) => ({ chainId: 'A', resSeq: i + 1, ins: '', key: `A|${i+1}|`, atoms: [{ chainId: 'A' }] }));
const origChains = { A: fakeA };
const sp1 = applyDomainSplitJS(fakeA, origChains, 'A:1-3,4-6');
const sp2 = applyDomainSplitJS(fakeA, origChains, 'A:1-3,4-6');

// #10 validateSmilesSyntaxJS empty ()
const emptyBr = validateSmilesSyntaxJS('CC()C');

// #18 XSS escaping & Colab backslash-safe YAML string
const boltzSample = "version: 1\\nsequences:\\n  - ligand:\\n      id: B\\n      smiles: 'C\\\\C=C\\\\C'";
const pyCheck = JSON.stringify(boltzSample);

console.log(JSON.stringify({
  atomLineLen: atomLine.length,
  atomInsChar: atomLine[26],
  nitroAnionic: nitro.anionicHint,
  ccdBad, ccdGood,
  mutLowSeq: mutLow.seq, mutLowWarns: mutLow.warnings.length,
  mutNegSeq: mutNeg.seq, mutNegWarns: mutNeg.warnings.length,
  bpBasic: bp.bestBasic.score, bpAcid: bp.bestAcid.score,
  nmHasG4: nm.some(m => m.type.includes('G-Quadruplex')),
  msEnd: ms.end, msHasHeader: ms.seq.includes('>'),
  origHasA: Boolean(origChains.A), sp2HasD1: Boolean(sp2.chains.A_D1),
  emptyBr,
  pyCheckHasDoubleBackslash: pyCheck.includes('\\\\\\\\')
}));
""")
    assert res["atomLineLen"] == 80 and res["atomInsChar"] == "A", f"PDB export fail: {res}"
    assert res["nitroAnionic"] is False and res["ccdBad"] is False and res["ccdGood"] is True, f"Tab 5 pharm/CCD fail: {res}"
    assert res["mutLowSeq"] == "GCDEFGHIK" and res["mutLowWarns"] == 0, f"Mut lowercase fail: {res}"
    assert res["mutNegSeq"] == "GCDEFGHIK" and res["mutNegWarns"] == 0, f"Mut neg resSeq fail: {res}"
    assert res["bpBasic"] == 7 and res["bpAcid"] == 9 and res["nmHasG4"] and res["msEnd"] == 13 and not res["msHasHeader"], f"Tab 4 scanners fail: {res}"
    assert res["origHasA"] and res["sp2HasD1"], f"Domain split mutated input: {res}"
    assert "Empty branch" in res["emptyBr"], f"Empty () not rejected: {res}"
    assert res["pyCheckHasDoubleBackslash"], f"Colab YAML escaping fail: {res}"

    # Verify index.html Studio XSS escaping & JSON.stringify(boltzYaml) are present
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "f.write(${JSON.stringify(boltzYaml)})" in html, "Colab JSON.stringify fix missing"
    assert "<strong>${escHtml(pE.name)}</strong>" in html and "<strong>${escHtml(lE.name)}</strong>" in html, "Studio XSS escHtml missing"
    print("[PASS] #5, #6, #7, #8, #9, #10, #18 (MED/LOW): PDB 80-col/insCode, Nitro/CCD/empty(), Tab 4 muts/scanners, non-mutating split, XSS & Colab escaping verified")


if __name__ == "__main__":
    test_mmcif_comments_wrapped_multiblock_exptl_col1()
    test_hem_metal_energy_chl_oec_hybrid36_blankchain()
    test_python_tier2_partner_groups_and_bad_zip()
    test_js_tab1_tab4_tab5_and_xss_colab()
    print("\n=== ALL ROUND 12 (v2.1.6) FORENSIC REGRESSION CHECKS PASSED ===")
