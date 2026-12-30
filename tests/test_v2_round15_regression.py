#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.9 — Round 15 Forensic Regression Suite.
Verifies all 7 confirmed Round 15 fixes:
  #1 (MEDIUM): Tab 5 parseSmilesGraphJS parses repeated-sign charges ([O--]=-2, [Fe+++]=+3, [Fe++]=+2)
  #2 (MEDIUM): Tab 5 validateSmilesSyntaxJS rejects invalid bracket atoms ([invalid]),
               leading ring digits (1CC1), and self-loop ring closures (C1=1)
  #3 (MEDIUM): Tab 1 toLigandSDFString writes MDL CTfile V2000 Title Case elements (Cl, Br, Fe, Zn)
  #4 (MEDIUM): Tab 4 applyPointMutationsToSeq strips FASTA headers before mutating
  #5 (MEDIUM): formatKdString returns "N/A" for NaN/undefined/null/<=0 and ">10 mM (NB)" for Infinity
  #6 (MEDIUM): Browser JS computeEnsembleJaccardJS & computeAlanineHotspotsJS ignore null/malformed contacts
  #7 (MEDIUM): Python compute_alanine_hotspots ignores non-dict contacts cleanly
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from v2_modules.biophysics_v2 import compute_alanine_hotspots


def _run_node_checks():
    node_code = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync('index.html', 'utf8');
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const mainJs = scripts.reduce((a, b) => a.length > b.length ? a : b, '');
const sb = {
  window: {},
  document: { getElementById: () => null, querySelectorAll: () => [], addEventListener: () => {} },
  console, Math, Number, String, Array, Object, Set, Map, RegExp, JSON,
  BigInt, Int32Array, Uint8Array, Float64Array, isNaN, isFinite, parseFloat, parseInt
};
vm.createContext(sb);
try { vm.runInContext(mainJs, sb); } catch (e) {}

const out = {};
// #1 Repeated-sign SMILES charges
out.charges = {
  o_mm: sb.parseSmilesGraphJS("[O--]").atoms[0].charge,
  fe_ppp: sb.parseSmilesGraphJS("[Fe+++]").atoms[0].charge,
  fe_pp: sb.parseSmilesGraphJS("[Fe++]").atoms[0].charge,
  fe_p3: sb.parseSmilesGraphJS("[Fe+3]").atoms[0].charge,
  o_m2: sb.parseSmilesGraphJS("[O-2]").atoms[0].charge,
  o_m: sb.parseSmilesGraphJS("[O-]").atoms[0].charge,
};

// #2 validateSmilesSyntaxJS
out.val = {
  invalid_br: sb.validateSmilesSyntaxJS("[invalid]"),
  lead_ring: sb.validateSmilesSyntaxJS("1CC1"),
  self_loop: sb.validateSmilesSyntaxJS("C1=1"),
  self_loop2: sb.validateSmilesSyntaxJS("C11"),
  ok_fe: sb.validateSmilesSyntaxJS("[Fe+3]"),
  ok_omm: sb.validateSmilesSyntaxJS("[O--]"),
  ok_chiral: sb.validateSmilesSyntaxJS("C[C@@H](O)C(=O)O"),
  ok_ring10: sb.validateSmilesSyntaxJS("C%10CCCCC%10"),
  ok_deut: sb.validateSmilesSyntaxJS("[2H]C([2H])([2H])O"),
};

// #3 toLigandSDFString Title Case elements
const cif = `data_sdf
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
HETATM 1 C C1 LIG B 1 0.0 0.0 0.0 1.0 50.0
HETATM 2 CL CL1 LIG B 1 1.75 0.0 0.0 1.0 50.0
HETATM 3 BR BR1 LIG B 1 -1.9 0.0 0.0 1.0 50.0
HETATM 4 FE FE1 LIG B 1 0.0 1.9 0.0 1.0 50.0
`;
const parsed = sb.parseStructureText(cif, "sdf.cif");
const built = sb.buildResidues(parsed.atoms);
out.sdf = sb.toLigandSDFString(built.ordered);

// #4 applyPointMutationsToSeq with FASTA header
out.mut_fasta = sb.applyPointMutationsToSeq(">hdr_AAA\nACDEFGHIK", "A1W", "protein");
out.mut_clean = sb.applyPointMutationsToSeq("ACDEFGHIK", "A1W", "protein");

// #5 formatKdString
out.kd = {
  nan: sb.formatKdString(NaN),
  undef: sb.formatKdString(undefined),
  nullv: sb.formatKdString(null),
  zero: sb.formatKdString(0),
  neg: sb.formatKdString(-10),
  inf: sb.formatKdString(Infinity),
  ninf: sb.formatKdString(-Infinity),
  pos: sb.formatKdString(10),
  pm: sb.formatKdString(0.05),
};

// #6 computeEnsembleJaccardJS & computeAlanineHotspotsJS with null/malformed contacts
out.jac = sb.computeEnsembleJaccardJS([
  { complex_id: "m1_seed1", chain_pair: "A-B", contacts: ["bad", null, { res_a: "A:ARG10", res_b: "B:ASP20" }] },
  { complex_id: "m1_seed2", chain_pair: "A-B", contacts: [123, null, { res_a: "A:ARG10", res_b: "B:ASP20" }] },
], "A-B");
out.hs = sb.computeAlanineHotspotsJS({
  contacts: ["bad", null, 42, { res_a: "A:ARG10", res_b: "B:ASP20", weight: 1.0, sb: 1 }]
});

process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", node_code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_round15_all():
    data = _run_node_checks()

    # #1
    c = data["charges"]
    assert c["o_mm"] == -2 and c["fe_ppp"] == 3 and c["fe_pp"] == 2 and c["fe_p3"] == 3 and c["o_m2"] == -2 and c["o_m"] == -1, c
    print("[PASS] #1 (MEDIUM): Tab 5 parseSmilesGraphJS parses repeated-sign charges ([O--]=-2, [Fe+++]=+3, [Fe++]=+2)")

    # #2
    v = data["val"]
    assert v["invalid_br"] and v["lead_ring"] and v["self_loop"] and v["self_loop2"], v
    assert v["ok_fe"] == "" and v["ok_omm"] == "" and v["ok_chiral"] == "" and v["ok_ring10"] == "" and v["ok_deut"] == "", v
    print("[PASS] #2 (MEDIUM): Tab 5 validateSmilesSyntaxJS rejects [invalid], 1CC1, C1=1 while accepting valid SMILES")

    # #3
    sdf = data["sdf"]
    assert " Cl  " in sdf and " Br  " in sdf and " Fe  " in sdf, sdf
    assert " CL  " not in sdf and " BR  " not in sdf and " FE  " not in sdf, sdf
    print("[PASS] #3 (MEDIUM): Tab 1 toLigandSDFString writes MDL CTfile V2000 Title Case elements (Cl, Br, Fe)")

    # #4
    mf, mc = data["mut_fasta"], data["mut_clean"]
    assert mf["seq"] == mc["seq"] == "WCDEFGHIK" and mf["notes"] == ["A1W"] and mf["warnings"] == [], (mf, mc)
    print("[PASS] #4 (MEDIUM): Tab 4 applyPointMutationsToSeq strips FASTA headers cleanly")

    # #5
    kd = data["kd"]
    assert kd["nan"] == "N/A" and kd["undef"] == "N/A" and kd["nullv"] == "N/A" and kd["zero"] == "N/A" and kd["neg"] == "N/A" and kd["ninf"] == "N/A", kd
    assert kd["inf"] == ">10 mM (NB)" and kd["pos"] == "~10 nM" and kd["pm"] == "~50 pM", kd
    print("[PASS] #5 (MEDIUM): formatKdString handles NaN/undefined/null/<=0 as 'N/A' and Infinity as '>10 mM (NB)'")

    # #6
    assert data["jac"]["meanJ"] == 1.0 and data["jac"]["nModels"] == 2, data["jac"]
    assert len(data["hs"]) == 2 and data["hs"][0]["ddgConf"] == 1.6, data["hs"]
    print("[PASS] #6 (MEDIUM): Browser JS computeEnsembleJaccardJS & computeAlanineHotspotsJS ignore null/malformed contacts")

    # #7
    py_hs = compute_alanine_hotspots({
        "contacts": ["str", 123, None, {"res_a": "A:ARG10", "res_b": "B:ASP20", "weight_w": 1.0, "sb": 1}]
    })
    assert len(py_hs) == 2 and py_hs[0]["ddG_ala_conf_kcal"] == 1.6, py_hs
    print("[PASS] #7 (MEDIUM): Python compute_alanine_hotspots ignores non-dict contacts cleanly")

    # Version sync check (forward-compatible)
    import re as _re
    m_t = _re.search(r'version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    m_h = _re.search(r'<meta name="unippi-owl-build" content="([0-9]+\.[0-9]+\.[0-9]+)" />', (ROOT / "index.html").read_text(encoding="utf-8"))
    assert m_t and m_h and m_t.group(1) == m_h.group(1)
    print("\n=== ALL ROUND 15 (v2.1.9) FORENSIC REGRESSION CHECKS PASSED ===")


if __name__ == "__main__":
    test_round15_all()
