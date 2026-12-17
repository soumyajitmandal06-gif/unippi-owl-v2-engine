#!/usr/bin/env python3
"""Generates Track 4B Batch 3 (13 constitutive IDR binders) + Batch 4 (13 matched cross-compartment decoys)
for AlphaFold Server (26 jobs = 1 day quota) and merges with Batch 1+2 into benchmarks/track4b_manifest_50.csv."""
import csv, json, random, time, urllib.request, urllib.error
from pathlib import Path

BATCH3_POS = [
    ("POS13_BCL2_BIM",        "P10415", 1,   207, "BCL2_core",    "O43521", 1,    198,  "BIM_EL_FL",      "Constitutive disordered BH3-only BIM"),
    ("POS14_CBP_HIF1A_CTAD",  "Q92793", 345, 439, "CBP_TAZ1",     "Q16665", 776,  826,  "HIF1A_CTAD_IDR", "Constitutive HIF1a C-TAD folding-upon-binding"),
    ("POS15_GRB2_SOS1",       "P62993", 1,   217, "GRB2_FL",      "Q07889", 1130, 1250, "SOS1_PxxP_IDR",  "Constitutive SH3-PxxP Pro-rich IDR"),
    ("POS16_CRK_C3G",         "P46108", 125, 200, "CRK_nSH3",     "Q13905", 250,  360,  "C3G_PxxP_IDR",   "Constitutive CRK SH3-C3G Pro-rich IDR"),
    ("POS17_B56g_BUBR1",      "Q15173", 30,  480, "PPP2R5C_B56g", "O60566", 640,  720,  "BUBR1_LxxIxE",   "B56 regulatory subunit + BUBR1 LxxIxE SLiM IDR"),
    ("POS18_CALM1_MYLK",      "P0DP23", 1,   149, "CALM1_FL",     "Q15746", 1720, 1820, "MYLK_CBD_IDR",   "Calmodulin + disordered MYLK binding helix"),
    ("POS19_KPNA2_NUP50",     "P52292", 70,  500, "KPNA2_Arm",    "Q9UKX7", 1,    120,  "NUP50_N_IDR",    "Importin-alpha Arm + constitutive NUP50 N-IDR"),
    ("POS20_APC_ASEF",        "P25054", 407, 751, "APC_Arm",      "O15085", 150,  250,  "ASEF_ABR_IDR",   "APC Armadillo domain + Asef ABR SLiM IDR"),
    ("POS21_TRAF2_CD40",      "Q12933", 310, 501, "TRAF2_MATH",   "P25942", 216,  277,  "CD40_tail_IDR",  "TRAF2 MATH + CD40 PxQxT cytoplasmic IDR"),
    ("POS22_SIAH1_SIP",       "Q8IUQ4", 90,  282, "SIAH1_SBD",    "Q9HB71", 1,    120,  "SIP_AxVxP_IDR",  "SIAH1 SBD + CacyBP/SIP AxVxP SLiM IDR"),
    ("POS23_DYNLL1_NOS1",     "P63167", 1,   89,  "DYNLL1_LC8",   "P29475", 190,  270,  "NOS1_GIQVD_IDR", "LC8 dynein light chain + nNOS GIQVD SLiM IDR"),
    ("POS24_NEDD4_ENAC",      "P46934", 600, 900, "NEDD4_WW1to4", "P37088", 580,  669,  "ENAC_PPxY_IDR",  "NEDD4 WW domains + ENaC PPxY PY-motif IDR"),
    ("POS25_SHANK3_GKAP",     "Q9BYB0", 550, 675, "SHANK3_PDZ",   "O14490", 900,  977,  "GKAP_C_IDR",     "SHANK3 PDZ + GKAP C-term PDZ-binding IDR"),
]

BATCH4_NEG = [
    ("NEG13_ORM1_BIM",        "P02763", 19,  201, "ORM1_sec",     "O43521", 1,    198,  "BIM_EL_FL",      "Secreted orosomucoid-1 vs mitochondrial BIM"),
    ("NEG14_CST3_HIF1A",      "P01034", 27,  146, "CystatinC_sec","Q16665", 776,  826,  "HIF1A_CTAD_IDR", "Secreted cystatin C vs nuclear HIF1a C-TAD"),
    ("NEG15_APOD_SOS1",       "P05090", 21,  189, "APOD_sec",     "Q07889", 1130, 1250, "SOS1_PxxP_IDR",  "Secreted apolipoprotein D vs cytosolic SOS1"),
    ("NEG16_TTR_C3G",         "P02766", 21,  147, "Transthyretin","Q13905", 250,  360,  "C3G_PxxP_IDR",   "Secreted transthyretin vs cytosolic C3G"),
    ("NEG17_SERPINA3_BUBR1",  "P01011", 24,  423, "AACT_sec",     "O60566", 640,  720,  "BUBR1_LxxIxE",   "Secreted alpha-1-antichymotrypsin vs mitotic BUBR1"),
    ("NEG18_AMBP_MYLK",       "P02760", 20,  203, "AMBP_sec",     "Q15746", 1720, 1820, "MYLK_CBD_IDR",   "Secreted alpha-1-microglobulin vs cytosolic MYLK"),
    ("NEG19_LRG1_NUP50",      "P02750", 36,  347, "LRG1_sec",     "Q9UKX7", 1,    120,  "NUP50_N_IDR",    "Secreted LRG1 vs nuclear pore NUP50"),
    ("NEG20_GC_ASEF",         "P02774", 17,  458, "VitDBP_sec",   "O15085", 150,  250,  "ASEF_ABR_IDR",   "Secreted vitamin D-binding protein vs cytosolic Asef"),
    ("NEG21_APCS_CD40",       "P02743", 20,  223, "SAP_sec",      "P25942", 216,  277,  "CD40_tail_IDR",  "Secreted serum amyloid P vs intracellular CD40 tail"),
    ("NEG22_AHSG_SIP",        "P02765", 19,  300, "FetuinA_sec",  "Q9HB71", 1,    120,  "SIP_AxVxP_IDR",  "Secreted fetuin-A vs cytosolic CacyBP/SIP"),
    ("NEG23_IGKC_NOS1",       "P01834", 1,   107, "IgKappaC_sec", "P29475", 190,  270,  "NOS1_GIQVD_IDR", "Secreted Ig kappa constant vs cytosolic nNOS"),
    ("NEG24_HPX_ENAC",        "P02790", 24,  462, "Hemopexin_sec","P37088", 580,  669,  "ENAC_PPxY_IDR",  "Secreted hemopexin vs intracellular ENaC C-tail"),
    ("NEG25_VTN_GKAP",        "P04004", 130, 478, "Vitronectin",  "O14490", 900,  977,  "GKAP_C_IDR",     "Secreted vitronectin vs postsynaptic GKAP"),
]

CACHE = {}
def fetch_seq(acc):
    if acc in CACHE: return CACHE[acc]
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "UniPPI-OWL-v2/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8")
            seq = "".join(ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith(">"))
            assert len(seq) > 30 and all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq), f"Bad seq {acc}"
            CACHE[acc] = seq
            return seq
        except Exception as e:
            if a == 3: raise
            time.sleep(2.0 * (a + 1))

def build_batch(items, label, cls_name):
    jobs, rows = [], []
    for jid, uA, sA, eA, nA, uB, sB, eB, nB, rat in items:
        fullA, fullB = fetch_seq(uA), fetch_seq(uB)
        subA = fullA[sA-1:min(eA, len(fullA))]
        subB = fullB[sB-1:min(eB, len(fullB))]
        assert len(subA) >= 40 and len(subB) >= 30, f"Slice too short for {jid}: {len(subA)}, {len(subB)}"
        jobs.append({
            "name": jid, "modelSeeds": [1],
            "sequences": [{"proteinChain": {"sequence": subA, "count": 1}}, {"proteinChain": {"sequence": subB, "count": 1}}],
            "dialect": "alphafoldserver", "version": 1,
        })
        rows.append([jid, label, cls_name, uA, f"{sA}-{min(eA,len(fullA))}", len(subA), nA, uB, f"{sB}-{min(eB,len(fullB))}", len(subB), nB, len(subA)+len(subB), rat])
        print(f"  [OK] {jid:24s} ({len(subA)} + {len(subB)} = {len(subA)+len(subB)} aa)")
    return jobs, rows

bdir = Path("benchmarks")
print("\n[Fetching UniProt sequences for Track 4B Batch 3+4 (26 pairs)...]")
j3, r3 = build_batch(BATCH3_POS, 1, "IDR_BINDER")
j4, r4 = build_batch(BATCH4_NEG, 0, "CROSS_COMPARTMENT_DECOY")

(bdir / "track4b_batch3_positives_13.json").write_text(json.dumps(j3, indent=2), encoding="utf-8")
(bdir / "track4b_batch4_decoys_13.json").write_text(json.dumps(j4, indent=2), encoding="utf-8")

# Merge with existing 24-row manifest into track4b_manifest_50.csv
base_rows = list(csv.reader(open(bdir / "track4b_manifest.csv", encoding="utf-8")))
with open(bdir / "track4b_manifest_50.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerows(base_rows)
    w.writerows(r3)
    w.writerows(r4)
print(f"\n[SAVED] benchmarks/track4b_batch3_positives_13.json (13 jobs)")
print(f"[SAVED] benchmarks/track4b_batch4_decoys_13.json (13 jobs)")
print(f"[SAVED] benchmarks/track4b_manifest_50.csv ({len(base_rows)-1 + len(r3) + len(r4)} total pairs)")
