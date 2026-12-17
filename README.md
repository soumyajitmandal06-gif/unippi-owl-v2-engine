# UniPPI-OWL v2.0 — Dual-Engine Biophysical & ESM-2 pLM Structural Auditor

**UniPPI-OWL v2.0** is a zero-cost, two-tier macromolecular interface auditing and binding free-energy ($\Delta G$) engine for **AlphaFold 3, Boltz-2, Chai-1, Protenix-v2, and experimental PDB/mmCIF complexes** (protein–protein, protein–RNA/DNA, protein–ligand, metal-bridged, and molecular-glue ternary interfaces).

---

## Architecture (Zero-Server Two-Tier Design)

1. **Tier-1 Client-Side Engine (100% Python CLI $\leftrightarrow$ Browser JS Parity)**
   - Runs natively in any browser (`index.html`, zero server upload) or locally via `unippi-v2` CLI (`unippi_v2_cli.py`).
   - **Quad-Signal Structural Audit**: Combines **Confidence-Weighted `UIS`** + **Dunbrack `ipSAE`** + **Zhu `pDockQ2`** ($L=1.3103, x_0=84.7326, k=0.0747, b=0.0050, d_0=10\,	ext{\AA}$) + **Multi-Seed / Cross-Predictor Ensemble Contact-Jaccard** to separate true binders, IDR-rescued interfaces, experimental crystal contacts, and AI hallucinations.
   - **5 Biophysical Upgrade Modules** (`v2_modules/biophysics_v2.py`):
     1. Confidence-calibrated *in silico* alanine-scanning hotspots (`ddG_ala_conf_kcal` & `LOW_CONF_AF3_ARTIFACT` flags)
     2. Multi-seed (`model_0..4`) and cross-predictor (AF3 / Boltz-2 / Chai-1 / Protenix-v2) Ensemble Contact-Jaccard stability
     3. Molecular-glue ternary bridge cooperativity ($\Delta G_{	ext{ternary}}(P_1{+}P_2{-}L) - \min(\Delta G(P_1{-}L), \Delta G(P_2{-}L))$)
     4. Cooperative oligomeric RNA avidity
     5. Large-ligand torsional entropy ($H_{	ext{rot}}$) & metal coordination geometry

2. **Tier-2 Structure-Aware ESM-2 150M Residual Engine (Free Colab T4 GPU)**
   - Extracts $6.0\,	ext{\AA}$ interface sequences directly from `unippi_v1_core.py` (no BioPython required for inference), computes symmetry-invariant `facebook/esm2_t30_150M_UR50D` embeddings, and predicts the residual correction $\Delta G_{	ext{v2}} = \Delta G_{	ext{v1}} + \widehat{\delta}_{	ext{pLM}}$.
   - **Browser $\leftrightarrow$ Tier-2 AI JSON Bridge**: Drop `v2_full_report.json` from Colab into the **Import Tier-2 AI JSON** button in `index.html` to overlay ESM-2 150M $\Delta G$ and $K_d$ predictions directly inside the interactive UI.

---

## Verified Benchmarks

### SKEMPI 2.0 Wild-Type Binding Affinity ($N = 345$, 126 Leak-Free Homology Clusters, 5-Fold GroupKFold)

| Method | Pearson $r$ | Spearman $ho$ | MAE (kcal/mol) | RMSE (kcal/mol) | Post-2011 ($N=69$) $r$ |
|---|---:|---:|---:|---:|---:|
| BSA only | 0.149 | 0.169 | — | — | — |
| PRODIGY | 0.184 | 0.178 | 2.62 | 3.33 | 0.103 |
| UniPPI-v1.0 (Physics Only) | 0.277 | 0.258 | 2.45 | 3.10 | 0.136 |
| ESM-2 150M pLM Only | 0.349 | 0.358 | 2.19 | 2.76 | 0.403 |
| **UniPPI-v2.0 Hybrid (Physics + ESM-2 150M)** | **0.429** | **0.433** | **2.13** | **2.69** | **0.448** |

*Paired 10,000-resample bootstrap vs. PRODIGY: $\Delta r = +0.2445$ (95% CI `[0.1603, 0.3296]`, $p < 10^{-4}$); $\Delta	ext{MAE} = -0.4879\,	ext{kcal/mol}$ (95% CI `[-0.6687, -0.3111]`, $p < 10^{-4}$).*

### AlphaFold 3 Predicted-Structure Discrimination (Track 4B Pilot, $N = 24$, 120 Models)

- **UniPPI-v2.0 Weighted `UIS` ($\ge 0.45$)**: **ROC-AUC = 0.9236**, **PR-AUC = 0.9498**, **F1 = 0.870**, **MCC = 0.753**
- Outperforms Dunbrack `ipSAE` (ROC-AUC 0.9167, MCC 0.676), AF3 `ipTM` (ROC-AUC 0.8993, MCC 0.603), and Unweighted Physics Ablation (ROC-AUC 0.8403, MCC 0.378).
- Exact paired Wilcoxon decoy suppression (`NEG01–NEG12`): mean `UIS` drops from `0.5855` $	o$ `0.0591` ($W = 78.0$, $p = 2.44 	imes 10^{-4}$).

---

## Quick Start

```bash
# Install Tier-1 CLI locally (Python >= 3.10, numpy only)
pip install -e .

# Run Tier-1 Quad-Signal audit on any .cif, .pdb, or AF3 / Boltz-2 / Protenix-v2 .zip
unippi-v2 -i benchmarks/fold_vip1_bzip61.zip -o unippi_v2_out

# Optional: add Tier-2 ESM-2 150M refinement using a trained Colab model
unippi-v2 -i benchmarks/fold_vip1_bzip61.zip -o unippi_v2_out --tier2 v2_tier2_results/unippi_v2_tier2_model.pkl
```

### Verification Suite (Zero CLI $\leftrightarrow$ JS Drift)

```bash
python3 tests/test_v2_modules.py
python3 tests/test_v2_cli_js_parity.py
```

---

## Citation & Provenance
- Frozen v1.0 Preprint: *UniPPI-OWL*, ChemRxiv (`https://doi.org/10.26434/chemrxiv.15013306/v1`).
- UniPPI-OWL v2.0 is maintained as a standalone repository preserving the frozen v1.0 physics core alongside all v2.0 Tier-1 and Tier-2 extensions.
