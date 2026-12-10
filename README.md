# Where single-molecule odor embeddings stop working: mixtures, individuals and concentration

Code, data and paper draft for Snigdha Mishra's olfaction research paper. Rebuilt December 2026.
**Paper draft: [`paper/draft.md`](paper/draft.md)** — every number in it comes from a file in `results/`.

## Research questions
1. **Mixtures:** does the average of component embeddings predict mixture similarity, and at what number of components does it stop working?
2. **Variability:** how much accuracy is lost going from population-average to per-person prediction?
3. **Concentration:** do embeddings capture the change in descriptors between a molecule's two dilutions?

## Run everything
```bash
pip install -r requirements.txt           # + torch and iterative-stratification for step 04c
bash src/00_download.sh                   # DREAM 2024 mixture data, openpom data, Keller 2016
cd src
python 01_prepare_mixtures.py             # mixtures.csv, pairs.csv (repeats merged), pairs_raw.csv
python 02_prepare_keller.py               # keller_long.parquet
python 03_molecules.py                    # molecules.csv + overlap with the embedding's training set
python 04_features.py                     # Morgan, RDKit descriptors
python 04c_pom_torch.py                   # POM re-implementation (PyTorch, ~15-25 min CPU); add --exclude-eval for
                                          # the leakage-safe version, --seed N for more seeds, --stratified for the split check
python 05_rq1_level1.py                   # RQ1 untrained comparison
python 06_fig_rq1.py                      # RQ1 figure by size
python 07_rq1_level2.py                   # RQ1 trained models (leave-mixture-out, cross-study)
python 08_seeds_and_zero_overlap.py       # seed robustness + zero-overlap size analysis
python 09_rq2_variability.py              # RQ2 (~8 min); add --no-fill for the sensitivity check
python 10_rq3_concentration.py            # RQ3; add --no-fill for the sensitivity check
```
`04b_openpom_features.py` is the original openpom route (needs DGL, which would not install on Colab); it is not used.
`data/raw/` is re-downloadable and is left out of git.

## Key facts about the data (found by the scripts)
- **Mixtures:** the DREAM 2024 challenge files have 826 rows, but **94 repeat a pair already present** (all 46 leaderboard pairs, plus overlaps such as Ravia 4/5). After merging: **732 unique pairs** (Bushdid 260, Ravia 234, Snitz 238), 851 mixtures, 203 molecules. Repeated pairs agree at **r = 0.77**, which is the ceiling for mixture prediction.
- Only 17 pairs involve mixtures of ≤4 components; Snitz 1 pairs never share components.
- **Keller 2016:** 55 subjects, 480 molecules × 2 concentrations, 40 stimuli repeated, 23 rating scales. Descriptors appear only when applied (no zeros in the data); unapplied descriptors are treated as 0, with a `--no-fill` check.
- **Leakage:** 199/203 mixture molecules and 468/480 Keller molecules are in the embedding's training set, hence the leakage-safe embedding (trained on the remaining 4,473 molecules).
- 14 pairs of CIDs share a SMILES (stereochemistry lost in PubChem SMILES) and get identical features.

## Headline results (details and tables in the draft)
- **RQ1:** shared-component fraction r = 0.45; averaged Morgan 0.34, RDKit 0.34, POM 0.32; ceiling 0.77. With trained models, overlap + size gives 0.49 and adding chemistry lowers it. On zero-overlap pairs, chemistry beats a random-molecule baseline only for ≤4 components (17 pairs); above 10 components real and random molecules predict equally well.
- **RQ2:** population r = 0.40 vs individual r = 0.13, but ceilings fall equally (0.69 → 0.23), so the model reaches ~58–59% of the ceiling at both levels. Per-person models are worse (0.07).
- **RQ3:** concentration mainly shifts intensity (+26), familiarity (+8) and pleasantness (−4); only ~19% of molecule-specific shift variance exceeds noise; structure predicts the shift at r = 0.13.

## Results files
| file | contents |
|---|---|
| `results/rq1_level1_by_dataset.csv`, `rq1_level1_controlled.csv` | RQ1 untrained correlations, partial correlations |
| `results/rq1_level2.csv` | RQ1 trained models |
| `results/zero_overlap_by_size.csv`, `pom_seed_summary.csv` | RQ1 size analysis, seed robustness |
| `results/rq2_summary.csv`, `rq2_by_descriptor.csv` (+ `_nofill`) | RQ2 |
| `results/rq3_summary.csv`, `rq3_by_descriptor.csv` (+ `_nofill`) | RQ3 |
| `features/pom_training_log*.csv` | POM training AUROCs per run |

## Still to do
- Draw Figure 1 (study schematic).
- Have the supervisor read `paper/draft.md`; choose the target venue (see manual: Chemical Senses, PLOS Comp Bio, J. Cheminformatics, or an ML-for-science workshop; arXiv/bioRxiv preprint first).
- Optional: weighted or interaction-aware pooling for mixtures; hierarchical (shrinkage) models for individuals.
