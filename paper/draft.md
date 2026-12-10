# Where Single-Molecule Odor Embeddings Stop Working: Mixtures, Individuals and Concentration

**Working title (original):** *Beyond Single Molecules: Benchmarking Structure-Based Prediction of Odor-Mixture Perception Across Datasets*

**Snigdha Mishra** — Data Science, NMIMS (MPSTME), Mumbai

*Draft v1, 10 December 2026. Numbers come from the scripts in `src/`; each result names the file it comes from.*

---

## Abstract

Graph neural networks trained on expert odor labels, such as the Principal Odor Map (POM), predict the smell of single molecules at near-human reliability. Real smells, however, are mixtures, are perceived differently by different people, and change with concentration. We test how far a single-molecule embedding carries on each of these three axes, using only public data. **Mixtures:** on 732 mixture pairs from three psychophysical studies, the distance between averaged component embeddings predicts perceived mixture distance no better than the fraction of shared components (r = 0.32 vs 0.45; repeat-measurement ceiling r = 0.77). On pairs with no shared components, the averaged signal for mixtures of more than ten components is matched by a baseline that replaces every component with a random molecule, showing that it reflects mixture size rather than composition. **Individuals:** on 55 people rating 480 molecules, a population model reaches r = 0.40 against the population mean but r = 0.13 against individual people. Because individuals' own repeat ratings agree at only r = 0.21, the model reaches about the same share of the achievable ceiling at both levels (59% and 58%). Per-person models do worse than the population model. **Concentration:** the change in ratings between a molecule's two dilutions is dominated by general shifts in intensity, familiarity and pleasantness. The molecule-specific part is mostly within measurement noise and only weakly predictable from structure (mean r = 0.13). A leakage-safe embedding, trained without any evaluation molecule, gives the same conclusions. Odor embeddings are good descriptions of molecules, but on their own they do not yet describe mixtures, people or concentrations.

---

## 1. Introduction

Mapping molecular structure to perceived smell is a central problem in olfaction. The Principal Odor Map (POM) of Lee et al. (2023) showed that a graph neural network trained on about 5,000 expert-labelled molecules can describe new odorants about as reliably as a trained human panelist. Open re-implementations such as openpom have made this kind of embedding widely available.

Three features of real olfactory experience lie outside what a single-molecule model is trained on:

1. **Most smells are mixtures.** Natural odors contain dozens to hundreds of volatile compounds. The obvious way to extend a molecule embedding to a mixture is to average the embeddings of its components.
2. **People differ.** Odor perception varies between individuals, partly because people carry different sets of functional olfactory receptors (Keller & Vosshall 2016). A model trained on consensus labels predicts an average nose.
3. **Concentration changes smell.** The same molecule can be rated differently at different concentrations, but an embedding computed from structure alone is identical at every concentration.

The 2024 DREAM Olfactory Mixtures Prediction Challenge brought together mixture-similarity data from three studies (Snitz et al. 2013; Bushdid et al. 2014; Ravia et al. 2020). The resulting community model predicts mixture distances with high accuracy from a compact semantic space derived from single-molecule representations (Satarifard et al. 2026). That work asks how well mixture distances *can* be predicted. Here we ask a complementary diagnostic question: **how much of the signal in the simplest structure-based approach — averaging component embeddings — comes from the molecules themselves, and how much from mixture size and shared ingredients?** We extend the same diagnostic logic to individual differences and concentration.

**Contributions.**
- A controlled benchmark of averaged component representations (Morgan fingerprints, RDKit descriptors, POM embeddings and POM-predicted labels) on 732 de-duplicated mixture pairs, with shared-ingredient, mixture-size and shuffled-component baselines and a repeat-measurement ceiling.
- Evidence that, beyond about four components, averaged structure-based predictions reduce to a mixture-size effect.
- A decomposition of population-to-individual accuracy loss into model error and human inconsistency, using leave-one-subject-out and test-retest ceilings.
- A noise-calibrated analysis of concentration-dependent descriptor changes.
- A leakage-safe POM embedding, trained without any evaluation molecule, showing that none of the conclusions depend on the evaluation molecules being in the embedding's training data (true for 98% of them).

---

## 2. Related work

**Single-molecule odor prediction.** The DREAM Olfaction Prediction Challenge showed that perceptual ratings of single molecules can be predicted from chemical features, at both population and individual level (Keller et al. 2017). Graph neural networks trained on the combined GoodScents and Leffingwell datasets improved this further and produced the POM, an embedding that transfers to several other olfactory tasks (Lee et al. 2023).

**Mixtures.** Snitz et al. (2013) predicted the perceptual similarity of mixtures from the angle between summed, normalized physicochemical descriptor vectors. Bushdid et al. (2014) measured the discriminability of mixtures of 10 to 30 components. Ravia et al. (2020) proposed a distance measure that allowed the construction of olfactory metamers. Weiss et al. (2012) showed that large mixtures of diverse molecules converge towards a common percept, "olfactory white". The DREAM 2024 mixture challenge combined these datasets, and its ensemble model outperformed the angle metric and POM-based approaches (Satarifard et al. 2026).

**Individual differences and concentration.** Keller & Vosshall (2016) collected ratings from 55 people for 480 molecules at two concentrations, publishing individual rather than only averaged responses. Keller et al. (2017) found individual perception far harder to predict than population averages.

---

## 3. Data

**Mixture similarity.** We used the training and leaderboard files of the DREAM 2024 Olfactory Mixtures Prediction Challenge, as distributed with the OlfBoost repository (826 rows from seven sub-datasets of Snitz et al. 2013, Bushdid et al. 2014 and Ravia et al. 2020). Each row gives two mixtures and a perceptual distance between 0 (indistinguishable) and 1 (maximally distinct). Labels for the challenge's hidden test set are not public and were not used.

We found that **94 rows repeat a pair already in the data**: all 46 leaderboard pairs repeat training pairs, and some pairs appear in two sub-datasets, for example Ravia 4 and Ravia 5. We merged repeats by averaging their distances, leaving **732 unique pairs** (Bushdid 260, Ravia 234, Snitz 238) over 851 mixtures and 203 molecules. The 85 pairs measured more than once agree at **r = 0.77** (mean absolute difference 0.067). We use this as the ceiling for mixture prediction. The studies measured different things: Snitz and Ravia collected similarity ratings, while Bushdid used discrimination (triangle) tests. We therefore report every result per study as well as pooled.

Mixture sizes (the larger of the two mixtures in a pair) range from 10 to 30 in Bushdid, 4 to 30 in Ravia and 1 to 43 in Snitz. Only 17 pairs involve mixtures of at most four components. Pairs in the Snitz 1 sub-dataset never share a component, whereas Bushdid pairs share components by design.

**Single-molecule ratings.** Keller & Vosshall (2016), from the Pyrfume archive: 55 subjects rated 480 molecules, each at two concentrations (960 stimuli), for intensity, pleasantness and familiarity, and for 20 semantic descriptors. Forty stimuli were presented twice, giving test-retest data. Two stimuli list a CAS number instead of a PubChem CID; we mapped them through the archive's molecule table.

Descriptor ratings appear in the data only where a subject applied the descriptor; no rating of zero exists. Following the original description, in which subjects chose which descriptors to apply to each stimulus, we treat a descriptor not applied on a rated trial as 0 ("does not apply"). Section 5.5 repeats every analysis using only explicitly given ratings.

**Embedding training data.** The curated GoodScents–Leffingwell set distributed with openpom contains 4,983 molecules with 138 odor labels. Of the evaluation molecules, 199 of 203 mixture molecules and 468 of 480 Keller molecules also appear in this set, which motivates the leakage-safe embedding below.

---

## 4. Methods

### 4.1 Molecular representations
All structures were canonicalized with RDKit. Fourteen pairs of CIDs share a canonical SMILES, because PubChem's canonical SMILES drops stereochemistry; these molecules receive identical features.
- **Morgan:** 2,048-bit Morgan fingerprints, radius 2.
- **RDKit descriptors:** all RDKit 2D descriptors with fewer than 5% missing values, median-imputed, clipped at the 0.5th and 99.5th percentiles, and z-scored (167 features).
- **POM embedding and POM labels:** we re-implemented the POM architecture in PyTorch: edge-conditioned message passing for five steps with a GRU update and a residual connection; sum, mean and max graph readout instead of set2set; and a 392–392–256 feed-forward network whose 256-dimensional layer is the embedding, followed by 138 sigmoid outputs. Training used class-weighted binary cross-entropy, Adam (learning rate 10⁻³, halved every 15 epochs) and early stopping on validation macro-AUROC (patience 15), with a random 80/10/10 split. We used the 256-dimensional embedding and the 138 predicted label probabilities as two separate representations. We trained three seeds of each of two variants: **standard**, using all 4,983 molecules, and **leakage-safe**, with every mixture and Keller molecule removed from training (4,473 molecules). Test macro-AUROC was 0.872 ± 0.002 (standard) and 0.868 ± 0.007 (leakage-safe), mean ± SD over three seeds, compared with about 0.89 reported for openpom. A repeat of the leakage-safe model with an iterative multi-label stratified split (Sechidis et al. 2011), as used by openpom, gave 0.870.

### 4.2 Mixture analysis (RQ1)
A mixture is represented by the **mean of its components' vectors**, the equal-weight assumption, since component intensities are not available. Predicted distance is the cosine distance between the two mean vectors. For z-scored descriptors this ranks pairs the same way as the Snitz angle distance.

**Baselines.** (i) *Overlap:* 1 − n_shared / n_union. (ii) *Shuffled components:* every mixture keeps its size, but its components are replaced by random molecules from the pool (100 draws, or 50 in the size analysis). (iii) *Partial correlation:* correlation of the prediction with the target after regressing both on the overlap fraction, n_A, n_B and n_A × n_B.

**Trained models (Level 2).** Pair features are the overlap fraction, n_A, n_B and n_shared ("base"), plus, for each representation, the cosine and Euclidean distances between the mean vectors and the absolute difference of the mean vectors after PCA to 20 dimensions. We fitted ridge regression and random forests (300 trees, minimum leaf size 5) under two splits. In *leave-mixture-out* splitting, mixtures are assigned to five folds by their component set, and a test pair contains at least one held-out mixture that never appears in training. In *cross-study* splitting, models are trained on two studies and tested on the third.

**Size analysis.** Pairs are binned by max(n_A, n_B). We report Pearson r with 1,000-sample bootstrap 95% confidence intervals and the shuffled baseline, separately for all pairs and for pairs with no shared component.

### 4.3 Individual variability (RQ2)
We used the higher-concentration stimulus of each molecule and first presentations only. For each of the 23 rating scales, ridge regression with 5-fold molecule-wise cross-validation predicted (a) the population mean rating and (b) each subject's own ratings, using a per-subject model. The population model's predictions were also scored against each subject, for subjects with at least 30 rated molecules. Ceilings were computed as follows:
- **Population ceiling:** split-half reliability of the population mean, Spearman–Brown corrected, over 20 random splits.
- **Individual ceiling:** correlation of each subject with the mean of the other 54 (leave-one-subject-out).
- **Test-retest:** each subject's repeat ratings on the 40 replicated stimuli.

### 4.4 Concentration (RQ3)
For each molecule and scale, the shift is the population mean at the higher concentration minus that at the lower. We estimated the noise in a shift from the 40 replicated stimuli: the variance of the difference between repeat and first population means. *Reliable fraction* = 1 − noise variance / observed variance of the shift across molecules. Ridge regression (5-fold cross-validation) predicted the shift from structure, both directly and after removing the part linearly explained by the intensity shift. Finally, we compared a model that predicts ratings from structure alone with one that also receives a concentration indicator, log₁₀ concentration and their interactions with the top 10 principal components, cross-validated by molecule.

---

## 5. Results

### 5.1 Mixtures: averaging adds little beyond shared ingredients and size (RQ1)

**Untrained comparison** (`results/rq1_level1_by_dataset.csv`). Table 1 gives the correlation between predicted and measured mixture distance. The fraction of shared components alone, which involves no chemistry, is the strongest predictor overall (r = 0.45) and in Bushdid and Ravia. Every averaged representation reaches r ≈ 0.32–0.34. The POM embedding, trained to predict odor, is no better than plain Morgan fingerprints. The leakage-safe embedding performs the same as the standard one. All models remain far below the repeat-measurement ceiling of r = 0.77.

**Table 1.** Pearson r between predicted and measured distance (cosine distance of mean component vectors; bootstrap 95% CI for all pairs). POM values are means over three seeds (SD ≤ 0.04).

| | all (732) | Bushdid (260) | Ravia (234) | Snitz (238) |
|---|---|---|---|---|
| Overlap fraction (no chemistry) | **0.45** [0.39, 0.51] | **0.61** | **0.31** | 0.34 |
| Morgan | 0.34 [0.28, 0.40] | 0.45 | 0.27 | 0.39 |
| RDKit descriptors | 0.34 [0.28, 0.40] | 0.52 | 0.20 | 0.26 |
| POM embedding | 0.32 | 0.46 | 0.21 | 0.38 |
| POM embedding, leakage-safe | 0.32 | 0.45 | 0.21 | 0.39 |
| POM predicted labels | 0.32 | 0.43 | 0.28 | 0.37 |
| Repeat-measurement ceiling | 0.77 | | | |

**What the averaged signal contains.** After the overlap fraction and both mixture sizes are regressed out, partial correlations fall to 0.03 (RDKit), 0.11 (Morgan) and 0.11–0.14 (POM variants). In Snitz, where pairs rarely share components, the shuffled-component baseline — the same mixture sizes filled with random molecules — almost matches the real molecules (r = 0.37 vs 0.39 for Morgan; 0.36 vs 0.40 for the leakage-safe POM embedding). Most of the apparent skill in Snitz therefore comes from mixture size, not composition.

**Trained models** (`results/rq1_level2.csv`). With leave-mixture-out cross-validation grouped by component set, a random forest using only overlap and sizes reaches r = 0.49. **Adding any chemical representation lowers this** (0.43–0.47), and chemistry-only models reach 0.39–0.44. In cross-study transfer, models built on overlap fail on Snitz (ridge r = −0.00), because Snitz pairs share no components, whereas chemistry-only ridge models transfer to Snitz at r = 0.32–0.44. Chemistry carries some signal, then, but only where shared ingredients are absent, and even there much of it is a size effect.

### 5.2 Where averaging stops working: mixtures with no shared components (RQ1)

Because overlap rises with mixture size in these datasets, we repeated the size analysis on the 318 pairs that share no component (Figure 3, `results/zero_overlap_by_size.csv`).

**Table 2.** Pearson r on zero-overlap pairs by mixture size; shuffled = same sizes, random molecules.

| components (max of pair) | pairs | POM emb. | POM leakage-safe | Morgan | shuffled baseline |
|---|---|---|---|---|---|
| 1–4 | 17 | 0.38 [−0.18, 0.71] | 0.38 | 0.27 | 0.07 |
| 5–10 | 144 | −0.05 | −0.01 | 0.01 | 0.06–0.08 |
| 11–20 | 57 | 0.34 | 0.36 | 0.29 | 0.28–0.29 |
| 21+ | 100 | 0.39 | 0.37 | 0.39 | 0.38–0.39 |

Only the smallest mixtures show a chemistry signal above the shuffled baseline, and that bin has 17 pairs and a confidence interval that includes zero. From 5 to 10 components the averaged representations carry no information. Above 10 components, real and random molecules predict equally well. **Averaging component embeddings therefore stops carrying molecule-specific information somewhere between 4 and 10 components; beyond that it measures mixture size.** The data contain too few small-mixture pairs to locate the cut-off more precisely.

### 5.3 Individuals: the loss is set by human consistency, not the model (RQ2)

**Table 3.** Mean Pearson r over 23 rating scales (`results/rq2_summary.csv`).

| features | vs population mean | same model vs each person | model trained per person |
|---|---|---|---|
| POM embedding (leakage-safe) | **0.40** | 0.13 | 0.07 |
| Morgan | 0.37 | 0.12 | 0.04 |
| RDKit descriptors | 0.37 | 0.12 | 0.05 |
| Ceiling | 0.69 (split-half) | 0.23 (others' mean); 0.21 (own test-retest) | |

Moving from population to individual prediction cuts r by about two-thirds (0.40 → 0.13). The achievable ceiling falls by the same proportion (0.69 → 0.23). Relative to its ceiling, the population model reaches 59% at population level and 58% at individual level. **The loss therefore reflects how inconsistently individuals rate odors — their own repeat ratings agree at only r = 0.21 — rather than a failure of the model.** Training a separate model per person is worse than applying the population model to that person (0.07 vs 0.13): with about 440 noisy ratings per person, borrowing strength from the population wins. Pleasantness transfers best to individuals (0.30), followed by garlic (0.24) and sweet (0.23). Specific descriptors such as garlic, fish and fruit are predicted well at population level (0.59–0.64) but transfer poorly. The POM embedding is the best of the three representations for this task, by a small margin (Figure 4).

### 5.4 Concentration: mostly general shifts and noise (RQ3)

**Size of the effect** (`results/rq3_by_descriptor.csv`, Figure 5). Moving to the higher concentration raises intensity by 25.8 points on average (0–100 scale) and familiarity by 8.2, and lowers pleasantness by 3.7 (all p < 0.001). For the 20 semantic descriptors the mean shift is between −0.4 and 4.1 points. Across molecules, on average only 19% of the variance in shifts exceeds the noise estimated from repeated stimuli. Clear molecule-specific shifts appear for fruit (70%), pleasantness (68%), sweet and familiarity (51%). For sweaty, sour, fish, burnt and wood, the shifts are indistinguishable from noise.

**Predictability from structure.** Structure predicts the shift weakly: mean cross-validated r = 0.13 for the POM embedding, 0.11 for RDKit descriptors and 0.08 for Morgan (R² ≈ 0.02). The best cases are fruit (0.38), garlic (0.34) and decayed (0.26). Removing the part explained by the intensity shift leaves these values almost unchanged.

**Adding concentration as an input.** Adding a concentration indicator and log concentration raises the mean r over all ratings from 0.30 to 0.35. Almost all of this gain is in intensity (0.21 → 0.59) and in scales that follow intensity: familiarity (0.25 → 0.37), chemical (0.16 → 0.31) and acid (0.21 → 0.38).

### 5.5 Robustness

- **Seeds.** Across three training seeds, mixture correlations vary by SD ≤ 0.01 overall (`results/pom_seed_summary.csv`).
- **Leakage.** The leakage-safe embedding matches or slightly exceeds the standard one in every analysis, so none of the conclusions depend on the evaluation molecules being in the embedding's training data.
- **Split.** Training the leakage-safe embedding with an iterative stratified split instead of a random one gives the same AUROC (0.870) and the same mixture results (r = 0.31 vs 0.32; partial r = 0.11 vs 0.12).
- **Repeated pairs.** Merging the 94 repeated rows changed scores by a few hundredths (for example, the overlap-and-size random forest moved from 0.45 to 0.49 once cross-validation was grouped by component set) and left every conclusion unchanged.
- **Zero-fill assumption.** Using only explicitly given ratings leaves far fewer data points per person and scale (median 37 molecules). All correlations and ceilings drop, but the conclusions hold. For RQ2, population r is 0.16 against individual r 0.06, and per-person models are worse still (r < 0). For RQ3, the shift is unpredictable from structure (r between −0.02 and 0.01), and adding concentration still helps mainly intensity (`results/*_nofill.csv`).

---

## 6. Discussion

**A single-molecule embedding is a good description of molecules, not of mixtures, people or concentrations.** On its own task, our POM re-implementation reaches a macro-AUROC of 0.87, and it is the best of the three representations for population-average ratings. On each of the three axes tested here, however, its contribution is small or explained by something else.

**Mixtures.** Equal-weight averaging assumes that each component contributes the same amount to a mixture's smell. In reality, a few strong odorants dominate, and large mixtures of diverse molecules converge towards a common percept, "olfactory white" (Weiss et al. 2012). Both effects are consistent with our finding that above about 10 components, the averaged vector mainly tracks mixture size. That a model trained to predict odor is no better than a fingerprint when averaged suggests the bottleneck is the aggregation, not the molecule representation.

**Relation to the DREAM 2024 community model.** Satarifard et al. (2026) show that mixture distances can be predicted with high fidelity from a compact semantic space derived from single-molecule representations, using learned models and an ensemble. Our results do not contradict this. They show that the *simple* averaging route leaves most of the available signal (up to the 0.77 ceiling) unused, and that a model given only shared components and sizes is a strong baseline that any mixture model should report. **Future mixture papers should report an overlap-and-size baseline and a shuffled-component baseline**; without them, size effects can be mistaken for chemical understanding.

**Individuals.** The usual framing, that individual prediction is much harder than population prediction, is true in absolute terms but misleading. Measured against what is achievable, the model does as well for individuals as for the population. Improving individual prediction requires more reliable individual data (repeated ratings, trained panels) rather than better molecular representations. That per-person models perform worse than the population model argues for hierarchical models that shrink individual estimates towards the population.

**Concentration.** Most concentration effects in these data are general: higher concentration means stronger, more familiar and slightly less pleasant. These are better modelled from an intensity or concentration input than from structure. The molecule-specific part is small relative to measurement noise. A structure-only embedding cannot represent concentration, and these data are not precise enough to show that molecule-specific concentration effects are learnable.

**Limitations.**
1. Only 17 zero-overlap pairs have four or fewer components, so the point where averaging fails cannot be located precisely.
2. Component intensities and ratios are not available, so the equal-weight assumption could not be tested against weighted alternatives.
3. The three mixture studies measured different quantities (similarity ratings vs discrimination). Pooled results should be read with the per-study results.
4. The POM model is a re-implementation (sum/mean/max readout instead of set2set; single models rather than an ensemble), with AUROC slightly below the published openpom value.
5. The RQ2/RQ3 analyses rely on treating unapplied descriptors as zero. A check without this assumption gives the same conclusions, but with weaker absolute values.
6. The test-retest noise in RQ3 is estimated from only 40 stimuli.
7. Embeddings were trained on expert labels and evaluated on ratings from untrained subjects.

## 7. Conclusion

Averaging single-molecule odor embeddings is a weak model of mixture perception. Beyond a handful of components it measures mixture size, and it does not beat counting shared ingredients. Individual differences limit prediction through human inconsistency rather than model error. Concentration effects are mostly general or within noise. Progress on all three fronts depends less on better molecule embeddings than on better aggregation (weighted, interaction-aware pooling), more reliable individual data, and explicit concentration inputs.

## Figures

- **Figure 1.** Schematic of the study (to be drawn): molecules → embeddings → mixture vectors / individual models / dilution pairs.
- **Figure 2.** `figures/fig3_rq1_by_size_draft.png` — mixture correlation by size, per study, with shuffled baselines.
- **Figure 3.** `figures/fig_zero_overlap_by_size.png` — zero-overlap pairs by size.
- **Figure 4.** `figures/fig4_rq2_variability.png` — population vs individual prediction per rating scale, with ceilings.
- **Figure 5.** `figures/fig5_rq3_concentration.png` — reliable share of the concentration shift, and its predictability from structure.

## Data and code availability
All code, processed data and results: (GitHub link to be added). Raw data are downloaded by `src/00_download.sh` from public sources.


---

## References

- Bushdid C, Magnasco MO, Vosshall LB, Keller A (2014). Humans can discriminate more than 1 trillion olfactory stimuli. *Science* 343:1370–1372.
- Keller A, Vosshall LB (2016). Olfactory perception of chemically diverse molecules. *BMC Neuroscience* 17:55. doi:10.1186/s12868-016-0287-2
- Keller A, Gerkin RC, Guan Y, et al. (2017). Predicting human olfactory perception from chemical features of odor molecules. *Science* 355:820–826.
- Lee BK, Mayhew EJ, Sanchez-Lengeling B, et al. (2023). A principal odor map unifies diverse tasks in olfactory perception. *Science* 381:999–1006. doi:10.1126/science.ade4401
- Ravia A, Snitz K, Honigstein D, et al. (2020). A measure of smell enables the creation of olfactory metamers. *Nature* 588:118–123.
- Satarifard V, et al. (2026). A semantic-based community model for high-fidelity tuning of olfactory mixture distances. *PNAS* 123(32):e2611057123. (Preprint: bioRxiv 10.64898/2025.12.13.694160.)
- Snitz K, Yablonka A, Weiss T, et al. (2013). Predicting odor perceptual similarity from odor structure. *PLoS Computational Biology* 9(9):e1003184.
- Weiss T, Snitz K, Yablonka A, et al. (2012). Perceptual convergence of multi-component mixtures in olfaction implies an olfactory white. *PNAS* 109:19959–19964.
- Sechidis K, Tsoumakas G, Vlahavas I (2011). On the stratification of multi-label data. *ECML PKDD*, 145–158.
- Gilmer J, Schoenholz SS, Riley PF, Vinyals O, Dahl GE (2017). Neural message passing for quantum chemistry. *ICML*.
- Data and code: OlfBoost repository (github.com/Satarifard/CWYK-Olfboost); Pyrfume data archive (github.com/pyrfume/pyrfume-data); openpom (github.com/ARY2260/openpom).
