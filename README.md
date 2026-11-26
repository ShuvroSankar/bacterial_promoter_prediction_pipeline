# 🧬 HybProm — Bacterial Promoter Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hybprom-bacterial-promoter-predictor.streamlit.app/)

HybProm is a hybrid two-stage XGBoost classifier for bacterial promoter windows. It combines DNA duplex stability (DDS), k-mer frequencies and −10/−35 motif scores into 171 features, and explains each prediction with SHAP.

> **HybProm classifies windows that are already aligned to a known transcription start site (TSS). It is not a genome scanner.** Shifting the window by ±5 bp drops recall to roughly the level of shuffled sequences (see [Window sensitivity](#window-sensitivity)).

**Live app:** <https://hybprom-bacterial-promoter-predictor.streamlit.app/>

## Input

Exactly **81 bp** (A/C/G/T only), covering **−60 to +20 relative to the TSS, with the TSS as the 61st base** (index 60). The app rejects other lengths, because trimming or padding changes the alignment the model was trained on.

Example sequences (taken from the training data, so their confidences are *not* evidence of generalisation):

- Promoter: `TAACATTACTGTAAGGATATTGAAATAAAAAATAGCTGGTTGATCGTGTATAATCTTCCTAGATGTTAACAAACAGGGGGA`
- Non-promoter: `AAGAGAAGCCGACAATCATAGCTACGCCGATCATCGCCGCAAAACCACCAGCAAACGGCGCTTCGCCGATTGTCCAGTTGC`

## Model

```
81 bp window (−60 … +20, TSS = base 61)
        │
Feature extraction (171 features)
  ├─ Basic statistics: GC%, AT%, entropy, length (4; length is constant here)
  ├─ Motif scores: −10 box, −35 box (2)
  ├─ Dinucleotide frequencies (16)
  ├─ Trinucleotide frequencies (64)
  ├─ DDS summary statistics (5)
  └─ DDS positional values (80)
        │
Stage 1: XGBoost (200 trees, depth 7, lr 0.1, subsample 0.8)
        │
Top 30 features by mean |SHAP| on the training partition
        │
Stage 2: XGBoost (100 trees, depth 5) on those 30 features
        │
If Stage 1 probability is in [0.3, 0.7): average Stage 1 and Stage 2.
Otherwise: Stage 1 decides. Threshold 0.5.
```

Positional DDS values use the CDBProm stability table. The 5 DDS summary statistics use a separate 16-value table. K-mer counts are non-overlapping, normalised by L − k + 1.

## Results

Training data: 7,990 balanced 81 bp windows (3,305 + 690 promoters and the same number of non-promoters, from *E. coli* and *B. subtilis*).

| Evaluation | Accuracy | AUC |
|---|---|---|
| Random 80/20 split, primary split (seed 42), Stage 1 | 81.4% | 0.895 |
| Random split, mean ± s.d. over 10 splits | 81.8 ± 0.9% | 0.900 |
| Genomic-block split, 100 kb blocks (10 splits) | 81.1 ± 1.0% | 0.893 |
| Genomic-block split, 500 kb blocks (10 splits) | 81.1 ± 0.9% | 0.895 |
| Archaea (cross-domain, 7,494 sequences) | 53.5% | 0.556 |

Main findings (details in the paper):

- **DDS carries most of the signal.** DDS-only models reach about 80–81%, and GC content alone reaches about 74%. The hybrid is ahead of DDS-only by 1.6 points on average under random splits and 0.6–0.7 points under block splits, which no single test split can distinguish from zero.
- **Random splits overstate k-mer accuracy.** 27.9% of random-split test sequences have a training sequence within 80 bp on the genome. K-mer-only models lose 2–3 points under block splits, while DDS models lose none.
- **Stage 2 gives at most a small benefit.** Nested 5-fold CV: +0.6 points under random folds (p = 0.001), and +0.2 / +0.1 points under block folds (p = 0.44 / 0.69).

### External validation (RegulonDB v14.5)

86% of the 3,964 RegulonDB promoters overlap a training window, so recall on the full set (91.6%) is **not** an external result. On the **541 promoters with no overlapping training window**, recall is 68.9% (70.4% two-stage). Mononucleotide-shuffled copies of those sequences are called promoters 51.4% of the time, so composition explains a substantial part of the positive rate, although the real sequences score clearly higher.

### Window sensitivity

On the 541-promoter subset, recall is 68.9% at the training alignment, 68.0% / 56.4% at −2 / +2 bp, 53.4% / 48.1% at ±5 bp and 43.1% / 43.6% at ±10 bp, which is close to or below the shuffled-sequence rate.

### Cross-domain (archaea)

Near-chance performance on archaeal sequences (accuracy 53.5%, AUC 0.556, recall 55.7%) is consistent with archaea using a TBP/TFB-BRE system rather than −10/−35 boxes. It is **not, on its own, evidence of domain specificity**: the alignment of the archaeal windows to their TSS was not verified, and GC content (the top-ranked feature) may differ between the training and archaeal genomes. The archaeal negatives are the shuffled sequences distributed with the dataset (equal GC to the promoters). Scanning all 20 possible 81 bp window start positions within the 100 bp sequences gives AUC between 0.47 and 0.60, so no small shift rescues performance (`analysis/run_archaea.py`; the scan is a diagnostic, not a performance estimate).

## Limitations

- Non-promoter windows are 81 bp genomic fragments, and the dataset authors' selection procedure was not independently verified. GC content alone solves about 74% of the task.
- Only two species are used.
- The CDBProm comparison is indirect (its 86.15% was measured on its own data, which is distributed as precomputed DDS values rather than sequences).
- The model is sensitive to window alignment.
- The DDS summary statistics use a different table from the positional DDS values.

## Training data

- **Data_1**: the *E. coli* / *B. subtilis* part of the public dataset of Liu et al. (2023). Windows are 81 bp, −60 to +20 around the TSS (verified for *E. coli* by mapping to K-12 MG1655, U00096.3). 158 exact duplicate sequences (2.0%) are retained.
- **RegulonDB v14.5** (`PromoterSet.tsv`): used only for external evaluation. See the RegulonDB terms of use before redistributing it.
- **Archaea**: dataset of Sganzerla Martinez et al. (2022) (3,753 promoters and 3,741 shuffled controls, 100 bp), used only for cross-domain testing. It is downloaded at run time from a pinned commit and is not redistributed here (the dataset repository has no licence file).

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit web application |
| `stage1_xgb.pkl`, `stage2_xgb.pkl` | Trained Stage 1 and Stage 2 models |
| `feature_names.pkl` | The 171 feature names, in model order |
| `top_idx.pkl` | The 30 SHAP-selected features used by Stage 2 |
| `viz_data.pkl` | Precomputed data for the app's cross-domain plots |
| `HybProm.ipynb` | Early exploratory notebook (development history). The paper's results come from the scripts in `analysis/`, not from this notebook |
| `run_ablation*.py` | Early evaluation scripts (`run_ablation2.py` and `run_ablation3.py` need `run_ablation.py` alongside) |
| `analysis/` | Feature extractor, ablation, nested-CV, RegulonDB and archaea scripts (see below) |
| `Data_1/` | *E. coli* and *B. subtilis* training data |
| `requirements.txt` | Python dependencies |

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The `.pkl` models must be loaded with the same `xgboost` and `scikit-learn` versions they were saved with (see `requirements.txt`).

## Reproducing the paper

Results in the paper were produced with the versions pinned in `requirements.txt`. Retraining under other xgboost/scikit-learn versions can shift Stage 2 results by a few tenths of a point (for example, xgboost 3.4.1 gives a two-stage CV gain of +0.3 points, p = 0.09, rather than +0.6, p = 0.001).

Run everything from the repository root.

| Paper item | Script / notebook |
|---|---|
| Feature-set comparison, random split (Table III, "Random" column) | `analysis/hybprom_ablation.py` |
| Stage 1 vs two-stage, single random split (Table IV) | `run_ablation2.py`, `analysis/hybprom_ablation.py` |
| Stage 1 vs two-stage, nested 5-fold CV, random folds (Table IV) | `run_ablation3.py`, `analysis/hybprom_ablation.py` |
| Genomic-block splits (Tables III and IV, block columns) | Not included in this repository |
| Neighbour leakage on the genome (0 / 80 / 1000 bp) | Not included in this repository |
| RegulonDB overlap, 541-promoter subset and window shifts | Not included (`analysis/run_regulondb.py` runs the saved models on the full RegulonDB set only) |
| Archaeal cross-domain test and window-offset scan | `analysis/run_archaea.py` |

```bash
python analysis/make_training_table.py          # writes hybprom_train.csv from Data_1
python analysis/hybprom_ablation.py --table hybprom_train.csv --seq-col sequence --label-col label --seed 42 --redundancy
python analysis/run_regulondb.py --seqs PromoterSet.tsv
python analysis/run_archaea.py                  # downloads the archaeal dataset; offset 0 gives acc 0.535, AUC 0.556
```

`hybprom_ablation.py` should print `SANITY: Hybrid full test acc = 0.814, AUC = 0.895`. Its similarity check uses shared 12-mers, which is not the same as the genome-coordinate leakage measure in the paper.

## References

- Liu X., Teng L., Luo Y., Xu Y. (2023). Prediction of prokaryotic and eukaryotic promoters based on information-theoretic features. *Biosystems* 231:104979.
- Sganzerla Martinez G. et al. (2024). CDBProm: the Comprehensive Directory of Bacterial Promoters. *NAR Genomics and Bioinformatics* 6(1):lqae018.
- Sganzerla Martinez G., Perez-Rueda E., Sarkar S., Kumar A., de Ávila e Silva S. (2022). Machine learning and statistics shape a novel path in archaeal promoter annotation. *BMC Bioinformatics* 23:171.
- Salgado H. et al. (2024). RegulonDB v12.0: a comprehensive resource of transcriptional regulation in *E. coli* K-12. *Nucleic Acids Research* (gkad1072). Data used here: release 14.5.
- Lundberg S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2:56–67.
- Chen T., Guestrin C. (2016). XGBoost: a scalable tree boosting system. *KDD*.

## Citation

Paper under review: *HybProm – A Hybrid Two-Stage XGBoost Classifier for Bacterial Promoter Prediction*. Citation details will be added upon acceptance.
