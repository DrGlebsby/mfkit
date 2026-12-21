# Ridge35 polyimide and copolyetherimide QSPR reproduction

This package calculates structural descriptors, compares feature-selection and
prediction procedures, fits the final GPR to all **1213 Dataset 1 structures**,
and applies that model to copolymer Datasets 2 and 3. Targets and errors are in °C.

## Installation and complete calculation

Use Python 3.12 and Git. Run from this directory in a fresh checkout. On Windows,
create both environments under a short path to accommodate deep TensorFlow and
PyTorch header paths. The checkout can live elsewhere.

```powershell
$mfkitEnvRoot = Join-Path $env:TEMP 'mfkit-021'
$mfkitMainEnv = Join-Path $mfkitEnvRoot 'm'
$mfkitGraphEnv = Join-Path $mfkitEnvRoot 'g'
py -3.12 -m venv $mfkitMainEnv
py -3.12 -m venv $mfkitGraphEnv
$mfkitPython = Join-Path $mfkitMainEnv 'Scripts\python.exe'
$mfkitGraphPython = Join-Path $mfkitGraphEnv 'Scripts\python.exe'
& $mfkitPython -m pip install -r requirements.txt ..
& $mfkitGraphPython -m pip install -r requirements-chemprop.txt
& $mfkitPython reproduce.py --chemprop-python $mfkitGraphPython
```

AutoGPR is pinned to the public source commit used for the calculations.
The results report opens after completion; use `--no-show` for unattended runs.
Matching checkpoints resume completed calculations. All outputs are generated in `results/`.
Use a fresh checkout for this release if you have results from an earlier version.
Chemprop runs in its separate environment. The launcher detects `.venv-chemprop`;
`--chemprop-python PATH` can specify another Python executable.

## Calculation stages

Each stage can be run using `reproduce.py --stage STAGE`.

| Stage | Calculation |
| --- | --- |
| `prepare` | DSC data preparation, descriptors and filtering |
| `selection` | Nested feature-selection comparison, Tables 1–2 |
| `dml` | Descriptor point effects, Figure 3 |
| `models` | Train/test and five-fold comparison of six regressors, Table 3 |
| `dmpnn` | Chemprop D-MPNN benchmark on the identical splits, Table 3 |
| `final` | Fit the selected GPR on all 1213 structures |
| `dmpnn-final` | Fit the fixed D-MPNN on all 1213 structures |
| `shap` | Kernel SHAP for the final full-data GPR |
| `validation` | Three aggregation paths on Dataset 2 |
| `design` | PEI 0 waterfall and descriptor directions for Figure 9 |
| `dmpnn-map` | Full-prediction Myerson atom map of PEI 0, after Figure 9 |
| `experimental` | Dataset 3 predictions by Paths 1 and 3 |
| `figures` | Publication PNG (600 dpi), PDF and SVG figures |
| `verify` | Numerical checks of inputs, models, predictions and tables |
| `report` | Tables, figures and metrics in `results/REPORT.html` |
| `all` | All stages in the order above |

## Dataset 1 and descriptors

Calculations start from the supplied `data/Dataset_1.csv`: 1213 valid DSC-measured
structures, retaining original source-row IDs and file order. The table cites
[Zhang et al.](https://doi.org/10.1021/acs.jpcb.4c00756). The upstream source
Excel files are not required. Datasets 1–3 are also deposited at
[Zenodo](https://doi.org/10.5281/zenodo.25192884).

The featurizer calculates 162 structural descriptors directly from SMILES and
requires no external quantum-chemistry program. RingCount is the RDKit count;
NumRotatableBonds is the RDKit count plus one. Columns with nonzero values in
less than 3% of the training rows, constants and correlations above |r| = 0.95
are filtered. The full-data candidate pool contains 56 descriptors.

PCC, mutual information, RF importance and standardized Ridge magnitudes retain
35 features each. Five outer shuffled KFold splits and three inner folds compare
the procedures with XGBoost; seed is 42. Filters, scaling, rankings and tuning
use the corresponding training rows. Mean inner R² is the primary criterion.
The selected procedure is repeated on all Dataset 1 to obtain Table 2.

## Benchmark models and final GPR

Table 3 compares Lasso, KNN, SVR, MLP, XGBoost, AutoGPR and Chemprop D-MPNN. The train/test split
is `train_test_split(test_size=0.2, shuffle=True, random_state=42)`, with 970/243
structures. The five-fold model comparison refits Ridge selection within each
outer train. These benchmark results and Figure 4 retain their train/test roles.

After model comparison, `--stage final` fits AutoGPR to all 1213 structures and
the full-data Ridge35 list. Its row order is a seed-42 source-ID permutation.
AutoGPR uses the full `get_faster_config` search, five internal folds and four
processes. The final checkpoint is:

```
results/homopolymer/models/GPR_final.joblib
```

`GPR_main.joblib` is the 970-row benchmark checkpoint for Table 3/Figure 4.
SHAP and every subsequent copolymer calculation load `GPR_final.joblib`.

The D-MPNN uses repeat-unit SMILES with both `*` connection sites retained as
graph nodes, without additional molecular descriptors. Its fixed configuration
uses three message-passing steps, hidden size 300, one 300-unit hidden readout
layer, mean aggregation, batch size 64 and no dropout. Three inner folds within
each training partition determine the epoch count. R² and MAE are reported on
the main train/test split and five outer folds. The final model is refitted to
all 1213 structures for 187 epochs using one CPU thread and saved in
`results/dmpnn/results/models/full_dataset_interpretation_seed42/model.pt`.
The final fit's settings and fitted values are in `results/final_model/`.

## SHAP and parent-polymer design

Kernel SHAP uses the 100 weighted k-means centres from the article, stored in
`data/shap_background_centroids.csv`. This fixed background preserves the article's
centre rounding and cluster weights. The workflow recalculates SHAP values for
500 sampled Dataset 1 structures, seed 43, with 500 coalition samples and
`l1_reg=0`. The cached exact GP mean and SHAP additivity are checked.
**Figure 5 displays the top 11 descriptors.**

The PEI 0 record in Dataset 3 defines the parent structure for local SHAP.
Its waterfall uses the same weighted background, `nsamples="auto"` and
`l1_reg=0`. Figure 9 combines the parent structure, a top-20 training beeswarm,
the waterfall and descriptor-direction arrows. Distribution statistics use all
1213 training structures. Atom labels use a bold font and bonds are thickened.
The local contributions and direction statistics for Figure 9 are saved
in `results/design/`.

After the parent SHAP analysis (Figure 9), `dmpnn-map` produces Figure 10 for the same PEI 0 structure
with the final full-data D-MPNN. Myerson values use the full Celsius prediction,
zero for the empty coalition, and summed connected-component predictions for
disconnected coalitions. The calculation uses 8192 paired forward/reverse
permutations, seed 42, retaining the original atom/bond features. Both `*` nodes
are attributed. The atom table is in `results/dmpnn/interpretation/`; the single
map is `results/figures/figure10_dmpnn_parent_myerson.{png,pdf,svg}` (PNG 400 dpi).

## Copolymer datasets

Dataset 2 contains 72 records and source metadata in `data/Dataset_2.csv`.
The final model is evaluated without refitting using:

1. Mole-weighted component Tg predictions.
2. Mole-weighted component descriptor vectors followed by GPR prediction.
3. Descriptor vectors weighted by normalized mole fraction × total component
   volume, where total volume = main_chain_volume + side_chain_volume.

Figure 7 shows Path 3 with blue 95% intervals. Figure 8 shows the two series
defined by source DOI and component pair in `data/dataset2_series.json`, with
blue 95% and translucent red ±1 SD regions.

Dataset 3 contains PEI 0 and 12 copolymers: four series at 10, 20 and 30 mol.%
additive. Figure 12 contains experimental measurements. Figure 13 compares:

- Path 1: measured parent Tg (217.1 °C) × parent mole fraction plus predicted
  additive-homopolymer Tg × additive mole fraction.
- Path 3: final-GPR prediction from total-volume-weighted descriptors for every
  record, including PEI 0.

Reported interval SD is the latent posterior SD from GPflow `predict_f`.
Row-level predictions, R², MAE, signed errors and interval coverage are saved.
Dataset 3 metrics use the 13 records shown in Figure 13. The input table contains
structures, fractions and measured Tg.

Figures 1 (workflow) and 11 (synthesis scheme) are author-prepared illustrations.

## Outputs

- `results/REPORT.html`: scientific results report with figures and tables.
- `results/figures/`: publication figures and previews.
- `results/selection/`: rankings, training IDs, inner and outer predictions.
- `results/homopolymer/`: benchmark checkpoints, DML and final-model global SHAP.
- `results/final_model/`: full-data GPR parameters and fitted values.
- `results/dmpnn/`: graph inputs, split IDs, benchmark/final checkpoints and Myerson values.
- `results/validation/`: Dataset 2 predictions and metrics.
- `results/design/`: PEI 0 SHAP and statistics underlying Figure 9 arrows.
- `results/experimental/`: Dataset 3 predictions and metrics.
- `results/verification.json`: numerical verification record.

Detailed settings are in [METHODS.md](METHODS.md), `config.json`, and the
model-specific settings exported with each checkpoint.
