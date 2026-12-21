# Methods for the Ridge35 reproduction

## Source data and structural descriptors

Dataset 1 contains 1213 valid polyimide structures with DSC-measured Tg,
filtered from the dataset of Zhang et al. Original source-row identifiers
and row order are retained. The reproduction starts directly from this CSV.
The installed MFKit library calculates 162 structural descriptors from SMILES.
Geometry generation uses its fixed seed. RingCount is calculated with RDKit;
NumRotatableBonds is the RDKit count plus one.

Columns with nonzero values in fewer than 3% of training structures, constants
and correlated pairs with absolute Pearson r > 0.95 are filtered. Configured
pair representatives are applied when the threshold is exceeded; remaining
ties retain the earlier descriptor in the schema. The full-data pool contains
56 candidates. Source: https://doi.org/10.1021/acs.jpcb.4c00756.

## Feature-selection comparison and Table 2

PCC ranks absolute descriptor–Tg Pearson correlations. Mutual information uses
mutual_info_regression with random_state=42. RF importance uses 100 trees and
random_state=42. Ridge ranks absolute coefficients for standardized descriptors.
Ridge alpha is selected by three-fold MSE CV over 61 log-spaced values from
1e-4 to 1e6 using the SVD solver, refitting filtering and scaling in each fold.
Exact ranking ties use absolute PCC and descriptor name. Each method retains 35.

Five outer KFold splits (shuffle=True, random_state=42) assess the procedures
with XGBoost. Within each outer train, three shuffled inner folds (seed 42)
compare methods and settings. XGBoost uses learning_rate=0.03, subsample=0.8,
colsample_bytree=0.8, reg_alpha=0, reg_lambda=1 and seed 42; max_depth is 3, 4 or
5, and n_estimators is 300 or 500. Mean inner R² is maximized; MAE and fixed
method/configuration order resolve exact ties. Filtering, scaling and ranking
are fitted to the corresponding train. Outer predictions follow refitting on
the complete outer train. Mean and sample SD are reported across five folds;
train/validation columns of Table 1 refer to outer fold 1.

The inner comparison is repeated on all 1213 structures. The selected method
is refitted to obtain the final ordered 35-feature list for Table 2.

## QSPR analysis

For each selected descriptor, LinearDML estimates a constant treatment effect,
with the other 34 descriptors as controls. Median imputation is fitted to the
analysis population. Nuisance models are random forests with 500 trees,
min_samples_leaf=5 and seed 42. Five-fold cross-fitting is used. Unit effects
are multiplied by descriptor sample SD (ddof=1). Figure 3 shows the ten largest
absolute scaled point effects, retaining their signs.

## Machine-learning comparison and final fit

Table 3 compares Lasso, KNN, SVR, MLP, XGBoost, AutoGPR and Chemprop D-MPNN. The main benchmark
split is train_test_split(test_size=0.2, shuffle=True, random_state=42), giving
970/243 structures. These models use the final full-data feature list.
Baseline tuning uses three-fold training-only MAE CV, except the fixed XGBoost
baseline (depth 4, 500 trees). Scaling is fitted within baseline pipelines;
MLP also uses training-fitted target scaling and early stopping. Grids and
selected parameters are exported with model checkpoints.

For the outer five-fold model comparison, Ridge selection is refitted within
each external train and retains 35 descriptors. Predictor settings are selected
within that train. AutoGPR uses GPRSelectionConfig.get_faster_config, seed 42,
four processes, unscaled/standardized candidates and up to two summed kernels.
Its internal CV uses five contiguous blocks. External training IDs follow a
seed-42 permutation of all source IDs restricted to that train; the benchmark
970-row model retains the original train_test_split order.

After the comparison, the selected GPR procedure is fitted to **all 1213
Dataset 1 structures**, with the final Ridge35 list. Full-data training IDs
follow the seed-42 source permutation. The scaler and GPR parameters are fitted
on all training rows. The final model uses StandardScaler and a Matérn 1/2
kernel. Its settings, ordered IDs and fitted values are exported in
results/final_model; the portable model is GPR_final.joblib. GPR_main.joblib
remains the benchmark checkpoint for Table 3 and Figure 4. All later analyses
use GPR_final.joblib.

Chemprop 2.2.1 D-MPNN uses the identical main and outer five-fold splits. Both
connection-site dummy atoms are retained in each SMILES. Standard v1 atom
features (133 components) and bond features (14 components) are used, with no
additional molecular descriptors. The fixed BondMessagePassing architecture
uses depth 3, hidden size 300, ReLU, mean aggregation, no batch normalization,
and a regression readout with one hidden layer of width 300 and no dropout.
Training uses Adam, MSE, batch size 64, seed 42, and training-only target mean
and population SD. The learning rate warms from 0.0001 to 0.001 over two epochs
and decays exponentially toward 0.0001 over a fixed 200-epoch schedule.
Three shuffled inner folds (seed 42) within each training partition determine
the epoch count: each fit retains its lowest-validation-MSE epoch, with patience
30, and the rounded median of these three epochs is used for refitting the
complete corresponding train. Test and outer validation rows do not determine
the stopping epoch. The architecture is not searched. For interpretation, the
same architecture is trained on all 1213 structures for 187 epochs, as selected
within the main benchmark train. Benchmark fits use two CPU threads per fit.
The final interpretation fit uses one CPU thread. Implementations:
https://doi.org/10.1021/acs.jcim.5c02332.

## Global and local SHAP

Kernel SHAP explains the full-data final GPR. The background comprises 100
weighted centres from shap.kmeans on the Dataset 1 descriptor population.
The centre coordinates and cluster weights used in the article are supplied in
`data/shap_background_centroids.csv` and used for both SHAP calculations.
Five hundred structures are sampled with seed 43; 500 coalition samples and
l1_reg=0 are used per global explanation. A cached exact posterior-mean solve
is checked against the original predictor. SHAP additivity is verified.
Figure 5 displays the **11 descriptors with the largest mean absolute SHAP**.

The PEI 0 record of Dataset 3 defines the parent homopolymer. Its local SHAP
uses the same weighted background, seed 43, nsamples=auto and l1_reg=0. The
waterfall displays nine individual contributions and the sum of the other 26.
Figure 9 combines the structure, top-20 training beeswarm and local waterfall.
Structure drawing uses bold DejaVu Sans atom labels and thickened bonds.

Descriptor-direction statistics are calculated from SHAP dependence and the
parent's position in all 1213 training values. Arrows require |Spearman rho| ≥
0.2 and matching upper/lower-group SHAP contrast; groups contain at least five
points. For sparse descriptors, absence and presence are compared. Nearest
groups contain up to 100 observations on each side of the parent value. An
opposite nearby contrast exceeding 0.5 °C blocks an arrow. Directions respect
the observed descriptor range. All 35 statistics and local contributions are
saved to reproduce the Figure 9 arrows.

## D-MPNN interpretation of the parent polymer

After the GPR parent-polymer SHAP analysis (Figure 9), the full-data D-MPNN is interpreted in Figure 10
for the same PEI 0 repeat unit, retaining its two `*` nodes. Myerson atom values
decompose the full prediction in °C. For a disconnected coalition, its value is
the sum of model predictions of its connected components; the empty coalition
has value zero. Subgraphs retain the original graph features. Monte Carlo
estimation uses 8192 full permutations with reverse pairs and seed 42, with
batched component inference through the `myerson` package (1.0.1). No residual
redistribution or attribution normalization is applied. The sum of atom values
is checked against the parent prediction. The full-prediction map is saved in
PNG, PDF and SVG. Method: https://doi.org/10.1039/D5DD00577A.

## Dataset 2 and aggregation paths

Dataset 2 contains 72 composition–Tg records with source metadata. Component
structures are featurized with the same schema. For mole fractions m_i,
component vectors x_i and final fitted GPR f:

1. Tg_hat = sum_i m_i f(x_i).
2. Tg_hat = f(sum_i m_i x_i).
3. V_i = main_chain_volume_i + side_chain_volume_i;
   alpha_i = m_i V_i / sum_j m_j V_j;
   Tg_hat = f(sum_i alpha_i x_i).

Fractions must be finite, nonnegative and sum to one. R², MAE, signed errors,
posterior SD and interval coverage are saved. Figure 7 shows blue 95% intervals.
The two Figure 8 series are selected by source DOI and component SMILES pair;
each has ten recorded points. Figure 8 shows blue 95% and translucent red ±1 SD
regions, with 20% extra vertical range.

## Experimental Dataset 3

Dataset 3 contains PEI 0 and 12 coPEI records: P, B, D and F series at 10, 20
and 30 mol.% additive. Figure 12 displays measured DSC Tg and composition.
Figure 13 evaluates the same final GPR by two paths:

- Path 1: Tg_hat = m_parent × measured Tg(PEI 0) + m_additive × f(x_additive),
  with measured Tg(PEI 0) = 217.1 °C.
- Path 3: f of the total-volume-weighted component descriptor vector for all
  thirteen records, including the parent homopolymer.

Metrics use the 13 records shown in Figure 13.
Figure 13 shows sample labels, series colours, blue 95% and translucent red
±1 SD bars. Standard deviation is the latent posterior SD from GPflow predict_f,
without added observation noise. Coverage is the observed fraction within
the corresponding mean ± SD multiplier. Plot bounds include displayed bars.

## Reproduction records

Source hashes, descriptor schema, seeds, ordered training IDs, selected
features, fitted parameters and dependency versions are recorded. Tables are
computed from saved row-level predictions. Checkpoints resume matching stages;
the full workflow runs from the three supplied CSV datasets.
