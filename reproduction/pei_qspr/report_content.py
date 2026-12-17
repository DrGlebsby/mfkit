"""Scientific results report for the final full-data GPR workflow."""
import webbrowser
from .common import ROOT,RESULTS,read,write,load
from .reporting import STYLE,picture,table_html,format_table1,format_table3

def run(show=True):
    assert load(RESULTS/'verification.json')['status']=='PASS'
    from .graph_outputs import merge_table3
    merge_table3()
    prep=load(RESULTS/'preparation/summary.json');choice=load(RESULTS/'selection/final_choice.json')
    selection_table=read(RESULTS/'selection/tables/table1.csv')
    one=format_table1(selection_table.loc[selection_table.method.ne('Selected_procedure')]);three=format_table3(read(RESULTS/'homopolymer/tables/table3.csv'))
    write(RESULTS/'table1_manuscript.csv',one);write(RESULTS/'table3_manuscript.csv',three)
    text=f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ridge35 full-data GPR results</title><style>{STYLE}</style><h1>Ridge35 QSPR reproduction</h1>'
    text+='<section><h2>Data preparation</h2>'
    text+=f'<p>Calculations start from Dataset 1 containing {prep["dsc_rows"]} valid DSC-measured polyimide structures from Zhang et al., retaining original source-row identifiers and file order. SMILES are checked with RDKit before descriptor generation.</p>'
    text+=f'<p>The included featurizer calculates {prep["emitted_descriptors"]} structural descriptors directly from the polymer SMILES using the specified main-chain, side-chain and fragment definitions. RingCount is the RDKit ring count; NumRotatableBonds is the RDKit count plus one.</p>'
    text+=f'<p>Descriptors with nonzero values in fewer than 3% of structures and constant descriptors are removed. Multicollinearity is reduced by retaining one representative from pairs with absolute Pearson correlation above 0.95, using the defined pair representatives and descriptor order. Full-data filtering leaves {prep["filtered_candidates"]} candidates. During cross-validation, these filtering steps are fitted on the corresponding training partition.</p></section>'
    text+='<section><h2>Descriptor selection</h2><p>Thirty-five features are retained. Five outer folds and three inner folds compare PCC, mutual information, RF importance and Ridge using XGBoost. Filters, scalers, rankings and tuning use the corresponding training rows. Mean and sample SD are reported over outer folds.</p><h3>Table 1</h3>'+table_html(one)
    text+=f'<p>The full-data comparison selects {choice["method"]}. The final ordered list is fitted on all 1213 structures.</p><h3>Table 2</h3>'+table_html(read(RESULTS/'selection/tables/table2_features.csv'))+'</section>'
    text+='<section><h2>QSPR analysis</h2><p>Figure 3 displays the ten largest absolute DML point effects with their signs, scaled per descriptor sample SD and adjusted for the remaining 34 selected descriptors.</p>'+picture('figure3_dml_top10','Figure 3')+'</section>'
    text+='<section><h2>Machine learning</h2><p>Table 3 compares six descriptor-based regressors and a Chemprop D-MPNN baseline on identical train/test and outer five-fold splits. Benchmark models use 970 training and 243 test structures, split seed 42. Descriptor models refit Ridge35 selection within each outer train. D-MPNN uses molecular graphs with both * connection-site nodes retained and no additional molecular descriptors. Its architecture is fixed; three-fold CV within each training partition determines the number of epochs.</p><h3>Table 3</h3>'+table_html(three)
    text+=picture('figure4_gpr_train_test','Figure 4: benchmark GPR train/test')
    text+='<h3>Final full-data GPR</h3><p>After model comparison, the GPR procedure is fitted to all 1213 Dataset 1 structures using the final Ridge35 list and a seed-42 source-ID permutation. The fitted model uses StandardScaler and a Matérn 1/2 kernel. All subsequent SHAP and copolymer calculations use this final model.</p>'
    text+='<p><a href="homopolymer/models/GPR_final.joblib">Final GPR checkpoint</a> · <a href="final_model/settings.json">Final fitted settings</a> · <a href="final_model/fitted_predictions.csv">Fitted values</a></p>'
    text+='<h3>Final full-data D-MPNN</h3><p>After benchmark evaluation, the fixed D-MPNN is trained on all 1213 Dataset 1 structures for 187 epochs, using the epoch count selected within the benchmark training set. This final model is used for the parent-polymer atom map.</p><p><a href="dmpnn/results/models/full_dataset_interpretation_seed42/model.pt">Final D-MPNN checkpoint</a></p></section>'
    text+='<section><h2>SHAP analysis of the final GPR</h2><p>Kernel SHAP uses 100 weighted k-means centres and 500 sampled training structures, seed 43, 500 coalition samples and l1_reg=0. Figure 5 shows the 11 descriptors with the largest mean absolute SHAP values. Mean predictions and SHAP additivity are numerically checked.</p>'
    text+=picture('figure5_shap_top11','Figure 5: top 11 descriptors')+'</section>'
    text+='<section><h2>Copolymer Dataset 2</h2><p>Dataset 2 contains 72 composition–Tg records. Path 1 averages component Tg predictions by mole fraction; Path 2 predicts from mole-weighted descriptor vectors; Path 3 uses normalized mole fraction × total component volume, with total volume = main_chain_volume + side_chain_volume.</p>'
    text+=table_html(read(RESULTS/'validation/metrics.csv').drop(columns=['coverage_1std_pct'],errors='ignore'))+picture('figure2_combined_distributions','Figure 2: target distributions')+picture('figure6_aggregation_comparison','Figure 6: aggregation performance')+picture('figure7_dataset2_total_volume','Figure 7')
    text+='<p>The two Figure 8 series are selected by source DOI and component pair.</p>'
    text+=table_html(read(RESULTS/'validation/series_metrics.csv').drop(columns=['coverage_1std_pct'],errors='ignore'))+picture('figure8_dataset2_series','Figure 8')+'</section>'
    parent=load(RESULTS/'design/parent_prediction.json')
    text+='<section><h2>Parent-polymer analysis</h2><p>The PEI 0 record in Dataset 3 defines the parent structure. Its descriptors are calculated with the same featurizer. The local waterfall uses the global weighted background, seed 43, nsamples=auto and l1_reg=0.</p>'
    text+=f'<p>Measured parent Tg: {parent["experimental_Tg_C"]:.1f} °C. Final-model prediction: {parent["predicted_Tg_C"]:.3f} °C.</p>'
    text+=picture('figure9_parent_design','Figure 9: top-20 beeswarm, parent structure, local waterfall and directions')
    graph=load(RESULTS/'dmpnn/interpretation/summary.json')
    text+='<h3>D-MPNN interpretation of the parent polymer</h3>'
    text+=f'<p>The final D-MPNN predicts a Tg of {graph["predicted_Tg_C"]:.3f} °C for the same PEI 0 structure. Myerson values explain the full Celsius prediction using the graph-restricted game: a disconnected coalition receives the sum of predictions of its connected components and the empty coalition has value zero. Atom contributions are estimated using 8192 paired forward/reverse permutations with seed 42. The two * nodes are retained and attributed.</p>'
    text+=picture('figure10_dmpnn_parent_myerson','Figure 10: D-MPNN parent-polymer full-prediction Myerson atom map')
    text+='</section>'
    text+='<section><h2>Experimental Dataset 3</h2><p>Dataset 3 contains PEI 0 and 12 copolymer records: four series at 10, 20 and 30 mol.% additive. Figure 12 displays the measured DSC Tg values.</p>'+picture('figure12_experimental_tg','Figure 12')
    text+='<p>Path 1 uses the measured parent Tg (217.1 °C) and model-predicted additive-homopolymer Tg, weighted by mole fractions. Path 3 applies the final GPR to total-volume-weighted descriptor vectors for every record, including PEI 0.</p>'
    text+=picture('figure13_experimental_validation','Figure 13')+'</section>'
    text+='<section><h2>Reproduction files</h2><p>Numerical verification: PASS.</p><p><a href="homopolymer/models/GPR_final.joblib">Final GPR1213</a> · <a href="final_model/settings.json">Fitted settings</a> · <a href="table1_manuscript.csv">Table 1</a> · <a href="selection/tables/table2_features.csv">Table 2</a> · <a href="table3_manuscript.csv">Table 3</a> · <a href="validation/predictions.csv">Dataset 2 predictions</a> · <a href="experimental/predictions.csv">Dataset 3 predictions</a> · <a href="verification.json">Verification</a></p></section></html>'
    path=RESULTS/'REPORT.html';path.write_text(text,encoding='utf-8')
    if show:webbrowser.open(path.resolve().as_uri())
    print('Results report:',path,flush=True)
