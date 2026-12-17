"""Numerical verification of data lineage, CV scope and all reported results."""
import joblib
import numpy as np
from sklearn.model_selection import KFold,train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .common import ROOT,RESULTS,config,inputs,load,save,read,score,training_order,sha
from .filtering import TrainingDescriptorFilter
from .ranking import METHODS
from .models import AutoGPRRegressor
from .final_model import load_final,MODEL_PATH

def close(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-9)
def run():
    assert load(RESULTS/'dmpnn/verification.json')['status']=='PASS'
    X,y=inputs();cfg=config();selection=RESULTS/'selection';homo=RESULTS/'homopolymer'
    prep=load(RESULTS/'preparation/summary.json');assert prep['dsc_rows']==1213 and prep['emitted_descriptors']==162
    data=read(ROOT/'data/Dataset_1.csv',index_col='source_row_id');assert data.index.equals(X.index)
    np.testing.assert_array_equal(data.Tg_C,y)
    actual=load(selection/'outer_folds.json')
    expected=[{'train':X.index[a].tolist(),'validation':X.index[b].tolist()} for a,b in KFold(5,shuffle=True,random_state=42).split(X)]
    assert actual==expected
    assert sorted(v for f in actual for v in f['validation'])==sorted(X.index.tolist())
    states=0;predictions=0
    def state_check(path,ids):
        nonlocal states
        s=load(path);states+=1
        assert s['fit_source_row_ids']==s['filter_fit_ids']==s['scaler_fit_ids']==ids
        f=TrainingDescriptorFilter(tuple(cfg['preferred_correlation_removals'])).fit(X.loc[ids])
        assert f.selected_features_==s['filter_kept']
        scaler=StandardScaler().fit(f.transform(X.loc[ids]));close(scaler.mean_,s['scaler_mean']);close(scaler.scale_,s['scaler_scale'])
        ridge=Ridge(alpha=s['ridge_alpha'],solver='svd').fit(scaler.transform(f.transform(X.loc[ids])),y.loc[ids])
        close(abs(ridge.coef_),[s['score_vectors']['Ridge'][feature] for feature in f.selected_features_])
        assert s['ridge_alpha']==s['ridge_alpha_grid'][int(np.argmin(s['ridge_alpha_cv_mean_MSE']))]
        for m in METHODS:
            ordered=sorted(f.selected_features_,key=lambda feature:(-s['score_vectors'][m][feature],-s['score_vectors']['PCC'][feature],feature))
            assert ordered==s['rankings'][m] and ordered[:35]==s['selected'][m]
        for j,(a,b) in enumerate(KFold(3,shuffle=False).split(ids)):
            fold=s['ridge_alpha_splits'][j]
            assert fold['train']==np.asarray(ids)[a].tolist() and fold['validation']==np.asarray(ids)[b].tolist()
            assert fold['filter_fit_ids']==fold['train']
        return s
    for context,ids in [(f'outer{i}',f['train']) for i,f in enumerate(actual,1)]+[('full_dataset',X.index.tolist())]:
        folder=selection/'search'/context;splits=load(folder/'splits.json')
        expected_inner=[{'train':np.asarray(ids)[a].tolist(),'validation':np.asarray(ids)[b].tolist()} for a,b in KFold(3,shuffle=True,random_state=42).split(ids)]
        assert splits==expected_inner
        records=[]
        for i,f in enumerate(splits,1):
            state_check(folder/f'ranking_{i}.json',f['train'])
            for m in METHODS:
                for j in range(6):
                    p=read(folder/f'pred_{i}_{m}_{j}.csv');predictions+=1
                    assert p.source_row_id.tolist()==f['validation'];close(p.Tg_true_C,y.loc[f['validation']])
                    records.append({'fold':i,'method':m,'config_id':j,**score(p.Tg_true_C,p.Tg_pred_C)})
        import pandas as pd
        frame=pd.DataFrame(records);summary=read(folder/'summary.csv')
        for _,r in summary.iterrows():
            d=frame[(frame.method==r.method)&(frame.config_id==r.config_id)]
            close([r.mean_R2,r.sd_R2,r.mean_MAE,r.sd_MAE],[d.R2.mean(),d.R2.std(ddof=1),d.MAE_C.mean(),d.MAE_C.std(ddof=1)])
    full=state_check(selection/'rankings/full_dataset.json',X.index.tolist())
    choice=load(selection/'final_choice.json');assert choice['features']==full['selected'][choice['method']]
    from .selection import best
    winner=best(read(selection/'search/full_dataset/summary.csv'))
    assert choice['method']==winner.method and choice['parameters']==cfg['xgb_grid'][int(winner.config_id)]
    close(choice['inner_CV_R2'],winner.mean_R2)
    scores=read(selection/'tables/outer_scores.csv')
    for i,f in enumerate(actual,1):
        s=state_check(selection/f'rankings/outer{i}.json',f['train'])
        for m in METHODS:
            bundle=joblib.load(selection/f'models/outer{i}_{m}.joblib');assert bundle['features']==s['selected'][m] and bundle['source_row_ids']==f['train']
            r=scores[(scores.fold==i)&(scores.method==m)].iloc[0]
            summary=read(selection/f'search/outer{i}/summary.csv')
            tuned=best(summary[summary.method==m])
            assert int(r.config_id)==int(tuned.config_id) and bundle['parameters']==cfg['xgb_grid'][int(tuned.config_id)]
            for part,ids in [('train',f['train']),('validation',f['validation'])]:
                p=read(selection/f'predictions/outer{i}_{m}_{part}.csv');predictions+=1
                assert p.source_row_id.tolist()==ids;close(p.Tg_pred_C,bundle['model'].predict(X.loc[ids,bundle['features']].to_numpy()))
                calculated=score(p.Tg_true_C,p.Tg_pred_C);close([r[part+'_R2'],r[part+'_MAE_C']],[calculated['R2'],calculated['MAE_C']])
    choices=read(selection/'tables/inner_choices.csv');table1=read(selection/'tables/table1.csv')
    for _,r in table1.iterrows():
        if r.method=='Selected_procedure':
            selected_rows=[scores[(scores.fold==c.fold)&(scores.method==c.method)].iloc[0] for _,c in choices.iterrows()]
            d=pd.DataFrame(selected_rows)
        else:d=scores[scores.method==r.method]
        for metric in ['R2','MAE_C']:
            close([r[f'CV_{metric}_mean'],r[f'CV_{metric}_sd']],[d[f'validation_{metric}'].mean(),d[f'validation_{metric}'].std(ddof=1)])
    tr,te=train_test_split(X.index.to_numpy(),test_size=.2,shuffle=True,random_state=42);tr=tr.tolist();te=te.tolist()
    split=load(homo/'data/train_test.json');assert split=={'train':tr,'test':te}
    from .modelling import MODELS
    for name in MODELS:
        for part in ['main','fold1','fold2','fold3','fold4','fold5']:
            bundle=joblib.load(homo/f'models/{name}_{part}.joblib')
            if part=='main':ids=tr;fs=choice['features'];groups=[('train',tr),('test',te)]
            else:
                i=int(part[4:]);f=actual[i-1];ids=f['train'];fs=load(selection/f'rankings/outer{i}.json')['selected'][choice['method']]
                if name=='GPR':ids=training_order(ids,X.index)
                groups=[(part,f['validation'])]
            assert bundle['features']==fs and bundle['source_row_ids']==ids
            for label,rows in groups:
                p=read(homo/f'predictions/{name}_{label}.csv');predictions+=1
                assert p.source_row_id.tolist()==rows;close(p.Tg_true_C,y.loc[rows]);close(p.Tg_pred_C,bundle['model'].predict(X.loc[rows,fs].to_numpy()))
            if name=='GPR':
                from autogpr.data import TabularData
                d=TabularData.from_numpy(X=X.loc[ids,fs].to_numpy(),y=y.loc[ids].to_numpy())
                for scaler in bundle['model'].model_.models[:-1]:d=scaler.predict(d)
                gp=bundle['model'].model_.models[-1].model
                close(gp.data[0],d.X);close(np.asarray(gp.data[1]).reshape(-1),np.asarray(d.y).reshape(-1))
    table3=read(homo/'tables/table3.csv')
    for _,r in table3.iterrows():
        for part in ['train','test']:
            p=read(homo/f'predictions/{r.model}_{part}.csv');s=score(p.Tg_true_C,p.Tg_pred_C)
            close([r[part+'_R2'],r[part+'_MAE_C']],[s['R2'],s['MAE_C']])
        fold_values=[score((p:=read(homo/f'predictions/{r.model}_fold{i}.csv')).Tg_true_C,p.Tg_pred_C) for i in range(1,6)]
        for metric in ['R2','MAE_C']:
            vals=[s[metric] for s in fold_values];close([r[f'CV_{metric}_mean'],r[f'CV_{metric}_sd']],[np.mean(vals),np.std(vals,ddof=1)])
    effects=read(homo/'tables/causal_effects.csv');assert set(effects.feature)==set(choice['features']) and len(effects)==35
    for _,r in effects.iterrows():
        close(r.feature_std,X[r.feature].std(ddof=1));close(r.scaled_effect_dTg_per_1std,r.unit_effect_dTg_per_feature_unit*r.feature_std)
        assert r.n_controls==34 and r.n_samples==1213
    shap=load(homo/'tables/shap_metadata.json');assert shap['features']==choice['features'] and shap['additivity_passed']
    additive=read(homo/'tables/shap_additivity.csv')
    np.testing.assert_allclose(additive.prediction,additive.base_plus_shap_sum,
        atol=shap['additivity_atol'],rtol=shap['additivity_rtol'])
    final_bundle=load_final();final=final_bundle['model'];final_ids=training_order(X.index.tolist(),X.index)
    assert final_bundle['features']==choice['features'] and final_bundle['source_row_ids']==final_ids and len(final_ids)==1213
    from autogpr.data import TabularData
    final_data=TabularData.from_numpy(X=X.loc[final_ids,choice['features']].to_numpy(),y=y.loc[final_ids].to_numpy())
    for scaler in final.model_.models[:-1]:final_data=scaler.predict(final_data)
    gp=final.model_.models[-1].model
    close(gp.data[0],final_data.X);close(np.asarray(gp.data[1]).reshape(-1),np.asarray(final_data.y).reshape(-1))
    fitted=read(RESULTS/'final_model/fitted_predictions.csv');assert fitted.source_row_id.tolist()==final_ids
    close(fitted.Tg_pred_C,final.predict(X.loc[final_ids,choice['features']].to_numpy()))
    assert shap['model_sha256']==sha(MODEL_PATH) and shap['n_training_structures']==1213
    samples=read(homo/'tables/shap_sample_features.csv');close(additive.prediction,final.predict(samples))
    # Validation is checked after the final homopolymer fit and interpretation.
    val=RESULTS/'validation';data=read(ROOT/'data/Dataset_2.csv');assert len(data)==72
    p=read(val/'predictions.csv');np.testing.assert_array_equal(data.source_excel_row,p.source_excel_row);close(data.Tg,p.Tg)
    comp=read(val/'component_descriptors.csv',index_col='SMILES')
    model=final;fs=choice['features']
    a,b=comp.loc[data.smiles_1],comp.loc[data.smiles_2];mol=data[['mol_%_1','mol_%_2']].to_numpy()/100
    component_predictions=model.predict(comp[fs].to_numpy())
    import pandas as pd
    component_predictions=pd.Series(component_predictions,index=comp.index)
    close(p.path1_mean_C,mol[:,0]*component_predictions.loc[data.smiles_1].to_numpy()+mol[:,1]*component_predictions.loc[data.smiles_2].to_numpy())
    volumes=np.column_stack([a.main_chain_volume+a.side_chain_volume,b.main_chain_volume+b.side_chain_volume]);weights=mol*volumes;weights/=weights.sum(axis=1,keepdims=True)
    matrices={'path2':mol[:,:1]*a[fs].to_numpy()+mol[:,1:]*b[fs].to_numpy(),'path3':weights[:,:1]*a[fs].to_numpy()+weights[:,1:]*b[fs].to_numpy()}
    for key,matrix in matrices.items():
        close(read(val/f'{key}_descriptors.csv'),matrix);mean,std=model.predict_with_std(matrix)
        close(p[key+'_mean_C'],mean);close(p[key+'_latent_std_C'],std)
    metrics=read(val/'metrics.csv')
    for _,r in metrics.iterrows():
        s=score(data.Tg,p[r.path+'_mean_C']);close([r.R2,r.MAE_C],[s['R2'],s['MAE_C']])
    # Parent design and the independent experimental composition table.
    from .copolymer_data import experimental_data,experimental_components,experimental_matrices
    exp,parent=experimental_data();comp3=experimental_components(exp)
    a3,b3,mol3,mix3,w3=experimental_matrices(exp,comp3,fs)
    pred3=read(RESULTS/'experimental/predictions.csv')
    assert pred3['name'].tolist()==exp['name'].tolist();close(pred3.Tg,exp.Tg)
    means,stds=final.predict_with_std(mix3);close(pred3.path3_mean_C,means);close(pred3.path3_latent_std_C,stds)
    close(pred3.path1_exp_parent_C,mol3[:,0]*float(parent.Tg)+mol3[:,1]*final.predict(b3[fs].to_numpy()))
    exp_metrics=read(RESULTS/'experimental/metrics.csv')
    for _,r in exp_metrics.iterrows():
        assert r.scope=='all13'
        mask=np.ones(len(exp),dtype=bool)
        col='path1_exp_parent_C' if r.path==1 else 'path3_mean_C'
        close(r.MAE_C,float(np.mean(abs(exp.loc[mask,'Tg'].to_numpy()-pred3.loc[mask,col].to_numpy()))))
        if r.path==3:
            error=abs(exp.loc[mask,'Tg'].to_numpy()-pred3.loc[mask,col].to_numpy());std=pred3.loc[mask,'path3_latent_std_C'].to_numpy()
            close([r.coverage_95_pct,r.coverage_1std_pct],[100*np.mean(error<=1.96*std),100*np.mean(error<=std)])
    local=read(RESULTS/'design/local_shap_values.csv');parent_info=load(RESULTS/'design/parent_prediction.json')
    parent_vector=comp3.loc[parent.smiles_1,fs].to_numpy()[None,:]
    close(parent_info['predicted_Tg_C'],final.predict(parent_vector)[0]);close(parent_info['SHAP_base_C']+local.SHAP_C.sum(),parent_info['predicted_Tg_C'])
    from .design import descriptor_directions
    recalculated=descriptor_directions(X[fs],samples,read(homo/'tables/shap_values.csv'),comp3.loc[parent.smiles_1,fs],local)
    actual_directions=read(RESULTS/'design/descriptor_directions.csv').fillna({'direction':''})
    assert recalculated.direction.tolist()==actual_directions.direction.tolist()
    assert load(RESULTS/'design/completion.json')['model_sha256']==sha(MODEL_PATH)
    manifest=load(RESULTS/'figures/manifest.json');assert 'figure5_shap_top11' in manifest['figures']
    drawing=load(RESULTS/'design/structure_drawing.json');assert drawing['raster_bond_width']==9 and drawing['atom_font_weight']=='bold'
    save(RESULTS/'verification.json',{'status':'PASS','n_dataset1':1213,'n_dataset2':72,'n_dataset3':13,'final_model_training_structures':1213,'n_features':35,'ranking_states_checked':states,
        'prediction_files_checked':predictions,'DMPNN_verification':'PASS','checks':['Source cohorts and target alignment','Nested training-only filters and rankings',
        'Ridge coefficients and alpha selection','Fresh outer XGBoost predictions','All model predictions and Table 3',
        'Actual benchmark and full-data GPR training matrices and targets','DML standardization','Final GPR SHAP additivity','All three Dataset 2 paths',
        'Dataset 3 experimental-parent Path 1 and total-volume Path 3','Local parent SHAP and descriptor directions','Top-11 global SHAP and bold structure drawing']})
    print('Verification PASS.',flush=True)
