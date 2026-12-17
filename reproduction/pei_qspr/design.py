"""Local SHAP and descriptor directions for the parent PEI repeating unit."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .common import ROOT,RESULTS,inputs,read,write,load,save,sha,identity,score
from .final_model import load_final,MODEL_PATH
from .fast_mean import CachedGPMean
from .copolymer_data import experimental_data,experimental_components

def descriptor_directions(X,samples,values,parent,local):
    rows=[]
    for feature in X.columns:
        population=X[feature].to_numpy();s=samples[feature].to_numpy();v=values[feature].to_numpy();x0=float(parent[feature])
        rho=float(spearmanr(s,v).statistic) if np.ptp(s)>0 and np.ptp(v)>0 else np.nan
        q1,q3=np.quantile(s,[.25,.75]);lower=s<=q1;upper=(s>=q3)&(s>q1)
        delta=float(v[upper].mean()-v[lower].mean()) if upper.sum()>=5 and lower.sum()>=5 else np.nan
        below=np.where(s<x0)[0];above=np.where(s>x0)[0];equal=np.where(s==x0)[0]
        below=below[np.argsort(abs(s[below]-x0),kind='stable')[:100]];above=above[np.argsort(abs(s[above]-x0),kind='stable')[:100]]
        lower_ref=below if len(below)>=5 else equal;upper_ref=above if len(above)>=5 else equal
        near=float(v[upper_ref].mean()-v[lower_ref].mean()) if len(lower_ref)>=5 and len(upper_ref)>=5 and not np.array_equal(lower_ref,upper_ref) else np.nan
        direction=''
        if np.isfinite(rho) and abs(rho)>=.2 and np.isfinite(delta) and np.sign(delta)==np.sign(rho):
            if not (np.isfinite(near) and abs(near)>.5 and np.sign(near)!=np.sign(rho)):
                if rho>0 and x0<float(population.max()):direction='increase'
                elif rho<0 and x0>float(population.min()):direction='decrease'
        rows.append({'feature':feature,'parent_value':x0,'train_mean':population.mean(),'train_median':np.median(population),'train_std':population.std(ddof=1),
            'train_min':population.min(),'train_Q1':np.quantile(population,.25),'train_Q3':np.quantile(population,.75),'train_max':population.max(),
            'percentile_strict_pct':100*np.mean(population<x0),'equal_value_pct':100*np.mean(population==x0),'train_nonzero_pct':100*np.mean(population!=0),
            'local_SHAP_C':float(local.loc[local.feature.eq(feature),'SHAP_C'].iloc[0]),'mean_abs_training_SHAP_C':abs(v).mean(),'SHAP_Spearman_rho':rho,
            'upper_lower_SHAP_difference_C':delta,'nearby_upper_lower_SHAP_difference_C':near,'direction':direction})
    return pd.DataFrame(rows)

def run():
    bundle=load_final();model=bundle['model'];fs=bundle['features'];X,y=inputs();X=X[fs]
    data,parent_record=experimental_data();comp=experimental_components(data);parent=comp.loc[parent_record.smiles_1,fs]
    out=RESULTS/'design';out.mkdir(parents=True,exist_ok=True)
    identity('design',[MODEL_PATH,ROOT/'data/Dataset_3.csv',RESULTS/'homopolymer/tables/shap_background_centroids.csv',ROOT/'pei_qspr/design.py',ROOT/'pei_qspr/copolymer_data.py'])
    write(out/'parent_descriptors.csv',parent.to_frame('value'),index=True)
    save(out/'parent_structure.json',{'name':parent_record['name'],'SMILES':parent_record.smiles_1,'experimental_Tg_C':float(parent_record.Tg)})
    mean,std=model.predict_with_std(parent.to_numpy()[None,:])
    local_path=out/'local_shap_values.csv'
    if not local_path.exists():
        import shap
        from shap.utils._legacy import DenseData
        bg=read(RESULTS/'homopolymer/tables/shap_background_centroids.csv')
        fast=CachedGPMean(model,X)
        def predict(values):
            values=np.asarray(values,dtype=float)
            return np.concatenate([fast.predict(values[i:i+2048]) for i in range(0,len(values),2048)])
        state=np.random.get_state();np.random.seed(43)
        try:
            explainer=shap.KernelExplainer(predict,DenseData(bg[fs].to_numpy(),fs,None,bg.cluster_weight.to_numpy()))
            values=np.asarray(explainer.shap_values(parent.to_frame().T,nsamples='auto',l1_reg=0.),dtype=float).reshape(-1)
            base=float(np.asarray(explainer.expected_value).reshape(-1)[0])
        finally:np.random.set_state(state)
        write(local_path,pd.DataFrame({'feature':fs,'feature_value':parent.to_numpy(),'SHAP_C':values}))
        save(out/'local_shap_metadata.json',{'expected_value':base,'seed':43,'nsamples':'auto','coalitions_requested':2118,'l1_reg':0.,'model_sha256':sha(MODEL_PATH),'cached_mean_verification':fast.verification})
    local=read(local_path);meta=load(out/'local_shap_metadata.json');base=meta['expected_value']
    assert local.feature.tolist()==fs and meta['model_sha256']==sha(MODEL_PATH)
    np.testing.assert_allclose(base+local.SHAP_C.sum(),mean[0],rtol=1e-7,atol=1e-6)
    save(out/'parent_prediction.json',{'n_train':1213,'predicted_Tg_C':float(mean[0]),'latent_std_C':float(std[0]),'experimental_Tg_C':float(parent_record.Tg),'SHAP_base_C':base,'sum_SHAP_C':float(local.SHAP_C.sum()),'additivity_residual_C':float(mean[0]-base-local.SHAP_C.sum())})
    samples=read(RESULTS/'homopolymer/tables/shap_sample_features.csv');values=read(RESULTS/'homopolymer/tables/shap_values.csv')
    directions=descriptor_directions(X,samples,values,parent,local);write(out/'descriptor_directions.csv',directions)
    save(out/'completion.json',{'status':'complete','model_sha256':sha(MODEL_PATH),'n_train':1213,'n_features':35,'background':'global final-model SHAP background','local_additivity_passed':True})
    print('Parent SHAP and copolymer descriptor directions complete.',flush=True)
