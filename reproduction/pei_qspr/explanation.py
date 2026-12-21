"""DML descriptor effects and SHAP explanations for the final GPR."""
import joblib
from .common import ROOT,RESULTS,config,inputs,load,save,read,sha,identity
from .interpretation import run_causal,run_shap
from .fast_mean import CachedGPMean
from .final_model import load_final,MODEL_PATH
import numpy as np

def run_dml():
    X,y=inputs();choice=load(RESULTS/'selection/final_choice.json');out=RESULTS/'homopolymer'
    if not (out/'tables/causal_metadata.json').exists():run_causal(X[choice['features']],y,out,config())
    print('DML point-effect analysis complete.',flush=True)
def run_explanation():
    X,y=inputs();out=RESULTS/'homopolymer'
    bundle=load_final();X=X[bundle['features']]
    background_path = ROOT/'data/shap_background_centroids.csv'
    identity('interpretation',[MODEL_PATH,RESULTS/'preparation/descriptors.csv',ROOT/'pei_qspr/explanation.py',ROOT/'pei_qspr/interpretation.py',ROOT/'pei_qspr/fast_mean.py',background_path])
    if not (out/'tables/shap_metadata.json').exists():
        fast=CachedGPMean(bundle['model'],X)
        save(out/'tables/shap_prediction_verification.json',fast.verification)
        run_shap(fast,X,X,out,config(),background_centroids=read(background_path))
    meta=load(out/'tables/shap_metadata.json')
    assert meta['features']==bundle['features'] and meta['n_explanation_population']==1213
    samples=read(out/'tables/shap_sample_features.csv');add=read(out/'tables/shap_additivity.csv')
    np.testing.assert_allclose(bundle['model'].predict(samples),add.prediction,rtol=1e-8,atol=1e-7)
    np.testing.assert_allclose(add.prediction,add.base_plus_shap_sum,rtol=1e-7,atol=1e-6)
    meta.update(model_sha256=sha(MODEL_PATH),n_training_structures=1213)
    save(out/'tables/shap_metadata.json',meta)
    print('Final-model SHAP analysis complete.',flush=True)
