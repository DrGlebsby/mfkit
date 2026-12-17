"""Fit the selected GPR procedure to all Dataset 1 structures."""
import joblib
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,inputs,load,save,write,score,training_order,identity,sha
from .models import AutoGPRRegressor

MODEL_PATH=RESULTS/'homopolymer/models/GPR_final.joblib'

def run():
    X,y=inputs();choice=load(RESULTS/'selection/final_choice.json');fs=choice['features']
    ids=training_order(X.index.tolist(),X.index)
    assert len(ids)==1213 and len(fs)==35
    out=RESULTS/'final_model'
    identity('final_model',[RESULTS/'preparation/descriptors.csv',RESULTS/'preparation/target.csv',RESULTS/'selection/final_choice.json',ROOT/'pei_qspr/final_model.py',ROOT/'pei_qspr/models.py'])
    if MODEL_PATH.exists():
        bundle=joblib.load(MODEL_PATH)
        assert bundle['features']==fs and bundle['source_row_ids']==ids
        model=bundle['model']
    else:
        model=AutoGPRRegressor(seed=42,jobs=4).fit(X.loc[ids,fs],y.loc[ids])
        bundle={'model':model,'features':fs,'source_row_ids':ids,'selection_method':choice['method'],'role':'final_full_dataset1'}
        MODEL_PATH.parent.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,MODEL_PATH)
    mean,std=model.predict_with_std(X.loc[ids,fs].to_numpy())
    write(out/'fitted_predictions.csv',pd.DataFrame({'source_row_id':ids,'Tg_true_C':y.loc[ids].to_numpy(),'Tg_pred_C':mean,'latent_std_C':std}))
    save(out/'settings.json',model.describe())
    save(out/'completion.json',{'status':'complete','role':'final_full_dataset1','n_train':1213,'n_features':35,'model_sha256':sha(MODEL_PATH),'training_order_seed':42})
    print('Final GPR fitted on 1213 structures.',flush=True)

def load_final():
    bundle=joblib.load(MODEL_PATH)
    assert len(bundle['source_row_ids'])==1213 and len(bundle['features'])==35
    return bundle
