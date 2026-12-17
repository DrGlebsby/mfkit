"""Train/test models and five-fold model comparison with fold-local selection."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','4')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .common import ROOT,RESULTS,config,inputs,identity,training_order,read,write,load,save,score
from .models import AutoGPRRegressor,fit_baseline

MODELS=('Lasso','KNN','SVR','MLP','XGBoost','GPR')
def run_one(name,part):
    cfg=config();cfg.update(xgb_estimators=500,smoke=False)
    X,y=inputs();selection=RESULTS/'selection';choice=load(selection/'final_choice.json')
    identity('homopolymer',[RESULTS/'preparation/descriptors.csv',RESULTS/'preparation/target.csv',
        selection/'final_choice.json',ROOT/'pei_qspr/modelling.py',ROOT/'pei_qspr/models.py'])
    method=choice['method'];out=RESULTS/'homopolymer'
    for folder in ['models','tuning','predictions','tables','data']:(out/folder).mkdir(parents=True,exist_ok=True)
    tr,te=train_test_split(X.index.to_numpy(),test_size=.2,shuffle=True,random_state=42)
    tr=tr.tolist();te=te.tolist();folds=load(selection/'outer_folds.json')
    save(out/'data/train_test.json',{'train':tr,'test':te});save(out/'data/folds.json',folds)
    if part=='main':ids=tr;fs=choice['features'];parts=[('train',tr),('test',te)]
    else:
        i=int(part.removeprefix('fold'));fold=folds[i-1];ids=fold['train']
        fs=load(selection/f'rankings/outer{i}.json')['selected'][method]
        parts=[(part,fold['validation'])]
        if name=='GPR':ids=training_order(ids,X.index)
    assert len(fs)==35 and len(ids) in [970,971]
    path=out/f'models/{name}_{part}.joblib';stamp=out/f'tuning/{name}_{part}.json'
    if path.exists():
        bundle=joblib.load(path);assert bundle['features']==fs and bundle['source_row_ids']==ids
        model=bundle['model'];print(f'Resuming {name} {part}.',flush=True)
    else:
        print(f'Training {name} {part}: {len(ids)} structures, {len(fs)} descriptors.',flush=True)
        if name=='GPR':model=AutoGPRRegressor(seed=42,jobs=4).fit(X.loc[ids,fs],y.loc[ids]);info=model.describe()
        else:model,info=fit_baseline(name,X.loc[ids,fs],y.loc[ids],cfg)
        bundle={'model':model,'features':fs,'source_row_ids':ids,'selection_method':method}
        joblib.dump(bundle,path);save(stamp,info)
    for label,rows in parts:
        mean=np.asarray(model.predict(X.loc[rows,fs].to_numpy()),dtype=float)
        frame=pd.DataFrame({'source_row_id':rows,'Tg_true_C':y.loc[rows].to_numpy(),'Tg_pred_C':mean})
        if name=='GPR' and part=='main':
            check,std=model.predict_with_std(X.loc[rows,fs].to_numpy())
            np.testing.assert_allclose(mean,check,atol=1e-7,rtol=1e-9)
            frame['latent_std_C']=std
        write(out/f'predictions/{name}_{label}.csv',frame)
        print(f'{name} {label}: '+str(score(y.loc[rows],mean)),flush=True)
    save(out/f'tuning/{name}_{part}_complete.json',{'status':'complete','model':name,'partition':part})

def summarize():
    out=RESULTS/'homopolymer';rows=[];fold_rows=[]
    for name in MODELS:
        row={'model':name,'n_features':35,'n_train':970,'n_test':243}
        for part in ['train','test']:
            d=read(out/f'predictions/{name}_{part}.csv')
            row.update({part+'_'+k:v for k,v in score(d.Tg_true_C,d.Tg_pred_C).items()})
        values=[]
        for i in range(1,6):
            d=read(out/f'predictions/{name}_fold{i}.csv');s=score(d.Tg_true_C,d.Tg_pred_C)
            values.append(s);fold_rows.append({'model':name,'fold':i,**s})
        for metric in ['R2','MAE_C']:
            vals=[s[metric] for s in values];row[f'CV_{metric}_mean']=np.mean(vals);row[f'CV_{metric}_sd']=np.std(vals,ddof=1)
        rows.append(row)
    write(out/'tables/table3.csv',pd.DataFrame(rows));write(out/'tables/model_cv_folds.csv',pd.DataFrame(fold_rows))
    save(out/'completion.json',{'status':'complete','n_train':970,'n_test':243,'cv_folds':5,'CV_selection':'refit chosen selector in each external training fold'})
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
