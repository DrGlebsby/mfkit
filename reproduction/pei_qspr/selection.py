"""Nested five-fold XGBoost comparison of four top-35 ranking methods."""
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from .common import ROOT,RESULTS,config,inputs,load,save,write,read,score,identity
from .ranking import METHODS,fit_rankings

def model_for(params,cfg):
    return XGBRegressor(**params,learning_rate=.03,subsample=.8,colsample_bytree=.8,
        reg_alpha=0.,reg_lambda=1.,objective='reg:squarederror',random_state=cfg['seed'],n_jobs=cfg['jobs'])
def best(table):return table.sort_values(['mean_R2','mean_MAE','method_order','config_id'],ascending=[False,True,True,True],kind='stable').iloc[0]
def rank(X,y,path,cfg):
    if path.exists():
        state=load(path);assert state['fit_source_row_ids']==X.index.tolist()
    else:
        state=fit_rankings(X,y,cfg,cfg['preferred_correlation_removals'])
        state['selected']={m:state['rankings'][m][:cfg['top_k']] for m in METHODS}
        assert all(len(v)==cfg['top_k'] for v in state['selected'].values())
        save(path,state)
    return state
def search(X,y,folder,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return read(folder/'summary.csv')
    folds=[{'train':X.index[a].tolist(),'validation':X.index[b].tolist()} for a,b in KFold(3,shuffle=True,random_state=42).split(X)]
    save(folder/'splits.json',folds);rows=[]
    for i,fold in enumerate(folds,1):
        tr,va=fold['train'],fold['validation'];state=rank(X.loc[tr],y.loc[tr],folder/f'ranking_{i}.json',cfg)
        for m in METHODS:
            fs=state['selected'][m]
            for j,params in enumerate(cfg['xgb_grid']):
                path=folder/f'pred_{i}_{m}_{j}.csv'
                if path.exists():p=read(path)
                else:
                    model=model_for(params,cfg).fit(X.loc[tr,fs].to_numpy(),y.loc[tr].to_numpy())
                    p=pd.DataFrame({'source_row_id':va,'Tg_true_C':y.loc[va].to_numpy(),'Tg_pred_C':np.asarray(model.predict(X.loc[va,fs].to_numpy()),dtype=float)})
                    write(path,p)
                assert p.source_row_id.tolist()==va
                rows.append({'fold':i,'method':m,'config_id':j,**score(p.Tg_true_C,p.Tg_pred_C)})
        print(f'Selection {folder.name}: inner fold {i}/3 complete.',flush=True)
    frame=pd.DataFrame(rows);write(folder/'fold_scores.csv',frame);summary=[]
    for order,m in enumerate(METHODS):
        for j,params in enumerate(cfg['xgb_grid']):
            d=frame[(frame.method==m)&(frame.config_id==j)]
            summary.append({'method':m,'method_order':order,'config_id':j,**params,
                'mean_R2':d.R2.mean(),'sd_R2':d.R2.std(ddof=1),'mean_MAE':d.MAE_C.mean(),'sd_MAE':d.MAE_C.std(ddof=1)})
    table=pd.DataFrame(summary);write(folder/'summary.csv',table);save(folder/'complete.json',{'status':'complete','ids':X.index.tolist()})
    return table

def run():
    cfg=config();X,y=inputs();out=RESULTS/'selection'
    for name in ['search','rankings','models','predictions','tables']:(out/name).mkdir(parents=True,exist_ok=True)
    identity('selection',[RESULTS/'preparation/descriptors.csv',RESULTS/'preparation/target.csv',
        ROOT/'pei_qspr/selection.py',ROOT/'pei_qspr/ranking.py',ROOT/'pei_qspr/filtering.py'])
    folds=[{'train':X.index[a].tolist(),'validation':X.index[b].tolist()} for a,b in KFold(5,shuffle=True,random_state=42).split(X)]
    save(out/'outer_folds.json',folds);records=[];choices=[]
    for i,f in enumerate(folds,1):
        tr,va=f['train'],f['validation'];table=search(X.loc[tr],y.loc[tr],out/f'search/outer{i}',cfg)
        winner=best(table);choices.append({'fold':i,'method':winner.method,'config_id':int(winner.config_id)})
        state=rank(X.loc[tr],y.loc[tr],out/f'rankings/outer{i}.json',cfg)
        for m in METHODS:
            b=best(table[table.method==m]);params=cfg['xgb_grid'][int(b.config_id)];fs=state['selected'][m]
            path=out/f'models/outer{i}_{m}.joblib'
            if path.exists():bundle=joblib.load(path)
            else:
                model=model_for(params,cfg).fit(X.loc[tr,fs].to_numpy(),y.loc[tr].to_numpy())
                bundle={'model':model,'features':fs,'source_row_ids':tr,'parameters':params};joblib.dump(bundle,path)
            assert bundle['features']==fs and bundle['source_row_ids']==tr
            row={'fold':i,'method':m,'n_train':len(tr),'n_validation':len(va),'config_id':int(b.config_id)}
            for part,ids in [('train',tr),('validation',va)]:
                pred=np.asarray(bundle['model'].predict(X.loc[ids,fs].to_numpy()),dtype=float)
                write(out/f'predictions/outer{i}_{m}_{part}.csv',pd.DataFrame({'source_row_id':ids,'Tg_true_C':y.loc[ids].to_numpy(),'Tg_pred_C':pred}))
                row.update({part+'_'+key:value for key,value in score(y.loc[ids],pred).items()})
            records.append(row)
        write(out/'tables/outer_scores.csv',pd.DataFrame(records));write(out/'tables/inner_choices.csv',pd.DataFrame(choices))
        print(f'Outer fold {i}/5: selected {winner.method}.',flush=True)
    full=search(X,y,out/'search/full_dataset',cfg);winner=best(full)
    state=rank(X,y,out/'rankings/full_dataset.json',cfg);selected=state['selected'][winner.method]
    save(out/'final_choice.json',{'method':winner.method,'k':35,'features':selected,'n_selection':1213,
        'inner_CV_R2':winner.mean_R2,'inner_CV_MAE_C':winner.mean_MAE,'parameters':cfg['xgb_grid'][int(winner.config_id)]})
    write(out/'tables/full_data_top35.csv',pd.DataFrame(state['selected']))
    write(out/'tables/table2_features.csv',pd.DataFrame({'rank':range(1,36),'feature':selected}))
    frame=pd.DataFrame(records);rows=[]
    for m in [*METHODS,'Selected_procedure']:
        d=frame[frame.method==m] if m!='Selected_procedure' else pd.DataFrame([next(r for r in records if r['fold']==c['fold'] and r['method']==c['method']) for c in choices])
        first=d.iloc[0];row={'method':m,'n_features':35,'inner_selection_count':sum(c['method']==m for c in choices) if m!='Selected_procedure' else 5,
            'train_R2':first.train_R2,'train_MAE_C':first.train_MAE_C,'validation_R2':first.validation_R2,'validation_MAE_C':first.validation_MAE_C}
        for metric in ['R2','MAE_C']:
            row[f'CV_{metric}_mean']=d['validation_'+metric].mean();row[f'CV_{metric}_sd']=d['validation_'+metric].std(ddof=1)
        rows.append(row)
    write(out/'tables/table1.csv',pd.DataFrame(rows))
    save(out/'completion.json',{'status':'complete','final_method':winner.method,'k':35})
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print(f'Final full-data selection: {winner.method}, 35 features.',flush=True)
