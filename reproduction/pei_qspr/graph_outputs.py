"""Merge the graph baseline into the manuscript table without loading a GNN."""
import shutil
import numpy as np
import pandas as pd
from .common import RESULTS,FIGURES,load,read,write,save,score

def merge_table3():
    graph=RESULTS/'dmpnn'
    homo=RESULTS/'homopolymer'
    row=dict(model='D-MPNN',n_features=np.nan,n_train=970,n_test=243)
    folds=[]
    for part in ['train','test']:
        source=graph/f'results/models/baseline_main_seed42/predictions_{part}.csv'
        d=read(source);row.update({part+'_'+k:v for k,v in score(d.Tg_true_C,d.Tg_pred_C).items()})
        shutil.copy2(source,homo/f'predictions/D-MPNN_{part}.csv')
    for i in range(1,6):
        source=graph/f'results/models/baseline_outer{i}_seed42/predictions_validation.csv'
        d=read(source);folds.append(dict(model='D-MPNN',fold=i,**score(d.Tg_true_C,d.Tg_pred_C)))
        shutil.copy2(source,homo/f'predictions/D-MPNN_fold{i}.csv')
    for metric in ['R2','MAE_C']:
        values=[f[metric] for f in folds]
        row[f'CV_{metric}_mean']=float(np.mean(values))
        row[f'CV_{metric}_sd']=float(np.std(values,ddof=1))
    target=homo/'tables/table3.csv'
    base=read(target);base=base.loc[base.model.ne('D-MPNN')]
    write(target,pd.concat([base,pd.DataFrame([row])],ignore_index=True))
    target=homo/'tables/model_cv_folds.csv'
    base=read(target);base=base.loc[base.model.ne('D-MPNN')]
    write(target,pd.concat([base,pd.DataFrame(folds)],ignore_index=True))
    write(graph/'metrics.csv',pd.DataFrame([row]))
    write(graph/'cv_folds.csv',pd.DataFrame(folds))
    return row

def register_figure():
    manifest_path = FIGURES/'manifest.json'
    # On a fresh run, the later figures stage creates the manifest.
    if not manifest_path.exists():
        return
    manifest=load(manifest_path)
    manifest['figures']=sorted(set(manifest['figures'])|{'figure10_dmpnn_parent_myerson'})
    manifest.setdefault('per_figure_png_dpi',{})['figure10_dmpnn_parent_myerson']=400
    save(manifest_path,manifest)
