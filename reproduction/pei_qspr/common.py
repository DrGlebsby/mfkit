"""Paths, exact CSV reading, identities and metrics."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_absolute_error

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
FIGURES=RESULTS/'figures'
def read(path,**kw):return pd.read_csv(path,float_precision='round_trip',**kw)
def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
    temp.replace(path)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,frame,index=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.csv.tmp');frame.to_csv(temp,index=index,encoding='utf-8-sig')
    try:temp.replace(path)
    except PermissionError:temp.replace(path.with_name(path.stem+'_updated.csv'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def config():return load(ROOT/'config.json')
def score(y,p):
    if not np.isfinite(p).all():raise ValueError('Nonfinite predictions')
    return {'R2':float(r2_score(y,p)),'MAE_C':float(mean_absolute_error(y,p))}
def training_order(ids,all_ids):
    allowed=set(ids)
    return [int(i) for i in np.random.RandomState(42).permutation(all_ids) if i in allowed]
def inputs():
    X=read(RESULTS/'preparation/descriptors.csv',index_col='source_row_id')
    y=read(RESULTS/'preparation/target.csv',index_col='source_row_id').iloc[:,0]
    assert X.index.equals(y.index) and X.shape==(1213,162)
    return X,y
def identity(stage, paths, *, package_files=None):
    stamp=RESULTS/stage/'identity.json'
    data={'configuration':config(),'inputs':{str(Path(p).relative_to(ROOT)):sha(p) for p in paths},
          'common_code_sha256':sha(Path(__file__)),
          'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','rdkit','xgboost','autogpr','gpflow','tensorflow','shap','econml']}}
    if package_files:
        data['installed_sources'] = {name: sha(path) for name, path in package_files.items()}
    if stamp.exists() and load(stamp)!=data:raise ValueError(f'Inputs or code changed for {stage}; choose a fresh results directory or restore the original files.')
    save(stamp,data)
    return data
