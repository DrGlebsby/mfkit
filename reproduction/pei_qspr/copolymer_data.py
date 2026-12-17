"""Input and descriptor caching for the experimental copolymer dataset."""
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,read,write,load,save,sha
from .featurizer import DESCRIPTORS,featurize
from .aggregation import aggregate_descriptors

def experimental_data():
    data=read(ROOT/'data/Dataset_3.csv')
    assert len(data)==13 and data['name'].is_unique and data.smiles_1.nunique()==1
    assert set(['name','smiles_1','smiles_2','mol_%_1','mol_%_2','Tg']).issubset(data.columns)
    parent=data.loc[data['name'].eq('PEI 0')]
    assert len(parent)==1 and parent.iloc[0]['mol_%_1']==100 and parent.iloc[0]['mol_%_2']==0
    return data,parent.iloc[0]

def experimental_components(data):
    out=RESULTS/'experimental_data';out.mkdir(parents=True,exist_ok=True)
    smiles=list(dict.fromkeys(data.smiles_1.tolist()+data.smiles_2.tolist()))
    signature={'input_sha256':sha(ROOT/'data/Dataset_3.csv'),'smiles':smiles,'schema':DESCRIPTORS,
        'featurizer_sha256':sha(ROOT/'pei_qspr/featurizer.py'),'base_sha256':sha(__import__('mfkit._core',fromlist=['']).__file__)}
    path=out/'component_descriptors.csv';stamp=out/'descriptor_identity.json'
    if path.exists() and stamp.exists():
        state=load(stamp);assert state['source']==signature and state['cache_sha256']==sha(path)
        comp=read(path,index_col='SMILES')
    else:
        comp=pd.DataFrame([featurize(s) for s in smiles],index=pd.Index(smiles,name='SMILES'),columns=DESCRIPTORS)
        write(path,comp,index=True);save(stamp,{'source':signature,'cache_sha256':sha(path)})
    assert comp.index.tolist()==smiles and np.isfinite(comp.to_numpy()).all()
    return comp

def experimental_matrices(data,comp,features):
    a=comp.loc[data.smiles_1];b=comp.loc[data.smiles_2]
    mol=data[['mol_%_1','mol_%_2']].to_numpy(dtype=float)/100
    _,total,weights=aggregate_descriptors(a[features].to_numpy(),b[features].to_numpy(),mol,
        np.column_stack([a.main_chain_volume,b.main_chain_volume]),np.column_stack([a.side_chain_volume,b.side_chain_volume]))
    return a,b,mol,total,weights
