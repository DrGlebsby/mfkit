"""Prepare the DSC data and calculate descriptors from the source structures."""
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from .common import ROOT,RESULTS,config,read,write,load,save,sha
from .featurizer import DESCRIPTORS,featurize
from .filtering import TrainingDescriptorFilter

def run():
    out=RESULTS/'preparation';out.mkdir(parents=True,exist_ok=True)
    path=ROOT/'data/Dataset_1.csv'
    dataset=read(path,index_col='source_row_id')
    assert len(dataset)==1213 and dataset.index.is_unique
    assert dataset['Measurement methods'].eq('DSC').all()
    assert dataset.SMILES.map(lambda s:Chem.MolFromSmiles(s) is not None).all()
    data=dataset
    import mfkit.featurizer as feature_module
    import mfkit._core as core_module
    signature={'dataset':sha(path),'module':sha(feature_module.__file__),
               'base_module':sha(core_module.__file__),'schema':DESCRIPTORS,
               'source_ids':data.index.tolist(),'rdkit':__import__('rdkit').__version__}
    stamp=out/'featurization_identity.json';cache=out/'descriptors.csv'
    if stamp.exists() and cache.exists() and load(stamp)==signature:
        X=read(cache,index_col='source_row_id');print('Resuming matching descriptor calculation.',flush=True)
    else:
        rows=[]
        for i,s in enumerate(data['SMILES'],1):
            rows.append(featurize(s))
            if i%50==0 or i==len(data):print(f'Descriptors: {i}/{len(data)}',flush=True)
        X=pd.DataFrame(rows,index=data.index,columns=DESCRIPTORS)
        write(cache,X,index=True);save(stamp,signature)
    assert X.shape==(1213,162) and X.index.equals(data.index) and np.isfinite(X.to_numpy()).all()
    y=data['Tg_C'];y.name='Tg_C';write(out/'target.csv',y.to_frame(),index=True)
    fitted=TrainingDescriptorFilter(tuple(config()['preferred_correlation_removals'])).fit(X)
    write(out/'filtered_descriptors.csv',fitted.transform(X),index=True)
    write(out/'candidate_features.csv',pd.DataFrame({'feature':fitted.selected_features_}))
    write(out/'correlation_removals.csv',pd.DataFrame([{'feature':k,**v} for k,v in fitted.dropped_.items()]))
    write(out/'candidate_correlations.csv',fitted.transform(X).corr(),index=True)
    save(out/'summary.json',{'dsc_rows':len(data),
        'emitted_descriptors':len(DESCRIPTORS),'after_nonzero_threshold':int((X.ne(0).mean()>=.03).sum()),
        'filtered_candidates':len(fitted.selected_features_),'Tg_min_C':float(y.min()),'Tg_max_C':float(y.max()),
        'data_source':'Zhang et al. DOI: https://doi.org/10.1021/acs.jpcb.4c00756'})
    print(f'Preparation complete: {len(data)} DSC structures, {X.shape[1]} descriptors, {len(fitted.selected_features_)} candidates.',flush=True)
