"""Evaluate the fixed homopolymer GPR on the copolymer validation data."""
import joblib
import numpy as np
import pandas as pd
import mfkit._core as mfkit_core
import mfkit.featurizer as mfkit_featurizer
from .common import ROOT,RESULTS,config,read,write,load,save,sha,score,identity
from .featurizer import DESCRIPTORS,featurize
from .aggregation import aggregate_descriptors
from .final_model import MODEL_PATH,load_final

def run():
    model_path=MODEL_PATH
    bundle=load_final();model=bundle['model'];fs=bundle['features']
    assert len(fs)==35 and len(bundle['source_row_ids'])==1213
    out=RESULTS/'validation';out.mkdir(parents=True,exist_ok=True)
    data=read(ROOT/'data/Dataset_2.csv')
    assert len(data)==72 and data.source_excel_row.is_unique
    assert np.isfinite(data.Tg).all()
    mol=data[['mol_%_1','mol_%_2']].to_numpy(dtype=float)/100
    assert np.all(mol>=0) and np.allclose(mol.sum(axis=1),1,atol=1e-12,rtol=0)
    smiles=list(dict.fromkeys(data.smiles_1.tolist()+data.smiles_2.tolist()))
    identity(
        'validation',
        [ROOT/'data/Dataset_2.csv', model_path, ROOT/'pei_qspr/validation.py',
         ROOT/'pei_qspr/aggregation.py', ROOT/'pei_qspr/featurizer.py'],
        package_files={'mfkit._core': mfkit_core.__file__,
                       'mfkit.featurizer': mfkit_featurizer.__file__},
    )
    descriptor_path=out/'component_descriptors.csv'
    if descriptor_path.exists():comp=read(descriptor_path,index_col='SMILES')
    else:
        comp=pd.DataFrame([featurize(s) for s in smiles],index=pd.Index(smiles,name='SMILES'),columns=DESCRIPTORS)
        write(descriptor_path,comp,index=True)
    assert comp.index.tolist()==smiles and np.isfinite(comp.to_numpy()).all()
    a=comp.loc[data.smiles_1];b=comp.loc[data.smiles_2]
    main_volumes=np.column_stack([a.main_chain_volume,b.main_chain_volume])
    side_volumes=np.column_stack([a.side_chain_volume,b.side_chain_volume])
    molar,total,weights=aggregate_descriptors(a[fs].to_numpy(),b[fs].to_numpy(),mol,main_volumes,side_volumes)
    descriptors={'path2':molar,'path3':total}
    component_mean=model.predict(comp[fs].to_numpy())
    component_predictions=pd.Series(component_mean,index=comp.index)
    write(out/'component_predictions.csv',pd.DataFrame({'SMILES':comp.index,'Tg_pred_C':component_mean}))
    frame=data.copy();frame['volume_weight_1']=weights[:,0];frame['volume_weight_2']=weights[:,1]
    frame['path1_mean_C']=mol[:,0]*component_predictions.loc[data.smiles_1].to_numpy()+mol[:,1]*component_predictions.loc[data.smiles_2].to_numpy()
    for path,matrix in descriptors.items():
        write(out/f'{path}_descriptors.csv',pd.DataFrame(matrix,columns=fs))
        mean,std=model.predict_with_std(matrix)
        frame[path+'_mean_C']=mean;frame[path+'_latent_std_C']=std
    rows=[]
    for path in ['path1','path2','path3']:
        pred=frame[path+'_mean_C'].to_numpy();row={'path':path,'n':72,**score(data.Tg,pred)}
        frame[path+'_error_C']=pred-data.Tg.to_numpy()
        if path!='path1':
            std=frame[path+'_latent_std_C'].to_numpy()
            row.update(coverage_1_96std_pct=100*np.mean(abs(data.Tg-pred)<=1.96*std))
        rows.append(row)
    write(out/'predictions.csv',frame);write(out/'metrics.csv',pd.DataFrame(rows))
    save(out/'completion.json',{'status':'complete','n':72,'model_sha256':sha(model_path),'n_components':len(smiles),
        'path3_volume':'main_chain_volume + side_chain_volume','uncertainty':'latent posterior standard deviation from GPflow predict_f'})
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
