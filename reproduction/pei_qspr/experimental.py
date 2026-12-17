"""Predict Dataset 3 by anchored prediction averaging and total-volume descriptors."""
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,write,save,sha,score,identity
from .final_model import load_final,MODEL_PATH
from .copolymer_data import experimental_data,experimental_components,experimental_matrices

def run():
    bundle=load_final();model=bundle['model'];fs=bundle['features']
    data,parent=experimental_data();comp=experimental_components(data)
    out=RESULTS/'experimental';out.mkdir(parents=True,exist_ok=True)
    identity('experimental',[MODEL_PATH,ROOT/'data/Dataset_3.csv',ROOT/'pei_qspr/experimental.py',ROOT/'pei_qspr/copolymer_data.py',ROOT/'pei_qspr/aggregation.py'])
    _,b,mol,total,weights=experimental_matrices(data,comp,fs)
    write(out/'path3_descriptors.csv',pd.DataFrame(total,columns=fs))
    frame=data.copy();frame['additive_homopolymer_pred_C']=model.predict(b[fs].to_numpy())
    frame['path1_exp_parent_C']=mol[:,0]*float(parent.Tg)+mol[:,1]*frame.additive_homopolymer_pred_C.to_numpy()
    frame['path3_mean_C'],frame['path3_latent_std_C']=model.predict_with_std(total)
    frame['volume_weight_1']=weights[:,0];frame['volume_weight_2']=weights[:,1]
    rows=[]
    for path,col in [(1,'path1_exp_parent_C'),(3,'path3_mean_C')]:
        frame[f'path{path}_error_C']=frame[col]-frame.Tg
        for scope,mask in [('all13',np.ones(len(frame),dtype=bool))]:
            y=frame.loc[mask,'Tg'].to_numpy();p=frame.loc[mask,col].to_numpy()
            r={'path':path,'scope':scope,'n_records':len(y),'MAE_C':float(np.mean(abs(p-y)))}
            if path==3:
                s=frame.loc[mask,'path3_latent_std_C'].to_numpy();r.update(coverage_95_pct=100*np.mean(abs(y-p)<=1.96*s),coverage_1std_pct=100*np.mean(abs(y-p)<=s))
            rows.append(r)
    write(out/'predictions.csv',frame);write(out/'metrics.csv',pd.DataFrame(rows))
    save(out/'completion.json',{'status':'complete','n_records':13,'n_components':len(comp),'n_train':1213,'model_sha256':sha(MODEL_PATH),'path1_parent_Tg_C':float(parent.Tg),'path3_volume':'main_chain_volume + side_chain_volume'})
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
