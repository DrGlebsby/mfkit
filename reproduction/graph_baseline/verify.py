"""Verify native checkpoint predictions, split identities and atom-map additivity."""
import numpy as np
import pandas as pd
import torch
from protocol import ROOT,OUT,load,save,settings,sha
import chemprop_engine as engine

def main():
    engine.initialize_worker(1)
    data=pd.read_csv(OUT/'inputs/Dataset_1_stars.csv',float_precision='round_trip').set_index('source_row_id')
    split=load(OUT/'inputs/train_test.json');outer=load(OUT/'inputs/outer_folds.json')
    assert split==load(ROOT/'results/homopolymer/data/train_test.json')
    assert outer==load(ROOT/'results/selection/outer_folds.json')
    jobs=[('baseline_main',split)]+[(f'baseline_outer{i}',f) for i,f in enumerate(outer,1)]
    ids=data.index.astype(int).tolist()
    jobs.append(('full_dataset_interpretation',{'train':ids}))
    count=0;maximum=0.
    for stage,parts in jobs:
        folder=OUT/f'results/models/{stage}_seed42'
        result=load(folder/'result.json');job=load(folder/'job.json')
        checkpoint=folder/'model.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['train_source_row_ids']==parts['train']==job['train_ids']
        assert state['config']==settings()['configurations'][0]
        y=data.loc[parts['train'],'Tg_C'].to_numpy()
        np.testing.assert_allclose([state['target_mean_C'],state['target_scale_C']],
                                   [y.mean(),y.std(ddof=0)],atol=1e-10,rtol=0)
        model=engine.build_model(state['config']);model.load_state_dict(state['state_dict']);model.eval()
        for label,rows in parts.items():
            frame=pd.read_csv(folder/f'predictions_{label}.csv',float_precision='round_trip')
            assert frame.source_row_id.tolist()==rows
            np.testing.assert_array_equal(frame.Tg_true_C,data.loc[rows,'Tg_C'])
            prediction=engine.predict_batches(model,engine._batches(rows,state['target_mean_C'],
                         state['target_scale_C'],64),state['target_mean_C'],state['target_scale_C'])
            error=float(np.max(np.abs(prediction-frame.Tg_pred_C)))
            maximum=max(maximum,error)
            np.testing.assert_allclose(prediction,frame.Tg_pred_C,atol=1e-4,rtol=1e-6)
            calculated=engine.metrics(frame.Tg_true_C,frame.Tg_pred_C)
            for key,value in calculated.items():assert abs(value-result['scores'][label][key])<1e-10
            count+=1
    inner=load(OUT/'inputs/inner_folds.json');fits=0
    for stage,folds in inner.items():
        for i,fold in enumerate(folds,1):
            folder=OUT/f'results/tuning/{stage}/config00_fold{i}'
            job=load(folder/'job.json');result=load(folder/'result.json')
            assert job['train_ids']==fold['train'] and job['validation_ids']==fold['validation']
            assert not set(fold['train'])&set(fold['validation'])
            assert result['status']=='complete';fits+=1
    assert fits==18
    summary=load(OUT/'interpretation/summary.json')
    assert summary['checkpoint_sha256']==sha(OUT/'results/models/full_dataset_interpretation_seed42/model.pt')
    atoms=pd.read_csv(OUT/'interpretation/parent_atom_myerson.csv',float_precision='round_trip')
    assert len(atoms)==47 and (atoms.atomic_number==0).sum()==2
    assert abs(atoms.myerson_C.sum()-summary['predicted_Tg_C'])<1e-6
    save(OUT/'verification.json',dict(status='PASS',checkpoint_count=7,prediction_tables_checked=count,
         inner_fits_checked=fits,identical_train_test_and_outer_splits=True,
         maximum_native_prediction_difference_C=maximum,myerson_additivity=True,
         final_model_training_structures=1213))
    print('D-MPNN verification PASS.',flush=True)

if __name__=='__main__':main()
