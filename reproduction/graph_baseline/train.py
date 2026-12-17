"""Fixed-architecture train/test, outer five-fold CV, and final full-data refit."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
import sys
import numpy as np
import pandas as pd
from protocol import ROOT,OUT,load,save,settings

def inner_jobs(stage,folds):
    return [dict(stage=stage,config=settings()['configurations'][0],seed=42,
                 train_ids=f['train'],validation_ids=f['validation'],
                 relative_path=f'results/tuning/{stage}/config00_fold{i}',retain_model=False)
            for i,f in enumerate(folds,1)]

def refit_job(stage,train,parts,choice):
    return dict(stage=stage,config=choice['config'],seed=42,train_ids=train,
                fixed_epochs=choice['refit_epochs'],retain_model=True,predict_parts=parts,
                relative_path=f'results/models/{stage}_seed42')

def choose(stage,results):
    epochs=[r['best_epoch'] for r in results]
    choice=dict(config=settings()['configurations'][0],epochs=epochs,
                refit_epochs=int(np.floor(np.median(epochs)+.5)))
    save(OUT/f'results/tuning/{stage}/selected.json',choice)
    return choice

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['benchmark','final'],required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    os.environ['OMP_NUM_THREADS']=str(args.threads)
    os.environ['MKL_NUM_THREADS']=str(args.threads)
    from prepare import run
    run()
    from chemprop_engine import fit_job,initialize_worker
    split=load(OUT/'inputs/train_test.json')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker,
                             initargs=(args.threads,)) as pool:
        if args.phase=='benchmark':
            inner=load(OUT/'inputs/inner_folds.json')
            outer=load(OUT/'inputs/outer_folds.json')
            contexts=[('main',split)]+[(f'outer{i}',f) for i,f in enumerate(outer,1)]
            for context,parts in contexts:
                futures=[pool.submit(fit_job,j) for j in inner_jobs(context,inner[context])]
                results=[f.result() for f in as_completed(futures)]
                stage='baseline' if context=='main' else f'baseline_{context}'
                choice=choose(stage,results)
                name='baseline_main' if context=='main' else stage
                result=pool.submit(fit_job,refit_job(name,parts['train'],parts,choice)).result()
                print(name,result['scores'],flush=True)
        else:
            choice=load(OUT/'results/tuning/baseline/selected.json')
            frame=pd.read_csv(OUT/'inputs/Dataset_1_stars.csv',float_precision='round_trip')
            ids=frame.source_row_id.astype(int).tolist()
            job=refit_job('full_dataset_interpretation',ids,{'train':ids},choice)
            result=pool.submit(fit_job,job).result()
            assert result['n_train']==1213
            save(OUT/'fullfit.json',dict(status='complete',n_train=1213,epochs=result['best_epoch'],
                                       checkpoint=result['checkpoint']))
            print('Final D-MPNN: 1213 structures;',result['best_epoch'],'epochs.',flush=True)
    if args.phase=='benchmark':
        sys.path.insert(0,str(ROOT))
        from pei_qspr.graph_outputs import merge_table3
        merge_table3()

if __name__=='__main__':main()
