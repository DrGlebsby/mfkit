"""CPU training of the actual Chemprop modules on cached native MolGraphs.

No additional molecular descriptors and no replacement graph network are used.
The explicit PyTorch loop uses Adam, MSE and the documented warmup/decay schedule.
"""
from __future__ import annotations

import copy
import csv
import importlib.metadata
import math
import os
import random
import time
import traceback

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, Dataset

from chemprop import data, featurizers, models, nn
from chemprop.data.collate import collate_batch

from protocol import OUT, digest, load, save, sha

_FRAME = None
_DATUMS = None
_POSITIONS = None
_THREADS = None


def metrics(y, pred):
    y, pred = np.asarray(y,dtype=float), np.asarray(pred,dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite predictions')
    return dict(R2=float(r2_score(y,pred)), MAE_C=float(mean_absolute_error(y,pred)))


def initialize_worker(threads=2):
    global _FRAME, _DATUMS, _POSITIONS, _THREADS
    _THREADS = threads
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rdBase.DisableLog('rdApp.warning')
    _FRAME = pd.read_csv(OUT/'inputs/Dataset_1_stars.csv',float_precision='round_trip')
    _POSITIONS = {int(sid):i for i,sid in enumerate(_FRAME.source_row_id)}
    mols = [Chem.MolFromSmiles(s) for s in _FRAME.SMILES]
    if any(m is None for m in mols):
        raise ValueError('Prepared input failed RDKit parsing')
    feat = featurizers.SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=featurizers.MultiHotAtomFeaturizer.v1())
    points = [data.MoleculeDatapoint(mol,np.array([y],dtype=np.float32))
              for mol,y in zip(mols,_FRAME.Tg_C)]
    dataset = data.MoleculeDataset(points,featurizer=feat)
    dataset.cache = True
    _DATUMS = [dataset[i] for i in range(len(dataset))]
    assert _DATUMS[0].mg.V.shape[1] == 133
    assert _DATUMS[0].mg.E.shape[1] == 14
    assert all(d.x_d is None and d.V_d is None for d in _DATUMS)


class TargetView(Dataset):
    def __init__(self, ids, mean, scale):
        self.positions = [_POSITIONS[int(i)] for i in ids]
        self.mean, self.scale = mean, scale

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        pos = self.positions[index]
        datum = _DATUMS[pos]
        y = (_FRAME.Tg_C.iloc[pos]-self.mean)/self.scale
        return datum._replace(y=np.array([y],dtype=np.float32))


def build_model(config):
    mp = nn.BondMessagePassing(d_v=133,d_e=14,d_h=config['hidden'],
        depth=config['depth'],dropout=config['dropout'],activation='RELU')
    ffn = nn.RegressionFFN(input_dim=config['hidden'],hidden_dim=config['hidden'],
        n_layers=config['ffn_layers'],dropout=config['dropout'],activation='RELU')
    model = models.MPNN(mp,nn.MeanAggregation(),ffn,batch_norm=False,
        warmup_epochs=2,init_lr=config['max_lr']*.1,max_lr=config['max_lr'],
        final_lr=config['max_lr']*.1)
    assert isinstance(model.message_passing, nn.BondMessagePassing)
    return model


def lr_for_step(step,steps_per_epoch,config,proto):
    warmup = proto['warmup_epochs']*steps_per_epoch
    total = proto['max_epochs']*steps_per_epoch
    peak = config['max_lr']
    initial = peak*proto['init_lr_fraction']
    final = peak*proto['final_lr_fraction']
    if step <= warmup:
        return initial+(peak-initial)*step/max(1,warmup)
    progress = min(1.,(step-warmup)/max(1,total-warmup))
    return peak*(final/peak)**progress


def predict_batches(model,batches,mean,scale):
    model.eval()
    out=[]
    with torch.inference_mode():
        for batch in batches:
            out.append(model(batch.bmg,batch.V_d,batch.X_d).flatten().numpy())
    return np.concatenate(out).astype(float)*scale+mean


def _batches(ids,mean,scale,batch_size):
    return list(DataLoader(TargetView(ids,mean,scale),batch_size=batch_size,
        shuffle=False,num_workers=0,collate_fn=collate_batch))


def _truth(ids):
    return _FRAME.set_index('source_row_id').loc[ids,'Tg_C'].to_numpy(dtype=float)


def fit_job(job):
    """One independent inner fit or full-train refit, resumable by identity."""
    path=OUT/job['relative_path']; path.mkdir(parents=True,exist_ok=True)
    proto=load(OUT/'inputs/protocol.json')
    identity=digest(dict(job=job,protocol=proto,
        data_identity=load(OUT/'inputs/preparation.json')['input_identity_digest'],
        training_code_sha256=sha(__file__)))
    complete=path/'result.json'
    if complete.exists():
        result=load(complete)
        if result['identity']!=identity:
            raise ValueError(f'Cannot resume changed job {path}')
        return result
    started=time.perf_counter()
    try:
        return _fit_job(job,path,proto,identity,started)
    except Exception:
        (path/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        save(path/'status.json',dict(status='failed',identity=identity))
        raise


def _fit_job(job,path,proto,identity,started):
    seed=job['seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    tr=job['train_ids']; va=job.get('validation_ids',[])
    assert len(set(tr))==len(tr)
    assert set(tr).isdisjoint(va)
    y=_truth(tr);mean=float(y.mean());scale=float(y.std(ddof=0))
    if scale<=0:raise ValueError('Constant target')
    config=job['config']
    dataset=TargetView(tr,mean,scale)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(dataset,batch_size=config['batch_size'],shuffle=True,
        num_workers=0,collate_fn=collate_batch,generator=generator)
    val_batches=_batches(va,mean,scale,config['batch_size']) if va else []
    val_truth=_truth(va) if va else None
    model=build_model(config)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['max_lr']*.1)
    fixed_epochs=job.get('fixed_epochs')
    epochs=fixed_epochs if fixed_epochs is not None else proto['max_epochs']
    best_loss=float('inf');best_epoch=0;best_state=None;stale=0;step=0
    train_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    curve=[]
    save(path/'job.json',dict(identity=identity,**job))
    with (path/'learning_curve.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['epoch','train_MSE_standardized',
            'validation_MSE_standardized','validation_R2','validation_MAE_C',
            'learning_rate','elapsed_seconds'])
        writer.writeheader()
        for epoch in range(1,epochs+1):
            model.train();sum_loss=0.;n=0
            for batch in loader:
                step+=1
                lr=lr_for_step(step,len(loader),config,proto)
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                pred=model(batch.bmg,batch.V_d,batch.X_d)
                loss=torch.nn.functional.mse_loss(pred,batch.Y)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();optimizer.step()
                count=len(batch.Y);sum_loss+=float(loss.detach())*count;n+=count
            row=dict(epoch=epoch,train_MSE_standardized=sum_loss/n,
                validation_MSE_standardized=None,validation_R2=None,
                validation_MAE_C=None,learning_rate=lr,
                elapsed_seconds=time.perf_counter()-started)
            if va:
                val_pred=predict_batches(model,val_batches,mean,scale)
                val_loss=float(np.mean(((val_pred-val_truth)/scale)**2))
                score=metrics(val_truth,val_pred)
                row.update(validation_MSE_standardized=val_loss,
                    validation_R2=score['R2'],validation_MAE_C=score['MAE_C'])
                if val_loss<best_loss-proto['min_delta']:
                    best_loss=val_loss;best_epoch=epoch;stale=0
                    best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                else:stale+=1
            else:best_epoch=epoch
            curve.append(row);writer.writerow(row);stream.flush()
            if epoch==1 or epoch%5==0 or epoch==epochs:
                save(path/'status.json',dict(status='running',epoch=epoch,
                    max_epochs=epochs,best_epoch=best_epoch,**{
                        k:row[k] for k in ['validation_R2','elapsed_seconds']}))
            if va and stale>=proto['patience']:break
    if va:
        model.load_state_dict(best_state)
    checkpoint=None
    if job.get('retain_model',False):
        checkpoint=path/'model.pt'
        torch.save(dict(state_dict=model.state_dict(),config=config,
            target_mean_C=mean,target_scale_C=scale,train_source_row_ids=tr,
            epochs=best_epoch,protocol=proto,
            versions={name:importlib.metadata.version(name)
                      for name in ['torch','chemprop','numpy','rdkit']}),checkpoint)
    scores={}
    parts={'validation':va} if va else job.get('predict_parts',{})
    for label,ids in parts.items():
        prediction=predict_batches(model,_batches(ids,mean,scale,config['batch_size']),mean,scale)
        truth=_truth(ids)
        scores[label]=metrics(truth,prediction)
        pd.DataFrame(dict(source_row_id=ids,Tg_true_C=truth,Tg_pred_C=prediction)).to_csv(
            path/f'predictions_{label}.csv',index=False)
    result=dict(identity=identity,status='complete',stage=job['stage'],
        seed=seed,config=config,best_epoch=best_epoch,epochs_run=len(curve),
        n_train=len(tr),n_validation=len(va),target_mean_C=mean,target_scale_C=scale,
        trainable_parameters=train_parameters,elapsed_seconds=time.perf_counter()-started,
        scores=scores,relative_path=job['relative_path'],
        checkpoint=None if checkpoint is None else str(checkpoint.relative_to(OUT)),
        cpu_threads=_THREADS)
    save(path/'result.json',result)
    save(path/'status.json',dict(status='complete',elapsed_seconds=result['elapsed_seconds']))
    del model,optimizer,best_state
    return result
