"""Build native molecular-graph inputs, retaining the two connection-site nodes."""
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import KFold
from protocol import ROOT,OUT,load,save,sha,digest,settings

def run():
    source=ROOT/'data/Dataset_1.csv'
    frame=pd.read_csv(source,float_precision='round_trip')
    records=[]
    for row in frame.itertuples(index=False):
        mol=Chem.MolFromSmiles(row.SMILES)
        if mol is None:raise ValueError(f'Invalid SMILES: {row.source_row_id}')
        n_dummy=sum(a.GetAtomicNum()==0 for a in mol.GetAtoms())
        assert n_dummy==2
        records.append(dict(source_row_id=int(row.source_row_id),SMILES=Chem.MolToSmiles(mol,canonical=True),
                            SMILES_polymer=row.SMILES,Tg_C=float(row.Tg_C),
                            n_atoms=mol.GetNumAtoms(),n_dummy_atoms=n_dummy))
    assert len(records)==1213
    split=load(ROOT/'results/homopolymer/data/train_test.json')
    outer=load(ROOT/'results/selection/outer_folds.json')
    ids=frame.source_row_id.astype(int).tolist()
    assert len(split['train'])==970 and len(split['test'])==243
    assert not set(split['train'])&set(split['test'])
    assert set(split['train']+split['test'])==set(ids)
    inner={}
    for stage,training_ids in {'main':split['train'],**{
            f'outer{i}':fold['train'] for i,fold in enumerate(outer,1)}}.items():
        ordered=np.array(training_ids)
        inner[stage]=[dict(train=ordered[a].tolist(),validation=ordered[b].tolist())
                      for a,b in KFold(3,shuffle=True,random_state=42).split(ordered)]
    identity=dict(source_sha256=sha(source),records=records,split=split,outer=outer,inner=inner)
    stamp=OUT/'inputs/preparation.json'
    preparation=dict(input_identity_digest=digest(identity),accepted_records=1213,
                     train_records=970,test_records=243,dummy_atoms_preserved=True)
    if stamp.exists():assert load(stamp)==preparation,'Graph inputs changed.'
    (OUT/'inputs').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/'inputs/Dataset_1_stars.csv',index=False)
    for name,value in [('train_test',split),('outer_folds',outer),('inner_folds',inner),('protocol',settings())]:
        save(OUT/f'inputs/{name}.json',value)
    save(stamp,preparation)

if __name__=='__main__':run()
