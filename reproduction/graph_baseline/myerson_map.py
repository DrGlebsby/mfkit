"""Full-prediction Myerson atom map of PEI 0 for the final D-MPNN."""
import io
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from chemprop import featurizers
from chemprop.data.collate import BatchMolGraph
from myerson.chemprop_explain import MyersonSamplingExplainer
from chemprop_engine import build_model
from protocol import ROOT,OUT,save,sha

class CelsiusModel(torch.nn.Module):
    def __init__(self,model,mean,scale):
        super().__init__();self.model=model;self.mean=mean;self.scale=scale
    @property
    def device(self):return next(self.parameters()).device
    def forward(self,batch):return self.model(batch)*self.scale+self.mean

class BatchedMyerson(MyersonSamplingExplainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.cache={}
    def calculate_worth_of_graph_restricted_coalitions(self,coalitions):
        result={};missing=[]
        for item in coalitions:
            key=tuple(sorted(item))
            if not key:result[item]=0.
            elif key in self.cache:result[item]=self.cache[key]
            else:missing.append((item,key))
        for start in range(0,len(missing),64):
            group=missing[start:start+64]
            graphs=[self.subgraph_from_coalition(key,self.molgraph) for _,key in group]
            with torch.inference_mode():
                values=self.coalition_function(BatchMolGraph(graphs)).flatten().cpu().numpy()
            for (item,key),value in zip(group,values):
                result[item]=float(value);self.cache[key]=float(value)
        return result

def permutation_values(explainer,number=8192,seed=42):
    rng=np.random.default_rng(seed);nodes=np.array(explainer.grand_coalition)
    permutations=[]
    while len(permutations)<number:
        order=rng.permutation(nodes);permutations.extend([order,order[::-1]])
    permutations=permutations[:number]
    mappings={():[()]};components={()}
    for order in permutations:
        prefix=[]
        for node in order:
            prefix.append(int(node));key=tuple(sorted(prefix))
            if key not in mappings:
                parts=[tuple(sorted(c)) for c in explainer.restrict(key,explainer.nx_graph)]
                mappings[key]=parts;components.update(parts)
    worth=explainer.calculate_worth_of_graph_restricted_coalitions(sorted(components))
    game={key:sum(worth[c] for c in parts) for key,parts in mappings.items()}
    contributions=np.zeros((number,len(nodes)),dtype=float)
    for row,order in enumerate(permutations):
        prefix=[];previous=0.
        for node in order:
            prefix.append(int(node));current=game[tuple(sorted(prefix))]
            contributions[row,int(node)]=current-previous;previous=current
    return contributions.mean(axis=0)

def draw(mol,values,prediction):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from PIL import Image
    rdDepictor.Compute2DCoords(mol)
    extent=float(np.max(np.abs(values)))
    norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent);cmap=plt.get_cmap('RdBu_r')
    colors={i:tuple(cmap(norm(v))[:3]) for i,v in enumerate(values)}
    drawer=rdMolDraw2D.MolDraw2DCairo(2400,1040)
    options=drawer.drawOptions();options.bondLineWidth=3.;options.baseFontSize=.85
    options.fillHighlights=True;options.continuousHighlight=False
    drawer.DrawMolecule(mol,highlightAtoms=list(colors),highlightBonds=[],highlightAtomColors=colors,
                        highlightAtomRadii={idx:.33 for idx in colors})
    drawer.FinishDrawing();picture=Image.open(io.BytesIO(drawer.GetDrawingText())).convert('RGB')
    fig,ax=plt.subplots(figsize=(13,6));ax.imshow(picture);ax.axis('off')
    ax.set_title(f'Parent PEI 0 / Chemprop D-MPNN\nPredicted Tg = {prediction:.1f} °C',fontsize=15)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,orientation='horizontal',
                 fraction=.05,pad=.02,label='Myerson atom contribution to the predicted Tg (°C)')
    fig.tight_layout()
    folder=ROOT/'results/figures';folder.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(folder/f'figure10_dmpnn_parent_myerson.{ext}',dpi=400,bbox_inches='tight')
    (folder/'previews').mkdir(exist_ok=True)
    preview=Image.open(folder/'figure10_dmpnn_parent_myerson.png')
    preview.thumbnail((1500,1000));preview.save(folder/'previews/figure10_dmpnn_parent_myerson.png')
    plt.close(fig)

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint=OUT/'results/models/full_dataset_interpretation_seed42/model.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert len(state['train_source_row_ids'])==1213
    parent=pd.read_csv(ROOT/'data/Dataset_3.csv',float_precision='round_trip').query('name == "PEI 0"').iloc[0]
    mol=Chem.MolFromSmiles(parent.smiles_1)
    assert sum(a.GetAtomicNum()==0 for a in mol.GetAtoms())==2
    model=build_model(state['config']);model.load_state_dict(state['state_dict']);model.eval()
    payoff=CelsiusModel(model,state['target_mean_C'],state['target_scale_C']);payoff.eval()
    feat=featurizers.SimpleMoleculeMolGraphFeaturizer(atom_featurizer=featurizers.MultiHotAtomFeaturizer.v1())
    graph=feat(mol)
    with torch.inference_mode():prediction=float(payoff(BatchMolGraph([graph])).item())
    explainer=BatchedMyerson(graph,payoff,seed=42,number_of_samples=8192,disable_tqdm=True)
    values=permutation_values(explainer)
    assert np.isfinite(values).all() and abs(values.sum()-prediction)<1e-6
    out=OUT/'interpretation';out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(atom_index=i,element=mol.GetAtomWithIdx(i).GetSymbol(),
                       atomic_number=mol.GetAtomWithIdx(i).GetAtomicNum(),myerson_C=float(v))
                  for i,v in enumerate(values)]).to_csv(out/'parent_atom_myerson.csv',index=False)
    save(out/'summary.json',dict(SMILES=parent.smiles_1,predicted_Tg_C=prediction,
         sum_myerson_C=float(values.sum()),additivity_residual_C=float(values.sum()-prediction),
         n_train=1213,n_nodes=len(values),samples=8192,seed=42,empty_coalition_value_C=0.,
         checkpoint_sha256=sha(checkpoint),
         definition='Sum of Celsius predictions over connected components; original graph features retained'))
    draw(mol,values,prediction)
    import sys
    sys.path.insert(0,str(ROOT))
    from pei_qspr.graph_outputs import register_figure
    register_figure()
    print(f'PEI 0 D-MPNN prediction: {prediction:.6f} °C; Myerson sum: {values.sum():.6f} °C.',flush=True)

if __name__=='__main__':main()
