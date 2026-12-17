"""Predict Tg using the saved final 1213-structure GPR."""
from pathlib import Path
import sys
import joblib
import numpy as np
from mfkit import featurize
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reproduction'))

def predict(smiles):
    bundle=joblib.load(ROOT/'pretrained/GPR_final.joblib')
    values=featurize(smiles)
    X=np.array([[values[f] for f in bundle['features']]],dtype=float)
    mean,std=bundle['model'].predict_with_std(X)
    return {'Tg_C':float(mean[0]),'latent_std_C':float(std[0])}

if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('smiles');args=parser.parse_args()
    print(json.dumps(predict(args.smiles),indent=2))
