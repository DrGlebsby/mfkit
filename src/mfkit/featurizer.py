"""Public MFKit descriptor interface."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from ._core import featurize as _base, all_chosen_features as _base_names
from ._core import all_chosen_features_eng as _base_definitions

all_chosen_features = [*_base_names, "RingCount", "NumRotatableBonds"]
all_chosen_features_eng = [*_base_definitions, "Number of rings", "Number of rotatable bonds (RDKit count plus one)"]

def featurize(smiles: str) -> dict:
    """Return 162 ordered descriptors for a repeat unit with two * sites."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or smiles.count("*") != 2:
        raise ValueError("Expected valid two-site polymer SMILES")
    return {**_base(smiles), "RingCount": Descriptors.RingCount(mol),
            "NumRotatableBonds": Descriptors.NumRotatableBonds(mol) + 1}

def featurize_to_dict(smiles: str) -> dict:
    """Return descriptor values keyed by their full English definitions."""
    values = featurize(smiles)
    return dict(zip(all_chosen_features_eng, (values[k] for k in all_chosen_features)))

def featurize_many(smiles_list) -> pd.DataFrame:
    """Return SMILES and descriptors; failed structures receive NaN values."""
    rows = []
    for smiles in smiles_list:
        try:
            values = featurize(smiles)
        except Exception:
            values = dict.fromkeys(all_chosen_features, np.nan)
        rows.append({"SMILES": smiles, **values})
    return pd.DataFrame(rows, columns=["SMILES", *all_chosen_features])
