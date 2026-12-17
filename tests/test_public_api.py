"""Public descriptor schema and convenience interfaces."""
import csv
import importlib.resources
import unittest
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from mfkit import (featurize, featurize_to_dict, featurize_many,
                   all_chosen_features, all_chosen_features_eng)


class PublicAPI(unittest.TestCase):
    def test_definitions_and_values(self):
        smiles='*C(C(=O)N)(C*)C'
        values=featurize(smiles)
        self.assertEqual(list(values), all_chosen_features)
        self.assertEqual(len(values), 162)
        self.assertTrue(np.isfinite(list(values.values())).all())
        self.assertEqual(values['RingCount'], Descriptors.RingCount(Chem.MolFromSmiles(smiles)))
        self.assertEqual(values['NumRotatableBonds'], Descriptors.NumRotatableBonds(Chem.MolFromSmiles(smiles))+1)
        full=featurize_to_dict(smiles)
        self.assertEqual(list(full), all_chosen_features_eng)
        np.testing.assert_array_equal(list(full.values()),list(values.values()))
        with importlib.resources.files('mfkit').joinpath('feature_definitions.csv').open(encoding='utf-8-sig') as f:
            definitions=list(csv.DictReader(f))
        self.assertEqual([d['feature'] for d in definitions],all_chosen_features)
        self.assertEqual([d['definition'] for d in definitions],all_chosen_features_eng)

    def test_batch_and_failure(self):
        table=featurize_many(['*CC*','CC'])
        self.assertEqual(table.shape,(2,163))
        self.assertTrue(table.iloc[1,1:].isna().all())
        with self.assertRaises(ValueError):
            featurize('CC')


if __name__=='__main__':
    unittest.main()
