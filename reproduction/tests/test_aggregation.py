"""Physical limit checks for the descriptor aggregation formulas."""
import unittest
import numpy as np
from pei_qspr.aggregation import aggregate_descriptors

class AggregationContracts(unittest.TestCase):
    def test_pure_components_recover_their_vectors(self):
        a=np.array([[1,2],[1,2]]);b=np.array([[8,9],[8,9]])
        molar,total,weights=aggregate_descriptors(a,b,[[1,0],[0,1]],[[1,2],[1,2]],[[4,7],[4,7]])
        np.testing.assert_array_equal(molar,[[1,2],[8,9]])
        np.testing.assert_array_equal(total,molar)
    def test_equal_total_volumes_reduce_to_molar_averaging(self):
        molar,total,weights=aggregate_descriptors([[0,10]],[[20,0]],[[.25,.75]],[[2,3]],[[3,2]])
        np.testing.assert_allclose(total,molar)
        np.testing.assert_allclose(weights,[[.25,.75]])
    def test_side_volume_is_included(self):
        molar,total,weights=aggregate_descriptors([[0]],[[11]],[[.5,.5]],[[1,1]],[[9,0]])
        np.testing.assert_allclose(molar,[[5.5]])
        np.testing.assert_allclose(total,[[1.]])
        np.testing.assert_allclose(weights,[[10/11,1/11]])
    def test_invalid_mole_fractions_are_rejected(self):
        with self.assertRaises(ValueError):aggregate_descriptors([[0]],[[1]],[[.4,.4]],[[1,1]],[[0,0]])

if __name__=='__main__':unittest.main()
