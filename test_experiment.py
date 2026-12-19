import unittest
import numpy as np
from experiment import simulate,features,dataset
from sklearn.model_selection import GroupShuffleSplit
class BenchmarkTests(unittest.TestCase):
    def test_reproducibility(self):
        x,y=simulate(3,2)
        x2,y2=simulate(3,2)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(y,y2)
        self.assertEqual(x.shape,(8,256,2))
    def test_features_finite(self):
        x,_=simulate(2,2)
        self.assertTrue(np.isfinite(features(x[0])).all())
        self.assertGreater(len(features(x[0],True)),len(features(x[0],False)))
    def test_device_disjoint(self):
        x,y,g=dataset(range(8))
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,y,g))
        self.assertFalse(set(g[a])&set(g[b]))
if __name__=="__main__":
    unittest.main()
