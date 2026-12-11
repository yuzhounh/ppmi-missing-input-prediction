"""Essential extension checks: frozen task and validation-only missing columns."""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from run_wide_extension import NAMES, fit_predict

class ExtensionContract(unittest.TestCase):
    def test_training_empty_column_ignores_validation_only_values(self):
        rng=np.random.default_rng(14)
        X=rng.normal(size=(100,len(NAMES)));X[:,-1]=np.nan
        y=np.tile([0,1],50);A=X[:10].copy();B=A.copy();B[:,-1]=100000
        with threadpool_limits(limits=1):
            a,_,_=fit_predict(X,y,A,'WIDE_NATIVE')
            b,_,_=fit_predict(X,y,B,'WIDE_NATIVE')
            c,_,_=fit_predict(X,y,A,'WIDE_IMPUTE')
            d,_,_=fit_predict(X,y,B,'WIDE_IMPUTE')
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(c,d)

if __name__=='__main__':unittest.main()
