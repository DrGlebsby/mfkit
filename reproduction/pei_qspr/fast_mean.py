"""Exact fixed-GP posterior mean with a single cached Cholesky solve.

Kernel SHAP needs only the mean. Recomputing posterior variances for millions
of coalitions is unnecessary. Kernel, noise, training rows and fitted scalers
are unchanged; numerical equivalence is checked before use.
"""
import numpy as np

class CachedGPMean:
    def __init__(self, adapter, reference):
        import tensorflow as tf
        from autogpr.data import TabularData
        self.scalers=adapter.model_.models[:-1]
        self.TabularData=TabularData
        gp=adapter.model_.models[-1].model
        train, target=gp.data
        train=tf.convert_to_tensor(train,dtype=tf.float64)
        target=tf.convert_to_tensor(target,dtype=tf.float64)
        covariance=gp.kernel(train)+tf.eye(tf.shape(train)[0],dtype=tf.float64)*gp.likelihood.variance
        alpha=tf.linalg.cholesky_solve(tf.linalg.cholesky(covariance),target-gp.mean_function(train))
        @tf.function(input_signature=[tf.TensorSpec([None,reference.shape[1]],tf.float64)])
        def mean(values):
            return gp.kernel(values,train) @ alpha + gp.mean_function(values)
        self.mean=mean
        probe=np.asarray(reference,dtype=float)
        positions=np.linspace(0,len(probe)-1,min(20,len(probe))).astype(int)
        probe=probe[positions]
        # Include synthetic SHAP-like feature combinations in the comparison.
        probe=np.vstack([probe,(probe+np.roll(probe,1,axis=0))/2])
        expected=adapter.predict(probe)
        actual=self.predict(probe)
        if not np.allclose(expected,actual,atol=1e-7,rtol=1e-8):
            raise ValueError('Cached GP mean differs from original AutoGPR prediction')
        self.verification={'method':'exact posterior mean; cached Cholesky solve; no posterior variance evaluation',
                           'n_checked':len(probe),'max_absolute_difference_C':float(np.max(abs(expected-actual))),
                           'atol':1e-7,'rtol':1e-8}

    def predict(self,X):
        data=self.TabularData.from_numpy(X=np.asarray(X,dtype=float))
        for scaler in self.scalers:data=scaler.predict(data)
        values=np.asarray(self.mean(data.X)).reshape(-1)
        if not np.isfinite(values).all():raise ValueError('Nonfinite GP mean')
        return values
