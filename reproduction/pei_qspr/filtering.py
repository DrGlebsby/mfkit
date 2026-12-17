"""Training-only descriptor filters."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin

class TrainingDescriptorFilter(BaseEstimator, TransformerMixin):
    """Fit sparsity, constant and Pearson filters using supplied training rows.

    Preferred removals identify notebook pair representatives. A preferred
    removal is applied only when a retained correlated partner exists in this
    training sample. Additional pairs retain the earlier descriptor in schema.
    """

    def __init__(self, preferred_drops=(), min_nonzero=.03, max_correlation=.95):
        self.preferred_drops = preferred_drops
        self.min_nonzero = min_nonzero
        self.max_correlation = max_correlation

    def fit(self, X, y=None):
        if not isinstance(X,pd.DataFrame) or not np.isfinite(X.to_numpy()).all():
            raise ValueError('Expected a finite descriptor DataFrame')
        self.fit_source_row_ids_ = [int(i) for i in X.index]
        fraction = X.ne(0).mean()
        sparse = [c for c in X if fraction[c] < self.min_nonzero]
        constants = [c for c in X if c not in sparse and X[c].nunique() < 2]
        candidates = [c for c in X if c not in sparse and c not in constants]
        corr = X[candidates].corr()
        preferred = [c for c in self.preferred_drops if c in candidates]
        anchors = [c for c in candidates if c not in preferred]
        preferred_removed = [c for c in preferred if any(abs(corr.loc[c,a]) > self.max_correlation for a in anchors)]
        kept = []
        reasons = {c:{'reason':'nonzero_fraction','value':float(fraction[c])} for c in sparse}
        reasons.update({c:{'reason':'constant'} for c in constants})
        for c in candidates:
            if c in preferred_removed:
                partner = max(anchors,key=lambda a:abs(corr.loc[c,a]))
                reasons[c] = {'reason':'preferred_correlated_representative','partner':partner,'r':float(corr.loc[c,partner])}
                continue
            partners = [a for a in kept if abs(corr.loc[c,a]) > self.max_correlation]
            if partners:
                partner = max(partners,key=lambda a:abs(corr.loc[c,a]))
                reasons[c] = {'reason':'correlated_later_in_schema','partner':partner,'r':float(corr.loc[c,partner])}
            else:
                kept.append(c)
        if len(kept) < 20:
            raise ValueError(f'Only {len(kept)} descriptors survived training-only filtering')
        self.selected_features_ = kept
        self.dropped_ = reasons
        return self

    def transform(self, X):
        return X.loc[:,self.selected_features_].copy()

