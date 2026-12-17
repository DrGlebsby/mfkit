"""Molar and total-volume descriptor aggregation for two components."""
import numpy as np

def aggregate_descriptors(x1,x2,molar,main_volumes,side_volumes):
    x1=np.asarray(x1,dtype=float);x2=np.asarray(x2,dtype=float)
    molar=np.asarray(molar,dtype=float)
    volumes=np.asarray(main_volumes,dtype=float)+np.asarray(side_volumes,dtype=float)
    if x1.shape!=x2.shape or x1.ndim!=2 or molar.shape!=(len(x1),2) or volumes.shape!=molar.shape:
        raise ValueError('Inconsistent component matrices, fractions or volumes')
    if not all(np.isfinite(a).all() for a in [x1,x2,molar,volumes]):raise ValueError('Nonfinite aggregation inputs')
    if np.any(molar<0) or not np.allclose(molar.sum(axis=1),1,atol=1e-12,rtol=0):raise ValueError('Invalid mole fractions')
    if np.any(volumes<=0):raise ValueError('Component total volumes must be positive')
    weights=molar*volumes;weights/=weights.sum(axis=1,keepdims=True)
    return molar[:,:1]*x1+molar[:,1:]*x2,weights[:,:1]*x1+weights[:,1:]*x2,weights
