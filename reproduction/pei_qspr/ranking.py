"""Training-only top-30 rankings with standardized Ridge coefficients."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from .filtering import TrainingDescriptorFilter

METHODS=('PCC','Mutual_Info','RF_importance','Ridge')

def fit_rankings(X,y,cfg,preferred):
    assert X.index.equals(y.index)
    filtered=TrainingDescriptorFilter(tuple(preferred)).fit(X)
    data=filtered.transform(X)
    scaler=StandardScaler().fit(data)
    scaled=scaler.transform(data)
    alphas=np.logspace(-4,6,cfg['ridge_alpha_points'])
    losses=[];splits=[]
    for a,b in KFold(cfg['ridge_folds'],shuffle=False).split(X):
        tr,va=X.index[a],X.index[b]
        local=TrainingDescriptorFilter(tuple(preferred)).fit(X.loc[tr])
        scale=StandardScaler().fit(local.transform(X.loc[tr]))
        xt=scale.transform(local.transform(X.loc[tr]));xv=scale.transform(local.transform(X.loc[va]))
        losses.append([mean_squared_error(y.loc[va],Ridge(alpha=float(alpha),solver='svd').fit(xt,y.loc[tr]).predict(xv)) for alpha in alphas])
        splits.append({'train':tr.tolist(),'validation':va.tolist(),'filter_fit_ids':local.fit_source_row_ids_,
                       'filter_kept':local.selected_features_,'scaler_mean':scale.mean_.tolist(),'scaler_scale':scale.scale_.tolist()})
    mse=np.mean(losses,axis=0)
    alpha=float(alphas[int(np.argmin(mse))])
    ridge=Ridge(alpha=alpha,solver='svd').fit(scaled,y)
    rf=RandomForestRegressor(n_estimators=cfg['rf_trees'],random_state=cfg['seed'],n_jobs=1).fit(scaled,y)
    scores={'PCC':data.corrwith(y).abs().fillna(0),
            'Mutual_Info':pd.Series(mutual_info_regression(scaled,y,random_state=cfg['seed']),index=data.columns),
            'RF_importance':pd.Series(rf.feature_importances_,index=data.columns),
            'Ridge':pd.Series(abs(ridge.coef_),index=data.columns)}
    rankings={m:sorted(data.columns,key=lambda f:(-float(scores[m][f]),-float(scores['PCC'][f]),f)) for m in METHODS}
    return {'fit_source_row_ids':X.index.tolist(),'filter_fit_ids':filtered.fit_source_row_ids_,
            'filter_kept':filtered.selected_features_,'filter_dropped':filtered.dropped_,
            'scaler_fit_ids':X.index.tolist(),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
            'rankings':rankings,'score_vectors':{m:s.to_dict() for m,s in scores.items()},
            'ridge_coefficients':dict(zip(data.columns,map(float,ridge.coef_))),
            'ridge_alpha':alpha,'ridge_alpha_grid':alphas.tolist(),'ridge_alpha_cv_mean_MSE':mse.tolist(),
            'ridge_alpha_splits':splits,
            'ranking_policy':'descending absolute standardized coefficient or method score; exact ties: absolute PCC, then descriptor name'}
