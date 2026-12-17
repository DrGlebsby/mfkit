"""Publication figures using the manuscript and notebook plotting styles."""
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,FIGURES,read,write,load,save,score

def save_figure(fig,stem):
    FIGURES.mkdir(parents=True,exist_ok=True);(FIGURES/'previews').mkdir(exist_ok=True)
    fig.savefig(FIGURES/'previews'/f'{stem}.png',dpi=120,bbox_inches='tight')
    for ext in ['png','pdf','svg']:fig.savefig(FIGURES/f'{stem}.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
def histogram(ax,values,title,alpha=.5):
    ax.hist(values,bins=50,color='skyblue',edgecolor='black',alpha=alpha)
    ax.set(xlabel='Tg (°C)',ylabel='Count',title=title);ax.grid(axis='y',linestyle='--',alpha=.7)
def draw_dml():
    effects=read(RESULTS/'homopolymer/tables/causal_effects.csv');col='scaled_effect_dTg_per_1std'
    selected=effects.loc[effects[col].abs().nlargest(10).index].sort_values(col)
    fig,ax=plt.subplots(figsize=(8,6));ax.barh(selected.feature,selected[col],edgecolor='black')
    ax.axvline(0,color='black',linewidth=1);ax.set(xlabel='Estimated causal effect (ΔTg, °C)',title='Top 10 features by causal effect (scaled by std)')
    ax.grid(axis='x',linestyle='--',alpha=.6);fig.tight_layout();save_figure(fig,'figure3_dml_top10')
def draw_figure7(frame):
    """Style from PEI.ipynb cell after the validation-parity markdown heading."""
    y=frame.Tg.to_numpy();p=frame.path3_mean_C.to_numpy();s=frame.path3_latent_std_C.to_numpy()
    order=np.argsort(y);yt,yp,ys=y[order],p[order],s[order]
    fig,ax=plt.subplots(figsize=(8,8));ax.set_axisbelow(True)
    ax.grid(True,which='major',linestyle='--',color='gray',alpha=.6)
    ax.errorbar(yt,yp,yerr=1.96*ys,fmt='none',ecolor='#5DADE2',elinewidth=2.2,alpha=.9,capsize=3,zorder=1)
    ax.scatter(yt,yp,s=35,color='black',zorder=3)
    # Keep the notebook styling while showing the full uncertainty extents.
    lo=min(yt.min(),(yp-1.96*ys).min());hi=max(yt.max(),(yp+1.96*ys).max());pad=.05*(hi-lo)
    lo-=pad;hi+=pad
    ax.plot([lo,hi],[lo,hi],linestyle='--',color='black',linewidth=1.2,zorder=0)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
    ax.set_xlabel('True glass transition temperature Tg (°C)');ax.set_ylabel('Predicted Tg (°C)')
    m=score(y,p);cov95=100*np.mean(abs(y-p)<=1.96*s)
    text=f'$R^2$ = {m["R2"]:.3f}\nMAE = {m["MAE_C"]:.1f} °C\n95% interval coverage = {cov95:.1f}%'
    ax.text(.97,.05,text,transform=ax.transAxes,ha='right',va='bottom',bbox=dict(boxstyle='round',facecolor='white',alpha=.8))
    fig.tight_layout();save_figure(fig,'figure7_dataset2_total_volume')
def run():
    logging.getLogger('fontTools').setLevel(logging.WARNING)
    plt.rcdefaults();plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    homo=RESULTS/'homopolymer';selection=RESULTS/'selection';validation=RESULTS/'validation'
    y=read(RESULTS/'preparation/target.csv').Tg_C
    draw_dml()
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    parity_frames=[read(homo/f'predictions/GPR_{part}.csv') for part in ['train','test']]
    extrema=np.concatenate([a for d in parity_frames for a in [d.Tg_true_C.to_numpy(),(d.Tg_pred_C-1.96*d.latent_std_C).to_numpy(),(d.Tg_pred_C+1.96*d.latent_std_C).to_numpy()]])
    shared_lo=float(extrema.min());shared_hi=float(extrema.max());shared_pad=.05*(shared_hi-shared_lo)
    for ax,part,title in zip(axes,['train','test'],['Train set','Test set']):
        d=read(homo/f'predictions/GPR_{part}.csv');std=d.latent_std_C
        ax.errorbar(d.Tg_true_C,d.Tg_pred_C,yerr=1.96*std,fmt='none',capsize=2,alpha=.45,ecolor='gray',elinewidth=1,zorder=1)
        ax.scatter(d.Tg_true_C,d.Tg_pred_C,s=28,alpha=.75,edgecolors='black',linewidths=.4,zorder=2)
        lo,hi,pad=shared_lo,shared_hi,shared_pad
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',linewidth=1,color='black')
        ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),title=title,xlabel='True Tg (°C)',ylabel='Predicted Tg (°C)');ax.grid(True,alpha=.4)
        m=score(d.Tg_true_C,d.Tg_pred_C);coverage=100*np.mean(abs(d.Tg_true_C-d.Tg_pred_C)<=1.96*std)
        ax.text(.05,.95,f'$R^2$ = {m["R2"]:.3f}\nMAE = {m["MAE_C"]:.1f}\nCoverage = {coverage:.2f}%',transform=ax.transAxes,va='top',bbox=dict(boxstyle='round',facecolor='white',alpha=.8,edgecolor='gray'))
    fig.tight_layout();save_figure(fig,'figure4_gpr_train_test')
    import shap
    values=read(homo/'tables/shap_values.csv').to_numpy();samples=read(homo/'tables/shap_sample_features.csv')
    for n,stem in [(11,'figure5_shap_top11')]:
        shap.summary_plot(values,samples,feature_names=list(samples.columns),plot_type='dot',max_display=n,show=False,plot_size=(8,7.5 if n==11 else 12),rng=np.random.default_rng(43))
        plt.xlabel('SHAP value (impact on model output, °C)');fig=plt.gcf();fig.tight_layout();save_figure(fig,stem)
    d=read(ROOT/'data/Dataset_2.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));histogram(axes[0],y,'Dataset 1');histogram(axes[1],d.Tg,'Dataset 2')
    fig.tight_layout();save_figure(fig,'figure2_combined_distributions')
    predictions=read(validation/'predictions.csv');metrics=read(validation/'metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4));pos=np.arange(3)
    for ax,col,label in zip(axes,['R2','MAE_C'],['R²','MAE (°C)']):
        ax.bar(pos,metrics[col],edgecolor='black',color=['#8bb8d0','#5f99bc','#2d6d96']);ax.set_xticks(pos,['Path 1','Path 2','Path 3']);ax.set_ylabel(label);ax.grid(axis='y',ls='--',alpha=.3)
    fig.tight_layout();save_figure(fig,'figure6_aggregation_comparison')
    draw_figure7(predictions)
    from .copolymer_figures import run as draw_copolymers
    draw_copolymers()
    save(FIGURES/'manifest.json',{'formats':['png','pdf','svg'],'PNG_dpi':600,
        'per_figure_png_dpi':{'figure10_dmpnn_parent_myerson':400},
        'figure7_style':'PEI.ipynb validation parity function','uncertainty':'latent posterior standard deviation',
        'figures':sorted(p.stem for p in FIGURES.glob('*.png') if p.stem!='figure9_parent_structure'),
        'structure_assets':['figure9_parent_structure.png','figure9_parent_structure.svg'],'global_SHAP_top':11,'final_model_training_structures':1213})
    print('Publication figures saved in '+str(FIGURES),flush=True)
