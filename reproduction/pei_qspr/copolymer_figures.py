"""Figures 8, 9, 11 and 12 for the final full-Dataset-1 GPR."""
import numpy as np
import pandas as pd
import os
import shutil
import tempfile
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib import font_manager
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from .common import ROOT,RESULTS,FIGURES,read,load,save,score
from .figures import save_figure

COLORS={'PEI 0':'black','PEI P':'red','PEI B':'blue','PEI D':'green','PEI F':'purple'}

def draw_series(ax,d,title,ylim,xlabel):
    d=d.sort_values('mol_%_2');x=d['mol_%_2'].to_numpy();y=d.Tg.to_numpy();p=d.path3_mean_C.to_numpy();s=d.path3_latent_std_C.to_numpy()
    ax.set_axisbelow(True);ax.grid(True,ls='--',color='gray',alpha=.6)
    ax.fill_between(x,p-1.96*s,p+1.96*s,color='#5DADE2',alpha=.35,label='95% interval',zorder=1)
    ax.fill_between(x,p-s,p+s,color='#E74C3C',alpha=.25,label='±1 std',zorder=2)
    ax.scatter(x,p,marker='s',s=45,label='Predicted Tg',color='tab:blue',zorder=4)
    ax.scatter(x,y,marker='o',s=45,label='Experimental Tg',color='tab:red',zorder=5)
    ax.plot(x,p,lw=1.5,color='tab:blue',alpha=.7,zorder=3);ax.plot(x,y,lw=1.5,color='tab:red',alpha=.7,zorder=3)
    ax.set(title=title,xlabel=xlabel,ylabel='Glass transition temperature Tg (°C)',xlim=(-10,110),ylim=ylim)
    m=score(y,p);text=f'MAE = {m["MAE_C"]:.1f} °C\n95% interval coverage = {100*np.mean(abs(y-p)<=1.96*s):.1f}%\n±1 std coverage = {100*np.mean(abs(y-p)<=s):.1f}%'
    ax.text(.97,.05,text,transform=ax.transAxes,ha='right',va='bottom',bbox=dict(boxstyle='round',facecolor='white',alpha=.85))

def figure8():
    d=read(RESULTS/'validation/predictions.csv');definitions=load(ROOT/'data/dataset2_series.json')
    fig,axes=plt.subplots(1,2,figsize=(14,6));metrics=[];samples=[]
    for ax,definition in zip(axes,definitions):
        s=d.loc[d.Source.str.strip().eq(definition['Source'])&d.smiles_1.eq(definition['smiles_1'])&d.smiles_2.eq(definition['smiles_2'])].copy()
        assert len(s)==10
        s['series']=definition['series'];samples.append(s)
        p=s.path3_mean_C.to_numpy();std=s.path3_latent_std_C.to_numpy();y=s.Tg.to_numpy()
        lo=min(y.min(),(p-1.96*std).min());hi=max(y.max(),(p+1.96*std).max());pad=.2*(hi-lo)
        draw_series(ax,s,definition['series'],(lo-pad,hi+pad),definition['x_axis_label'])
        metrics.append({'series':definition['series'],'n':len(s),**score(y,p),'coverage_95_pct':100*np.mean(abs(y-p)<=1.96*std),'coverage_1std_pct':100*np.mean(abs(y-p)<=std)})
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.03))
    fig.tight_layout();save_figure(fig,'figure8_dataset2_series')
    from .common import write
    write(RESULTS/'validation/series_metrics.csv',pd.DataFrame(metrics));write(RESULTS/'validation/series_predictions.csv',pd.concat(samples,ignore_index=True))

def structure_image():
    parent=load(RESULTS/'design/parent_structure.json');mol=Chem.MolFromSmiles(parent['SMILES']);assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    font=font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold'))
    path=FIGURES/'figure9_parent_structure.png'
    # RDKit's font loader uses narrow paths on Windows. A relative ASCII name
    # preserves the requested font even when the project path contains Unicode.
    font_cache=Path(tempfile.gettempdir())/'ridge35-drawing-fonts';font_cache.mkdir(exist_ok=True)
    copied=font_cache/'DejaVuSans-Bold.ttf'
    if not copied.exists():shutil.copyfile(font,copied)
    previous=Path.cwd()
    try:
        os.chdir(font_cache)
        drawer=rdMolDraw2D.MolDraw2DCairo(4800,1600)
        opt=drawer.drawOptions();opt.bondLineWidth=9;opt.fixedFontSize=100;opt.fontFile=copied.name
        drawer.DrawMolecule(mol);drawer.FinishDrawing();path.write_bytes(drawer.GetDrawingText())
        svg=rdMolDraw2D.MolDraw2DSVG(2400,800);opt=svg.drawOptions();opt.bondLineWidth=4.5;opt.fixedFontSize=50;opt.fontFile=copied.name
        svg.DrawMolecule(mol);svg.FinishDrawing();(FIGURES/'figure9_parent_structure.svg').write_text(svg.GetDrawingText(),encoding='utf-8')
    finally:os.chdir(previous)
    save(RESULTS/'design/structure_drawing.json',{'raster_size':[4800,1600],'raster_bond_width':9,'raster_atom_font_size':100,'atom_font_weight':'bold','font_file_name':__import__('pathlib').Path(font).name,'svg_bond_width':4.5,'svg_atom_font_size':50})
    return plt.imread(path)

def waterfall_values(ax,local,base):
    for t in list(ax.texts):t.remove()
    order=local.loc[local.SHAP_C.abs().sort_values(ascending=False).index]
    effects=order.head(9).SHAP_C.tolist()+[float(order.iloc[9:].SHAP_C.sum())];end=float(base+local.SHAP_C.sum())
    for y,effect in zip(range(9,-1,-1),effects):
        start=end-effect;ax.text((start+end)/2,y,f'{effect:+.2f}'.replace('-','−'),ha='center',va='center',color='white',fontsize=10);end=start

def direction_arrows(fig,ax,local,directions):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();labels=ax.get_yticklabels()
    order=local.loc[local.SHAP_C.abs().sort_values(ascending=False).index].head(9)
    for y,(_,r) in zip(range(9,0,-1),order.iterrows()):
        direction=directions.loc[directions.feature.eq(r.feature),'direction'].iloc[0]
        if direction not in ('increase','decrease'):continue
        rowlabels=[t for t in labels if t.get_text() and abs(t.get_position()[1]-y)<.001]
        left=min(t.get_window_extent(renderer).x0 for t in rowlabels)
        x=fig.transFigure.inverted().transform((left,0))[0]-.012
        yy=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
        fig.text(x,yy,'↑' if direction=='increase' else '↓',fontsize=24,fontweight='bold',color='#3673c8',ha='center',va='center')

def figure9():
    import shap
    out=RESULTS/'design';local=read(out/'local_shap_values.csv');meta=load(out/'parent_prediction.json');directions=read(out/'descriptor_directions.csv').fillna({'direction':''})
    samples=read(RESULTS/'homopolymer/tables/shap_sample_features.csv');values=read(RESULTS/'homopolymer/tables/shap_values.csv').to_numpy()
    explanation=shap.Explanation(values=local.SHAP_C.to_numpy(),base_values=meta['SHAP_base_C'],data=local.feature_value.to_numpy(),feature_names=local.feature.tolist())
    structure=structure_image()
    fig=plt.figure(figsize=(22,13.5));bee=fig.add_axes([.185,.075,.30,.85]);plt.sca(bee)
    with warnings.catch_warnings():
        # This panel uses explicit axes; its positions are retained below.
        warnings.filterwarnings('ignore',message='This figure includes Axes that are not compatible with tight_layout.*',category=UserWarning)
        shap.summary_plot(values,samples,max_display=20,show=False,plot_size=None,rng=np.random.default_rng(43))
    bee.set_xlabel('SHAP value (impact on predicted Tg, °C)',fontsize=12);bee.tick_params(axis='both',labelsize=11)
    bee.set_title('(a) Training-set SHAP — top 20 descriptors',fontsize=14,pad=20)
    axmol=fig.add_axes([.54,.735,.44,.21]);axmol.imshow(structure);axmol.axis('off');axmol.set_title('(b) PEI 0 repeating unit',fontsize=14,pad=8)
    wf=fig.add_axes([.77,.105,.21,.51]);plt.sca(wf);shap.plots.waterfall(explanation,max_display=10,show=False)
    fig.set_size_inches(22,13.5);wf.tick_params(axis='both',labelsize=11);waterfall_values(wf,local,meta['SHAP_base_C'])
    fig.text(.755,.675,'(c) Local SHAP and descriptor directions',ha='center',fontsize=14)
    fig.text(.755,.645,'Blue arrows: changes expected to increase predicted Tg',ha='center',fontsize=11,color='#3673c8')
    direction_arrows(fig,wf,local,directions);save_figure(fig,'figure9_parent_design')

def series_name(name):return 'PEI 0' if name=='PEI 0' else name.rsplit(' ',1)[0]

def figure12(data):
    d=data.copy();d['series']=d['name'].map(series_name)
    fig,(tax,ax)=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.05,1]});tax.axis('off')
    rows=[];previous=None
    for _,r in d.iterrows():
        label=r.series if r.series!=previous else '';rows.append([label,str(int(r['mol_%_2'])),f'{r.Tg:.1f}']);previous=r.series
    t=tax.table(cellText=rows,colLabels=['PEI series','Comonomer molar\nfraction (%)','Tg (°C)'],loc='center',cellLoc='center',colWidths=[.3,.42,.28],bbox=[0,0,1,1])
    t.auto_set_font_size(False);t.set_fontsize(12)
    for (r,c),cell in t.get_celld().items():
        cell.visible_edges='horizontal';cell.set_linewidth(.5)
        if r==0:cell.set_text_props(weight='bold');cell.set_height(.12)
        elif c==0:cell.set_text_props(color=COLORS[d.iloc[r-1].series],weight='bold')
    for s in ['PEI P','PEI B','PEI D','PEI F','PEI 0']:
        part=d.loc[d.series.eq(s)];ax.scatter(part['mol_%_2'],part.Tg,label=s,color=COLORS[s],s=65,alpha=.85)
    ax.set(xlabel='Molar fraction of comonomer (%)',ylabel='Experimental Tg (°C)',xlim=(-1.5,31.5),ylim=(215,249));ax.grid(alpha=.35);ax.set_axisbelow(True);ax.legend(loc='upper left')
    fig.tight_layout();save_figure(fig,'figure12_experimental_tg')

def point_labels(ax,frame,column):
    fig=ax.figure;fig.canvas.draw();renderer=fig.canvas.get_renderer();occupied=[];border=ax.get_window_extent(renderer)
    xy=ax.transData.transform(np.column_stack([frame.Tg,frame[column]]));points=[Bbox.from_bounds(x-4,y-4,8,8) for x,y in xy]
    candidates=[(-5,5,'right'),(5,5,'left'),(-5,-12,'right'),(5,-12,'left'),(-5,15,'right'),(5,15,'left'),(-5,-22,'right'),(5,-22,'left'),(-15,25,'right'),(15,25,'left'),(-15,-32,'right'),(15,-32,'left'),(-5,35,'right'),(5,35,'left')]
    for _,r in frame.iterrows():
        ann=ax.annotate(r['name'],(r.Tg,r[column]),xytext=(0,0),textcoords='offset points',fontsize=8,va='bottom',alpha=.9,zorder=5);best=None
        for dx,dy,ha in candidates:
            ann.set_position((dx,dy));ann.set_ha(ha);bb=ann.get_window_extent(renderer).expanded(1.05,1.15);overlap=0
            for other in occupied+points:
                intersection=Bbox.intersection(bb,other)
                if intersection is not None:overlap+=intersection.width*intersection.height
            outside=max(0,border.x0-bb.x0)+max(0,bb.x1-border.x1)+max(0,border.y0-bb.y0)+max(0,bb.y1-border.y1)
            cost=overlap+1000*outside+.02*(dx*dx+dy*dy)
            if best is None or cost<best[0]:best=(cost,dx,dy,ha,bb)
        _,dx,dy,ha,bb=best;ann.set_position((dx,dy));ann.set_ha(ha);occupied.append(bb)
        if abs(dx)+abs(dy)>20:ax.annotate('',(r.Tg,r[column]),xytext=(dx,dy),textcoords='offset points',arrowprops=dict(arrowstyle='-',color='gray',alpha=.5,lw=.5),zorder=2)

def experimental_parity(ax,d,path,ylim):
    col='path1_exp_parent_C' if path==1 else 'path3_mean_C';d=d.sort_values('Tg',kind='stable');y=d.Tg.to_numpy();p=d[col].to_numpy()
    ax.set_axisbelow(True);ax.grid(True,ls='--',color='gray',alpha=.6)
    if path==3:
        s=d.path3_latent_std_C.to_numpy();ax.errorbar(y,p,yerr=1.96*s,fmt='none',ecolor='#5DADE2',elinewidth=2.2,alpha=.45,capsize=3,zorder=1)
        ax.errorbar(y,p,yerr=s,fmt='none',ecolor='tab:red',elinewidth=2,alpha=.4,capsize=3,zorder=2)
    ax.scatter(y,p,s=35,c=d['name'].map(series_name).map(COLORS),zorder=3)
    ax.set(xlim=(200,260),ylim=ylim,xlabel='True Tg (°C)',ylabel='Predicted Tg (°C)');ax.plot([200,260],[200,260],'k--',lw=1.2,zorder=0)
    ax.set_title('Path 1: experimental Tg of PEI 0' if path==1 else 'Path 3: total-volume descriptor aggregation',fontsize=12)
    m=score(y,p);text=f'MAE = {m["MAE_C"]:.1f} °C'
    if path==3:text+=f'\n95% interval coverage = {100*np.mean(abs(y-p)<=1.96*s):.1f}%\n±1 std coverage = {100*np.mean(abs(y-p)<=s):.1f}%'
    ax.text(.97,.05,text,transform=ax.transAxes,ha='right',va='bottom',bbox=dict(boxstyle='round',facecolor='white',alpha=.8),zorder=6);point_labels(ax,d,col)

def figure13():
    data=read(RESULTS/'experimental/predictions.csv');figure12(data);limits={}
    for path,col in [(1,'path1_exp_parent_C'),(3,'path3_mean_C')]:
        p=data[col].to_numpy();s=data.path3_latent_std_C.to_numpy() if path==3 else np.zeros(len(data))
        lo=min(data.Tg.min(),(p-1.96*s).min());hi=max(data.Tg.max(),(p+1.96*s).max());pad=.12*(hi-lo);limits[path]=(lo-pad,hi+pad)
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    for ax,path in zip(axes,(1,3)):experimental_parity(ax,data,path,limits[path])
    fig.tight_layout();save_figure(fig,'figure13_experimental_validation')

def run():
    figure8();figure9();figure13()
