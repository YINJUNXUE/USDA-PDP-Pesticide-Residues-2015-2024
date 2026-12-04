"""Render the three publication figures from the frozen figure CSVs."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
font = 'Arial'
font_manager.findfont(font, fallback_to_default=False)
plt.rcParams.update({'font.family':font, 'font.size':9, 'pdf.fonttype':42,
                     'axes.unicode_minus':True, 'axes.linewidth':.65, 'savefig.facecolor':'white'})
ink, blue, orange = '#19262E','#23587A','#9B4F1D'

def fmt(x, digits=2):
    return f'{x:+.{digits}f}'.replace('-', '−') if x else f'{0:.{digits}f}'

def effect(row, digits):
    return f'{fmt(row.rd*100,digits)} ({fmt(row.rd_lo*100,digits)} to {fmt(row.rd_hi*100,digits)})'

def flow(data):
    n=data.set_index('Stage').N
    fig, ax=plt.subplots(figsize=(7.2,5.5))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    x, w, sx, sw = .297,.52,.782,.365
    yy=[.908,.727,.546,.346]
    hh=[.098,.098,.098,.135]
    labels=[f'Food monitoring samples\n{n.Food:,}',f'Fresh produce candidates\n{n.Fresh:,}',
            f'Samples with known, nonmixed origin\n{n["Known origin"]:,}',
            f'Main analytical cohort  {n.Main:,}\nDomestic {n.Domestic:,}    Imported {n.Imported:,}\n{n.Commodities} commodities · {n["Commodity-years"]} commodity-year strata']
    texts=[]
    def box(cx,cy,width,height,label,primary=False):
        patch=Rectangle((cx-width/2,cy-height/2),width,height,facecolor='white',
                        edgecolor=blue if primary else ink,lw=1.05 if primary else .75,zorder=2)
        ax.add_patch(patch)
        t=ax.text(cx,cy,label,ha='center',va='center',color=ink,fontsize=9.7 if primary else 9.25,
                  fontweight='bold' if primary else 'normal',linespacing=1.26,zorder=3)
        texts.append((patch,t))
    def arrow(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=.85,color=ink,
                    shrinkA=0,shrinkB=0,mutation_scale=8))
    exclusions=[f'Excluded {n.Food-n.Fresh:,}\nOutside the fresh produce definition',
                f'Excluded {n["Unknown or mixed"]:,}\nUnknown or mixed origin',
                f'Excluded {n["No opposite origin"]:,}\nCommodity-year without both origins']
    for i,(y,h,label) in enumerate(zip(yy,hh,labels)):
        box(x,y,w,h,label,i==3)
        if i<3:
            end=yy[i+1]+hh[i+1]/2
            branch=(y-h/2+end)/2
            arrow((x,y-h/2),(x,end))
            arrow((x,branch),(sx-sw/2,branch))
            box(sx,branch,sw,.088,exclusions[i])
    ax.text(.5,.224,'Outcome-specific regression samples',ha='center',va='center',fontweight='bold',color=ink)
    ax.plot([x,x],[yy[-1]-hh[-1]/2,.182],color=ink,lw=.85)
    ax.plot([.181,.819],[.182,.182],color=ink,lw=.85)
    for xx,k,label in zip([.181,.5,.819],['common_ge2','ptv_any','common_ptv_any'],
                          ['Co-occurrence','Any PTV\nActual panel','Any PTV\nStrict common panel']):
        arrow((xx,.182),(xx,.131))
        box(xx,.078,.296,.106,f'{label}\n{n[k]:,}',True)
    # Opaque text background keeps the branch stem readable above and below the heading.
    
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for patch,t in texts:
        box_bounds=patch.get_window_extent(renderer)
        text_bounds=t.get_window_extent(renderer)
        assert box_bounds.x0+4<text_bounds.x0<text_bounds.x1<box_bounds.x1-4
        assert box_bounds.y0+3<text_bounds.y0<text_bounds.y1<box_bounds.y1-3
    assert n.Fresh-n['Unknown or mixed']==n['Known origin']
    assert n['Known origin']-n['No opposite origin']==n.Main==n.Domestic+n.Imported
    return fig

def forest(ax, limits, yy, ticks):
    ax.set(xlim=limits,ylim=yy,yticks=[],xticks=ticks)
    ax.axvline(0,color='#555555',lw=.8,ls='--',zorder=1)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(axis='x',labelsize=8.6,length=3,pad=3)
    ax.set_axisbelow(True)

def dot(ax,row,y,kind=0):
    color,marker=[(blue,'o'),(orange,'D'),('#444444','s')][kind]
    x=row.rd*100
    ax.errorbar(x,y,xerr=[[x-row.rd_lo*100],[row.rd_hi*100-x]],fmt=marker,
                ms=4.2,lw=1,color=color,capsize=2,mfc='white' if kind==2 else color,mew=.85,zorder=3)

def methods(data):
    fig=plt.figure(figsize=(7.45,5.2))
    panels=[]
    def panel(part,bottom,height,title):
        ax=fig.add_axes([.432,bottom,.295,height])
        panels.append(ax)
        n=len(part)
        forest(ax,(-7.5,4.1),(-.65,n-.43),[-6,-4,-2,0,2,4])
        top=bottom+height
        fig.text(.035,top+16/(5.2*72),title,fontsize=11.2,fontweight='bold',va='bottom')
        for xp,lab,ha in [(.035,'Estimation method','left'),(.412,'Target N','right'),
                          (.750,'Difference (95% CI), pp','left')]:
            fig.text(xp,top+4/(5.2*72),lab,ha=ha,va='bottom',fontsize=8.6,fontweight='bold')
        coord=ax.get_yaxis_transform()
        for index,row in enumerate(part.itertuples(index=False)):
            y=n-index-1
            label=row.method
            if title.startswith('B'):
                label=('Actual' if row.outcome=='ptv_any' else 'Strict')+' · '+label
            kind=1 if row.method.startswith('Direct') else 2 if row.method in ['Common LOD','Limited identity grouping','Within laboratory'] else 0
            dot(ax,row,y,kind)
            for xp,txt,ha in [(.035,label,'left'),(.412,f'{row.n:,}','right'),
                               (.750,effect(row,3 if kind==1 and title.startswith('A') else 2),'left')]:
                ax.text((xp-.432)/.295,y,txt,transform=coord,va='center',ha=ha,fontsize=8.55)
    a=data[data.outcome=='common_ge2'].set_index('method',drop=False).loc[
        ['Model 0','Model 1','Model 2','Direct, estimable strata','Direct, full cohort',
         'Common LOD','Within laboratory','Limited identity grouping']]
    b=data[data.outcome!='common_ge2'].iloc[[0,2,1,3,4]]
    panel(a,.527,.367,'A   Residue co-occurrence')
    panel(b,.133,.258,'B   Any presumptive tolerance violation')
    fig.text(.58,.036,'Probability difference, imported minus domestic (percentage points)',
             ha='center',fontsize=9)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    x1,w1=panels[0].get_window_extent(renderer).bounds[::2]
    x2,w2=panels[1].get_window_extent(renderer).bounds[::2]
    assert abs(x1-x2)<1 and abs(w1-w2)<1
    return fig

def commodities(data):
    fig=plt.figure(figsize=(7.45,9.45))
    ax=fig.add_axes([.416,.081,.305,.863])
    forest(ax,(-35,30),(-.75,39.75),[-30,-20,-10,0,10,20,30])
    cols=[(.034,'Commodity','left'),(.312,'Domestic','right'),(.397,'Imported','right'),
          (.743,'Adjusted difference (95% CI), pp','left')]
    for xp,lab,ha in cols:
        fig.text(xp,.961,lab,ha=ha,fontsize=8.5,fontweight='bold',va='bottom')
    tr=ax.get_yaxis_transform()
    y=39
    for category,part in data.groupby('category',sort=False):
        ax.text((.034-.416)/.305,y,'A   Fresh fruit' if category=='Fresh fruit' else 'B   Fresh vegetables',
                transform=tr,va='center',fontweight='bold',fontsize=9.6)
        y-=1
        for row in part.sort_values('commodity_name').itertuples(index=False):
            dot(ax,row,y)
            texts=[row.commodity_name,f'{row.n_dom:,}',f'{row.n_imp:,}',effect(row,2)]
            for (xp,_,ha),txt in zip(cols,texts):
                ax.text((xp-.416)/.305,y,txt,ha=ha,va='center',transform=tr,fontsize=8.55)
            y-=1
    assert y==-1 and len(data)==38
    fig.text(.561,.027,'Adjusted probability difference, imported minus domestic (percentage points)',
             ha='center',fontsize=9)
    return fig

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).parent/'frozen_figure_data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preview',type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    figures=[]
    for i,plot in enumerate([flow,methods,commodities],1):
        d=pd.read_csv(a.source/f'Figure{i}.csv',float_precision='round_trip')
        fig=plot(d)
        figures.append(fig)
        for ext,dpi in [('pdf',300),('tiff',600),('png',300)]:
            extra={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
            fig.savefig(a.output/f'Figure{i}_FINAL.{ext}',dpi=dpi,**extra)
    if a.preview:
        with PdfPages(a.preview) as pdf:
            for fig in figures:pdf.savefig(fig)
    for fig in figures:plt.close(fig)

if __name__=='__main__':main()


