from s4_base import *
from math import isfinite
controls=read('Step0_controls',s1).set_index('指标')['复算']; exclusions=read('排除原因审计',s1)
pan=read('共同面板分层规模',s1); targets=read('分析目标与事件'); full=targets.iloc[0]
origins=['Overall','Domestic','Imported']
crname='完整与同目标粗率'; prname='九项递进估计'; dirname='直接标准化结果'; senname='敏感性模型';ptname='PTV互斥分类及差值'
cr,pr,direct,sens,pt=[read(n) for n in [crname,prname,dirname,senname,ptname]]
reg=[]; sources={}; titles={}; notes={}
def source(name,base=s3):
 p=unique(base,name+'.csv');return rel(p)
def record(ID,what,method,target,n,d,i,est,lo,hi,unit,file,row,loc,note,**extra):
 reg.append(dict(Result_ID=ID,Outcome=what,Analysis_method=method,Target_population=target,N=n,Domestic_N=d,Imported_N=i,Estimate=est,CI_lower=lo,CI_upper=hi,Unit=unit,Source_file=file,Source_row=str(row),Manuscript_location=loc.split('|')[0],Table_or_figure=loc,Interpretation_note=note,**extra))
def point(ID,row,method,target,file,loc,note):
 n=int(row.n_dom+row.n_imp);out=row.outcome if 'outcome' in row else row.commodity_name
 record(ID,out,method,target,n,int(row.n_dom),int(row.n_imp),row.rd*100,row.rd_lo*100,row.rd_hi*100,'percentage points',file,int(row.name)+2,loc,note,Domestic_probability_pct=row.dom_prob*100,Imported_probability_pct=row.imp_prob*100,Domestic_events=int(row.events_dom),Imported_events=int(row.events_imp),Strata=row.get('strata',full.strata),Clusters=row.clusters)
 return dict(id=ID,outcome=out,method=method,target=target,n=n,n_dom=int(row.n_dom),n_imp=int(row.n_imp),rd=row.rd,rd_lo=row.rd_lo,rd_hi=row.rd_hi,dom_prob=row.dom_prob,imp_prob=row.imp_prob)
t1raw=read('Table1_样本构成与事件'); num=read('Table1_检测项目分布')
T1=[]; t1cols=['Characteristic',*origins]
def line(*v):T1.append(list(v))
line('Samples, n',*(f'{v:,}' for v in [full.samples,full.domestic,full.imported]))
for key,label in [('category','Produce group'),('year','Release year'),('season','Collection season'),('claim','Recorded product claim')]:
 line(label,'','','')
 lv=t1raw[t1raw.characteristic.eq(key)]
 order=sorted(lv.level.unique()) if key!='season' else ['DJF','MAM','JJA','SON']
 for k in order:
  cells=[]
  for org in origins:
   z=lv[(lv.level==k)&(lv.origin==org)]
   if len(z):
    j=z.iloc[0]; n=int(j.n);den=int(j.denominator);rid=str(j.name+2)
   else:n=0;den=int(dict(zip(origins,[full.samples,full.domestic,full.imported]))[org]);rid=f'absent key {key}/{k}/{org}'
   cells.append(f'{n:,} ({100*n/den:.2f})')
   record(f'T1-{key}-{k}-{org}',k,'Sample share',org,den,None,None,100*n/den,None,None,'percent',source('Table1_样本构成与事件'),rid,'Table 1','Column percentage',Count=n)
  line(k,*cells)
line('Strict common panel, median (IQR)','','','')
for v,label in [('codes_100','Tested codes'),('n_codes_B_common','Positive codes')]:
 cells=[]
 for org in origins:
  j=num.query('variable==@v and origin==@org').iloc[0]
  cells.append(f'{j["median"]:g} ({j.q25:g}–{j.q75:g})')
  record(f'T1-{v}-{org}',v,'Median and quartiles',org,j.n,None,None,j['median'],None,None,'codes',source('Table1_检测项目分布'),j.name+2,'Table 1','Sample-weighted distribution',Q25=j.q25,Q75=j.q75)
 line(label,*cells)
line('Samples with endpoint, n (%)','','','')
for k in keys:
 cells=[]
 for org in origins:
  j=t1raw.query("characteristic=='outcome' and level==@k and origin==@org").iloc[0]
  cells.append(f'{j.n:,} ({100*j.rate:.2f})');record(f'T1-{k}-{org}',k,'Observed proportion',org,j.denominator,None,None,j.rate*100,None,None,'percent',source('Table1_样本构成与事件'),j.name+2,'Table 1','Monitored sample proportion',Count=j.n)
 line(ynames[k],*cells)
sources['Table1']=pd.DataFrame(T1,columns=t1cols)
titles['Table1']='Characteristics of domestic and imported fresh produce samples included in the analysis'
notes['Table1']='Values are n (%) within columns unless indicated. IQR = interquartile range. PTV = presumptive tolerance violation. DJF, MAM, JJA and SON denote December–February, March–May, June–August and September–November. No Claim describes the recorded label. Code counts use the strict common panel. The median weights individual samples.'
flow={}
def flowv(k,v,file,row):
 flow[k]=int(v);record('F1-'+k,k,'Sample selection or coverage','Monitored cohort',None,None,None,v,None,None,'count',file,row,'Figure 1 | Table 1 | S1','Unit follows the indicator')
fc=source('Step0_controls',s1);fx=source('排除原因审计',s1);ft=source('分析目标与事件');fp=source('共同面板分层规模',s1)
flowv('Food',controls.food,fc,'指标=food');flowv('Fresh',controls.fresh,fc,'指标=fresh')
for k,mask in [('Unknown or mixed',exclusions.exclusion.str.startswith('Unknown')),('No opposite origin',exclusions.exclusion.str.startswith('No opposite')),('Known origin',~exclusions.exclusion.str.startswith('Unknown'))]:flowv(k,exclusions[mask].samples.sum(),fx,'sum samples: '+','.join(map(str,exclusions[mask].index+2)))
for k,col in [('Main','samples'),('Domestic','domestic'),('Imported','imported'),('Commodities','commodities'),('Commodity-years','strata'),('Site clusters','site_clusters')]:flowv(k,full[col],ft,'2 / '+col)
for k in keys:flowv(k,targets[targets.target==k+' model'].iloc[0].samples,ft,'target='+k+' model')
for stat in ('median','min','max'):flowv('Panel '+stat,getattr(pan.codes_100,stat)(),fp,'codes_100 across commodity-years: '+stat)
assert flow['Food']>=flow['Fresh']==flow['Known origin']+flow['Unknown or mixed'] and flow['Known origin']==flow['Main']+flow['No opposite origin']
sources['Figure1']=pd.DataFrame(flow.items(),columns=['Stage','N'])
T2=[];tr=[];f2=[]
def append2(k,method,j,file,target,short,loc):
 id='T2-'+k+'-'+short; z=point(id,j,method,target,source(file),loc,'Imported minus domestic on the named target.');tr.append(z);prec=3 if k==keys[0] and 'Direct' in method else 2
 T2.append([ynames[k],method,f'{z["n"]:,}',f'{100*j.dom_prob:.2f}',f'{100*j.imp_prob:.2f}',fmt(100*j.rd,prec),ci(j,prec)])
 return z
for k in keys:
 loc='Table 2 | Figure 2'
 j=cr[(cr.scope=='Full cohort')&(cr.outcome==k)].iloc[0];append2(k,'Crude, full cohort',j,crname,'Full cohort','crude','Table 2')
 for _,j in pr[pr.outcome==k].iterrows():
  z=append2(k,j.model,j,prname,'Endpoint-estimable',j.model[-1],loc if k==keys[0] or j.model=='Model 2' else 'Table 2')
  if k==keys[0] or j.model=='Model 2':f2.append(z)
 for _,j in direct[direct.outcome==k].iterrows():
  complete=j.label.startswith('Complete');method='Direct, '+('full cohort' if complete else 'estimable strata')
  z=append2(k,method,j,dirname,'Full cohort' if complete else 'Endpoint-estimable','full' if complete else 'estimable',loc if k==keys[0] or complete else 'Table 2')
  if k==keys[0] or complete:f2.append(z)
for k,y,label in [('S3','lod_ge2','Common LOD'),('S4','common_ge2','Within laboratory'),('S6','partial_ge2','Limited identity grouping'),('S4','ptv_any','Within laboratory')]:
 j=sens[(sens.id==k)&(sens.outcome==y)&~sens.label.str.contains('paired')].iloc[0]
 z=point(f'F2-{k}-{y}',j,label,'Sensitivity-specific',source(senname),'Figure 2 | Table S3','Model 2 sensitivity on its eligible cohort');z['outcome']=keys[1] if y=='ptv_any' else keys[0];f2.append(z)
sources['Figure2']=pd.DataFrame(f2);sources['Table2_numeric']=pd.DataFrame(tr)
sources['Table2']=pd.DataFrame(T2,columns=['Outcome','Method','N','Domestic (%)','Imported (%)','Difference (pp)','95% CI (pp)'])
titles['Table2']='Crude and standardized origin-associated differences in residue co-occurrence and presumptive tolerance violations'
notes['Table2']='Differences are imported minus domestic in percentage points (pp). CI = confidence interval. PTV = presumptive tolerance violation. Model 0 includes origin alone. Model 1 adds commodity-by-release-year intercepts. Model 2 also includes collection season and product claim. Each model averages predictions over its endpoint-specific sample. Constant-outcome strata are omitted from all three models for that endpoint. Direct estimates weight observed stratum-specific probabilities by pooled sample shares in the indicated target. Intervals use state-by-site clusters and t critical values, with a sandwich delta method for models and fixed-weight influence functions for direct estimates.'
cats=['No PTV','Exceedance only','No established tolerance only','Both types','Any PTV','Any exceedance','Any no established tolerance']
def pt_table(block,main=False):
 arr=[]
 for (_,j),label in zip(block.iterrows(),cats):
  if main:point('T3-'+j.outcome,j,'Crude category difference','Full cohort',source(ptname),'Table 3','First four categories mutually exclusive. Last two summaries overlap.')
  arr.append([label,f'{j.events_dom:,} ({100*j.dom_prob:.2f})',f'{j.events_imp:,} ({100*j.imp_prob:.2f})',fmt(100*j.rd),ci(j)])
 return pd.DataFrame(arr,columns=['PTV category','Domestic n (%)','Imported n (%)','Difference (pp)','95% CI (pp)'])
sources['Table3']=pt_table(pt[pt.scope=='Actual panel'],True)
titles['Table3']='Types and distribution of presumptive tolerance violations by sample origin'
notes['Table3']=f'Actual testing panel. Domestic N = {full.domestic:,} and imported N = {full.imported:,}. PTV = presumptive tolerance violation. Differences are imported minus domestic in percentage points (pp), with state-by-site clustered 95% confidence intervals (CI). The first four rows partition samples. Any PTV and the two inclusive subtype totals summarize overlapping groups. Categories describe historical annotations.'
goods=read('商品标准化明细'); info=pd.read_parquet(s1/'Main_analysis_cohort.parquet',columns=['commodity','commodity_name','category']).drop_duplicates('commodity')
goods=goods.merge(info[['commodity','category']],on='commodity',validate='one_to_one').sort_values(['category','commodity_name'])
sources['Figure3']=goods
for _,j in read('商品标准化明细').iterrows():point('F3-'+j.commodity,j,'Commodity-specific adjusted difference',j.commodity_name,source('商品标准化明细'),'Figure 3 | Table S4','Exploratory absolute contrast within commodity.')
wald=read('总体Wald检验').iloc[0]
for col in ['F','df_num','df_denom','p_value','model_n','clusters','commodity_n']:
 record('F3-joint-'+col,'Origin by commodity','Joint Wald test','Eligible commodities',wald.model_n,None,None,wald[col],None,None,col,source('总体Wald检验'),2,'Figure 3 | Table S4','Joint test of interaction on logit scale.')
for col in ['min','max','positive','negative']:
 val={'min':100*goods.rd.min(),'max':100*goods.rd.max(),'positive':sum(goods.rd>0),'negative':sum(goods.rd<0)}[col]
 record('F3-range-'+col,col,'Commodity point estimates','Interaction sample',wald.model_n,None,None,val,None,None,'pp' if col in ['min','max'] else 'commodities',source('商品标准化明细'),'all rows: '+col,'Figure 3 | Table S4','Exploratory distribution')
for k,d in sources.items():csv(d,SRC/(k+'.csv'))

