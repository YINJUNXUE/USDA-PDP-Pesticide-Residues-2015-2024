from s4_data import *
import shutil
sheets={};panelnames={};foot={};chunks={}
def add(k,title,d,note='',per=25):
 sheets[k]=d.reset_index(drop=True);panelnames[k]=title;foot[k]=note;chunks[k]=per
 csv(sheets[k],SRC/(k+'.csv'))
def simple(d,mp):return d[list(mp)].rename(columns=mp)
m=pd.read_parquet(s1/'Main_analysis_cohort.parquet',columns=['stratum','commodity','commodity_name','season','claim','is_import',*keys])
coverage=pan.merge(m[['stratum','commodity_name']].drop_duplicates(),on='stratum',validate='one_to_one').sort_values(['commodity','year'])
coverage['commodity_name']=coverage.commodity_name+' ('+coverage.commodity+')'
for k in keys:coverage[k]=coverage.stratum.map(m.groupby('stratum')[k].nunique()).eq(1).map({True:'Yes',False:'No'})
add('S1A','Commodity-year coverage and endpoint constancy',simple(coverage,{'commodity_name':'Commodity','year':'Year','n_dom':'Domestic','n_imp':'Imported','codes_100':'Strict codes','codes_95':'95% codes',keys[0]:'Co-occ. constant',keys[1]:'Actual PTV constant',keys[2]:'Strict PTV constant'}),'All listed commodity-years include both origins. “Constant” denotes a homogeneous sample outcome. Strict and 95% are pointwise coverage criteria within each origin.',27)
support=pd.read_csv(AUD/'Support_summary.csv')
def ptcount(n,N):return f'{int(n):,} ({100*n/N:.2f})'
suprows=[]
targlabel={'Full':'Full cohort',**ynames}
for _,j in support.iterrows():
 suprows.append([targlabel[j.target],j.partition,j.cells,j.shared_cells,j.one_origin_cells,j.sparse_shared,ptcount(j.Domestic_shared,j.Domestic_N),ptcount(j.Imported_shared,j.Imported_N)])
 for metric in ['cells','shared_cells','one_origin_cells','sparse_shared','Domestic_shared','Imported_shared','Domestic_unsupported','Imported_unsupported','Domestic_shared_pct','Imported_shared_pct']:
  record(f'S1-{j.target}-{j.partition}-{metric}',metric,j.partition,j.target,j.Domestic_N+j.Imported_N,j.Domestic_N,j.Imported_N,j[metric],None,None,'percent' if metric.endswith('pct') else 'count',rel(AUD/'Support_summary.csv'),j.name+2,'Table S1','Recorded claim has five categories. Model claim has three.')
add('S1B','Support across season and product claim',pd.DataFrame(suprows,columns=['Target','Partition','Cells','Shared','Single origin','Sparse shared','Domestic in support, n (%)','Imported in support, n (%)']),'Each partition also includes commodity and release year. A sparse shared cell contains both origins and fewer than five samples in the smaller group. Percentages use origin-specific target denominators.',18)
loss=pd.read_csv(AUD/'Unsupported_by_commodity_year.csv')
top=loss[(loss.target=='Full')&(loss.partition=='Season and recorded claim')].head(10).copy();top['Commodity']=top.stratum.str.split('_').str[0].map(info.set_index('commodity').commodity_name)
add('S1C','Largest unsupported sample counts in the joint partition',simple(top,{'Commodity':'Commodity','stratum':'Commodity-year','Domestic':'Domestic','Imported':'Imported','total':'Total'}),'Full cohort, season and recorded claim within commodity-year. All cells and all affected commodity-years are archived.')
lab=t1raw[t1raw.characteristic=='single_lab'].pivot(index='level',columns='origin',values='n').reset_index()
add('S1D','Testing laboratory distribution',simple(lab,{'level':'Laboratory','Overall':'All samples','Domestic':'Domestic','Imported':'Imported'}),'Published laboratory codes.')
exc=read('商品支持与排除').query('eligible==False')
exdf=simple(exc,{'commodity_name':'Commodity','n_dom':'Domestic','n_imp':'Imported','events_dom':'Domestic events','events_imp':'Imported events','clusters':'Sites','reason':'Excluded because'})
add('S1E','Commodity interaction eligibility exclusions',exdf,'Eligibility uses the estimable commodity-year sample. Table S4 refers to this same exclusion panel.',20)
def orci(j):return f'{j.OR:.3f} ({j.OR_lo:.3f} to {j.OR_hi:.3f})'
def modelsheet(d,withor=True):
 a=[]
 for _,j in d.iterrows():
  label=ynames.get(j.outcome,{'ptv_nt':'Any no tolerance, actual','common_ptv_v':'Any no tolerance, strict'}.get(j.outcome,j.outcome))
  a.append([label,j.model,int(j.n),int(j.events_dom),int(j.events_imp),int(j.strata),int(j.clusters),orci(j) if withor and j.status=='OK' else '—',fmt(100*j.rd)+' ('+ci(j)+')' if j.status=='OK' else 'Not estimable'])
 return pd.DataFrame(a,columns=['Outcome','Model','N','Events D','Events I','Strata','Sites','OR (95% CI)','Difference, pp (95% CI)'])
modelnote='D = domestic. I = imported. OR = origin odds ratio. CI = confidence interval. pp = percentage points, imported minus domestic. Events are observed within the named target.'
add('S2A','Progressive model estimates',modelsheet(pr),modelnote)
aligned=read('跨结局共同目标');alt=read('站点年份区间替代')
add('S2B','Models on the common three-endpoint target',modelsheet(aligned),modelnote+' Each endpoint is fitted separately.')
add('S2C','Alternative clustering by state, site and release year',modelsheet(alt).rename(columns={'Sites':'Site-years'}),modelnote)
diagn=read('全部模型诊断及历史失败');fail=diagn[diagn.status!='OK'].copy()
fail['Outcome']=fail.outcome.map({**ynames,'ptv_nt':'No tolerance, actual','common_ptv_v':'No tolerance, strict'})
fail['Reason']=fail.reason.apply(lambda x:'Separation' if x=='separation' else 'Prespecified PTV support gate')
fail['N']=fail.n.astype('Int64')
add('S2D','Failed fits and estimability decisions',simple(fail,{'id':'Analysis','Outcome':'Outcome','N':'N','Reason':'Reason'}),'Laboratory fixed effects in the earlier specification produced separation. Within-laboratory models require dual-origin variable strata. Standard PTV gates require ≥90% coverage, ≥20 events per origin and ≥30 eligible strata.')
ind=read('主要模型独立复算');di=pr.query("model=='Model 2'").merge(ind[['outcome','status']],on='outcome',suffixes=('','_check'))
add('S2E','Primary model diagnostics and independent verification',pd.DataFrame({'Outcome':di.outcome.map(ynames),'Iterations':di.iterations,'Design rank':di['rank'],'Covariance rank':di.cov_rank,'Condition number':di.information_condition.round(1),'Separation':di.separation,'Independent GLM':di.status_check}),'Independent generalized linear model (GLM), CR1 covariance and delta-method margins. Coefficients and covariance matrices are archived with the formal analysis.')
def slabel(j):
 m={'actual_ge2':'Actual panel ≥2','p95_ge2':'95% panel ≥2','lod_ge2':'Common LOD ≥2','np_ge2':'Include NP','no_mp_ge2':'Exclude NP and P','partial_ge2':'Limited identity grouping',**ynames}
 if j.id=='S7':return 'Remove boundary commodities'
 if j.id=='S4':return 'Within laboratory, '+m[j.outcome]
 return m.get(j.outcome,j.outcome.replace('common_ge','Strict panel ≥'))
srows=[]
for _,j in sens.iterrows():
 group='Paired: '+j.label.split('_paired')[0].replace('_',' ') if '_paired' in j.label else 'Own eligible target'
 srows.append([j.id,slabel(j),group,int(j.n),fmt(j.rd*100) if j.status=='OK' else '—',ci(j) if j.status=='OK' else '—',j.status])
rest=pd.read_csv(AUD/'Restricted_M2.csv',float_precision='round_trip').iloc[0]
srows.append(['Step 4','Joint support, co-occurrence','Overlap only',int(rest.n),fmt(rest.rd*100),ci(rest),'OK'])
point('S3-overlap',rest,'Model 2, dual-origin joint cells','Overlap only',rel(AUD/'Restricted_M2.csv'),'Table S3','Sensitivity on a restricted monitored population.')
add('S3A','Outcome definition and measurement sensitivity',pd.DataFrame(srows,columns=['Analysis','Definition','Target','N','Difference (pp)','95% CI (pp)','Status']),'LOD = limit of detection. NP = marginal-performance nondetection. P = marginal-performance quantitation flag. Paired rows within each family use identical samples. See S2D for failures.',16)
paired=read('敏感性配对差')
contrast_labels={'common_ge2':'strict ≥2','actual_ge2':'actual ≥2','lod_ge2':'common LOD ≥2','p95_ge2':'95% panel ≥2','np_ge2':'include NP','no_mp_ge2':'exclude NP and P','partial_ge2':'limited grouping','common_ge1':'strict ≥1','common_ge3':'strict ≥3','common_ge5':'strict ≥5'}
def readable_contrast(x):return ' minus '.join(contrast_labels[k] for k in x.split(' minus '))
add('S3B','Changes in estimated differences on the same samples',pd.DataFrame({'Family':paired.group.replace({'strict_vs_95':'95% coverage','NP_and_P':'Performance flags','identity':'Identity grouping','thresholds':'Thresholds'}),'Contrast':paired.contrast.map(readable_contrast),'N':paired.n,'Change (pp)':paired.change.map(lambda x:fmt(100*x)),'95% CI (pp)':[f'{fmt(100*a)} to {fmt(100*b)}' for a,b in zip(paired.lo,paired.hi)]}),'Each contrast subtracts the second named estimate from the first. Intervals account for within-site pairing. ABC compares actual, strict common and strict common plus LOD outcomes.')
add('S4A','Exploratory commodity-specific model estimates',pd.DataFrame({'Commodity':goods.commodity_name,'N':goods.n,'Events D':goods.events_dom,'Events I':goods.events_imp,'Domestic N':goods.n_dom,'Imported N':goods.n_imp,'D (%)':(100*goods.dom_prob).round(2),'I (%)':(100*goods.imp_prob).round(2),'Difference (pp)':goods.rd.map(lambda x:fmt(100*x)),'95% CI (pp)':[ci(j) for _,j in goods.iterrows()]}),'The model estimates are standardized to each eligible commodity. See S1E for every excluded commodity and its support counts. Intervals are exploratory and pointwise.',20)
add('S4B','Strict common panel PTV categories',pt_table(pt[pt.scope=='Strict panel']),notes['Table3'].replace('Actual testing panel','Strict common panel'))
sub=read('PTV亚型调整')
add('S4C','Adjusted no-established-tolerance subtype',modelsheet(sub),modelnote+' The strict subtype failed its coverage gate.')
comb=read('PTV商品项目贡献')
csv(comb,SRC/'PTV_all_record_contributions.csv')
best=comb[(comb.scope=='Any origin overall')&(comb.type=='All annotations')].nlargest(10,'records')
add('S4D','Leading commodity–analytical code combinations',pd.DataFrame({'Commodity':best.commodity_name,'Code':best.code,'Analyte':best.code_label,'Records':best.records,'Distinct samples':best.independent_samples,'Share of records (%)':(best.share_records*100).round(2)}),'Ranked by historical PTV annotation records across both origins. A sample can contribute to several combinations.')
pare=read('PTV集中度').query("scope=='Any origin overall' and type=='All annotations'").copy()
add('S4E','Cumulative share of PTV annotation records',pd.DataFrame({'Leading combinations':pare.top_combinations,'Records':pare.ptv_records,'All records':pare.denominator_records,'Cumulative share (%)':(pare.ptv_record_share*100).round(2),'Distinct samples':pare.independent_samples}),'The denominator is the number of annotation records, pooled across both origins.')
for _,j in pr.iterrows():
 record('S2-OR-'+j.outcome+'-'+j.model[-1],j.outcome,j.model,'Endpoint-estimable',j.n,j.n_dom,j.n_imp,j.OR,j.OR_lo,j.OR_hi,'odds ratio',source(prname),j.name+2,'Table S2','Conditional origin odds ratio.')
for _,j in targets.iterrows():
 for col in ['samples','domestic','imported','commodities','strata','site_clusters']+[k+e for k in keys for e in ['_dom','_imp']]:
  record('DEN-'+j.target+'-'+col,col,'Target accounting',j.target,j.samples,j.domestic,j.imported,j[col],None,None,'count',ft,j.name+2,'Tables 1–2 | Figure 1 | S2','Observed counts within each target.')
for j in [*top.itertuples()]:
 record('S1-loss-'+j.stratum,'Unsupported observations','Joint recorded-claim partition',j.stratum,None,j.Domestic,j.Imported,j.total,None,None,'samples',rel(AUD/'Unsupported_by_commodity_year.csv'),'Full / Season and recorded claim / '+j.stratum,'Table S1','One-origin cells')
for _,j in pare.iterrows():
 record('S4-top-'+str(j.top_combinations),'PTV annotation share','Cumulative contribution','All recorded annotations',None,None,None,j.ptv_record_share*100,None,None,'percent',source('PTV集中度'),j.name+2,'Table S4','Records, not unique samples',Count=j.ptv_records,Record_denominator=j.denominator_records)
for _,j in support[support.partition.eq('Season and model claim')].iterrows():
 n=int(j.Domestic_N+j.Imported_N);unsupported=int(j.Domestic_unsupported+j.Imported_unsupported)
 record('S1-substitution-'+j.target,'Unsupported origin substitution','Observed model-coded joint cells',j.target,n,j.Domestic_N,j.Imported_N,100*unsupported/n,None,None,'percent',rel(AUD/'Support_summary.csv'),j.name+2,'Table S1','Absent alternative origin in joint cell',Count=unsupported)
record('S1-excluded','Excluded commodities','Frozen eligibility gates','Interaction',None,None,None,len(exc),None,None,'commodities',source('商品支持与排除'),'eligible=False','Table S1 | Table S4','Reasons preserved for each commodity.')
for _,j in paired.iterrows():
 record('S3-paired-'+str(j.name+1),j.contrast,'Paired change in standardized differences',j.group,j.n,None,None,100*j.change,100*j.lo,100*j.hi,'percentage points',source('敏感性配对差'),j.name+2,'Table S3','Paired site-cluster influence functions.')
rr=pd.DataFrame(reg);assert rr.Result_ID.is_unique;csv(rr,FREE/'FINAL_results_registry.csv')
def spec():
 def arr(d):return json.loads(d.to_json(orient='values',force_ascii=False))
 out={k:dict(title=titles[k],note=notes[k],columns=list(sources[k].columns),rows=arr(sources[k])) for k in titles}
 supplements={k:dict(title=panelnames[k],note=foot[k],columns=list(d.columns),rows=arr(d),per=chunks[k]) for k,d in sheets.items()}
 write(SRC/'Publication_tables.json',json.dumps({'main':out,'supp':supplements},ensure_ascii=False))
if __name__=='__main__':spec()

