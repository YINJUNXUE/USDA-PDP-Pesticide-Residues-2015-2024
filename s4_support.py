from s4_base import *
from pdp3_logistic import fit,estimable
from threadpoolctl import threadpool_limits
from datetime import datetime
from zoneinfo import ZoneInfo

def run():
 m=pd.read_parquet(s1/'Main_analysis_cohort.parquet',columns=['sample_key','is_import','stratum','season','claim','claim_model','site_cluster','commodity','commodity_name','lab_support',*keys])
 ledger=pd.read_parquet(unique(s3,'模型样本账本.parquet')).set_index('sample_key').loc[m.sample_key]
 assert m.sample_key.is_unique and ledger.index.is_unique
 summary=[]; cells=[]; losses=[]
 for target,s in [('Full',m)]+[(k,m[ledger[k].to_numpy()]) for k in keys]:
  for name,extra in [('Season',['season']),('Recorded claim',['claim']),('Season and recorded claim',['season','claim']),('Season and model claim',['season','claim_model'])]:
   t=s.groupby(['stratum',*extra,'is_import'],dropna=False).size().unstack(fill_value=0).rename(columns={0:'Domestic',1:'Imported'}); both=t.min(axis=1)>0
   sparse=both & (t.min(axis=1)<5)
   f=t.assign(target=target,partition=name,both=both,sparse=sparse).reset_index()
   cells.append(f)
   r=dict(target=target,partition=name,cells=len(t),shared_cells=int(both.sum()),one_origin_cells=int((~both).sum()),sparse_shared=int(sparse.sum()))
   for c in t.columns:
    n=int(t[c].sum());in_n=int(t.loc[both,c].sum())
    r.update({c+'_N':n,c+'_shared':in_n,c+'_shared_pct':100*in_n/n,c+'_unsupported':n-in_n})
   summary.append(r)
   z=f[~f.both].groupby('stratum')[['Domestic','Imported']].sum().reset_index()
   losses.append(z.assign(total=z.Domestic+z.Imported,target=target,partition=name).sort_values('total',ascending=False))
 summ=pd.DataFrame(summary);csv(summ,AUD/'Support_summary.csv'); csv(pd.concat(cells),AUD/'Support_cells.csv'); csv(pd.concat(losses),AUD/'Unsupported_by_commodity_year.csv')
 target=m[ledger.common_ge2.to_numpy()]; supported=target.groupby(['stratum','season','claim_model']).is_import.transform('nunique').eq(2)
 note=AUD/'Protocol_amendment_01.md'
 if not note.exists():
  write(note,f"""# 共同支撑限定复核登记
登记时间 {datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}。登记时仅已汇总支持结构。冻结共现 Model 2 中 {int((~supported).sum()):,}/{len(target):,} 份样本在实际建模的商品年度×季节×三分类产品声明中缺乏另一产地。缺口集中于若干商品年度且两来源不均，相对原主结果的幅度，无法忽略。
一次性限定复核只针对主要共现结局。在原模型账本内保留两产地均存在的观测组合，按原规则再去除恒定结局商品年度层；沿用原 Model 2、站点聚簇 CR1、预测均值及区间方法。保留所有稀疏但双来源的层。无方向或显著性条件，披露任何结果。新目标以限定样本为准。PTV 分支披露外推规模，既往主次估计均保持冻结。""")
 d=estimable(target[supported],['common_ge2'])
 with threadpool_limits(limits=1): result=fit(d,'common_ge2','Model 2','Restricted to observed origin overlap',include_lab=False).result
 assert result['status']=='OK'
 result.update(pre_constant_n=int(supported.sum()),post_constant_loss=int(supported.sum()-len(d)))
 csv(pd.DataFrame([result]),AUD/'Restricted_M2.csv');print(summ.to_string(index=False));print(result)
if __name__=='__main__':run()
