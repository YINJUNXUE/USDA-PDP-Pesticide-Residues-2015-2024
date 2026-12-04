"""Run the locked Step 3 protocol without modifying any upstream artifact."""
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import f as f_distribution, t
from threadpoolctl import threadpool_limits

from pdp12_common import S2DIRS,log_at
from pdp23_common import DIR3,KEYS,LABELS,csv_write,frozen,json_read,json_write,now,paths,sha
from pdp3_logistic import Fit,crude,estimable,fit,paired_change
from pdp_step2 import depop,ptv_detail
from pdp_step2b import cohort_summary
from pdp_step12_verify import independent_model


def group_summary(d):
    rows=[]
    for origin,f in [('Overall',d),*list(d.groupby('origin_group'))]:
        for var in ['commodity','category','year','season','claim','single_lab']:
            for value,count in f[var].value_counts(dropna=False).items():
                name=f.commodity_name[f.commodity.eq(value)].iloc[-1] if var=='commodity' else str(value)
                rows.append(dict(origin=origin,characteristic=var,level=str(value),label=name,n=count,denominator=len(f),rate=count/len(f)))
        for var in ['common_ge1','common_ge2','common_ge3','common_ge5','ptv_any','ptv_exceed','ptv_nt','ptv_both','common_ptv_any','common_ptv_x','common_ptv_v','common_ptv_both']:
            events=int(f[var].sum())
            rows.append(dict(origin=origin,characteristic='outcome',level=var,label=LABELS.get(var,var),n=events,denominator=len(f),rate=events/len(f)))
    numerical=[]
    for name,g in [('Overall',d),*list(d.groupby('origin_group'))]:
        for col in ['codes_100','n_codes_B_common']:
            x=g[col]
            numerical.append(dict(origin=name,variable=col,n=x.size,min=x.min(),q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75),max=x.max(),
                                  mean=x.mean(),sd=x.std(ddof=1)))
    return pd.DataFrame(rows),pd.DataFrame(numerical)


def direct(d,y,label):
    assert d[y].notna().all() and d.groupby('stratum').is_import.nunique().eq(2).all()
    cells=d.groupby(['stratum','is_import'])[y].agg(['size','sum']).rename(columns={'size':'group_n','sum':'events'}).reset_index()
    cells['rate']=cells.events/cells.group_n
    cells['weight']=cells.groupby('stratum').group_n.transform('sum')/len(d)
    assert np.allclose(cells.groupby('is_import').weight.sum(),1)
    cells['weighted_rate']=cells.rate*cells.weight
    pl=cells.groupby('is_import').weighted_rate.sum()
    x=d[['stratum','is_import','site_cluster',y]].merge(cells,on=['stratum','is_import'],validate='many_to_one')
    x['if']=x.weight*(x[y].astype(float)-x.rate)/x.group_n
    c=x.groupby(['site_cluster','is_import'])['if'].sum().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0)
    g=len(c); correction=np.sqrt(g/(g-1)); crit=t.ppf(.975,g-1)
    assert abs(c[0].sum())<1e-12 and abs(c[1].sum())<1e-12
    d0,d1=pl.iloc[0],pl.iloc[1]; rd=d1-d0
    rd_if=(c[1]-c[0])*correction; se=np.linalg.norm(rd_if)
    h0,h1=crit*correction*np.linalg.norm(c[0]),crit*correction*np.linalg.norm(c[1])
    row=dict(id='S9',label=label,outcome=y,status='OK',n=len(d),strata=d.stratum.nunique(),commodities=d.commodity.nunique(),clusters=g,
        n_dom=int(d.is_import.eq(0).sum()),n_imp=int(d.is_import.eq(1).sum()),events_dom=int(d.loc[d.is_import.eq(0),y].sum()),
        events_imp=int(d.loc[d.is_import.eq(1),y].sum()),dom_prob=d0,imp_prob=d1,rd=rd,rd_se=se,rd_lo=rd-crit*se,rd_hi=rd+crit*se,
        dom_lo=max(0,d0-h0),dom_hi=min(1,d0+h0),imp_lo=max(0,d1-h1),imp_hi=min(1,d1+h1),weights='Observed joint stratum shares, conditioned on weights')
    return Fit(row,rd_if),cells.assign(outcome=y,target=label)


def joint_fit(m):
    selected=[]; rows=[]
    for code,f in m.groupby('commodity',sort=True):
        z=estimable(f,['common_ge2']); full=f.is_import.value_counts().reindex([0,1],fill_value=0)
        count=z.groupby('is_import').common_ge2.agg(['size','sum']).reindex([0,1],fill_value=0)
        failures=[]
        if count['size'].min()<50: failures.append('origin n <50')
        if count['sum'].min()<5 or (count['size']-count['sum']).min()<5: failures.append('origin positives or negatives <5')
        if z.site_cluster.nunique()<8: failures.append('site clusters <8')
        if not failures: selected.append(z)
        rows.append(dict(commodity=code,commodity_name=f.commodity_name.iloc[-1],n_dom_full=full.loc[0],n_imp_full=full.loc[1],
             n_dom=count.loc[0,'size'],n_imp=count.loc[1,'size'],events_dom=count.loc[0,'sum'],events_imp=count.loc[1,'sum'],
             strata=z.stratum.nunique(),clusters=z.site_cluster.nunique(),eligible=not failures,reason=' / '.join(failures)))
    elig=pd.DataFrame(rows)
    selected=pd.concat(selected,ignore_index=True)
    joint=fit(selected,'common_ge2','Model 2','Origin × commodity',include_lab=False,interaction=True)
    q=selected.commodity.nunique()-1; g=selected.site_cluster.nunique()
    w=dict(status='NOT ESTIMABLE',q_expected=q,df_num=q,df_denom=g-1,clusters=g,model_n=len(selected),commodity_n=q+1,
           null='All origin-by-commodity coefficients are zero on logit scale',covariance='State × site CR1',reference_commodity=sorted(selected.commodity.unique())[0])
    if joint.covariance is None:
        w['reason']=joint.result['reason']
    else:
        cc=[k for k in joint.coefficients.index if k.startswith('import_x_')]
        cov=joint.covariance.loc[cc,cc].to_numpy(); ev=linalg.eigvalsh(cov)
        rank=int(np.linalg.matrix_rank(cov)); condition=float(ev[-1]/ev[0]) if ev[0]>0 else np.nan
        w.update(q_observed=len(cc),cov_rank=rank,cov_min_eigenvalue=ev[0],cov_max_eigenvalue=ev[-1],cov_condition=condition)
        if len(cc)==rank==q and ev[0]>0 and condition<=1e12 and g>q:
            b=joint.coefficients.loc[cc].to_numpy()
            chi=float(b@linalg.solve(cov,b,assume_a='pos'))
            w.update(status='OK',reason='',wald_chisq_form=chi,F=chi/q,p_value=float(f_distribution.sf(chi/q,q,g-1)))
        else:
            w['reason']='Frozen full-rank, covariance conditioning or cluster condition not satisfied'
    return elig,selected,joint,pd.DataFrame(joint.strata_margins),pd.DataFrame([w])


def model_row_failed(d,y,id,label,reason,model='Model 2'):
    events=d.groupby('is_import')[y].sum().reindex([0,1],fill_value=0)
    nums=d.is_import.value_counts().reindex([0,1],fill_value=0)
    return dict(id=id,label=label,outcome=y,model=model,status='NOT ESTIMABLE',reason=reason,n=len(d),strata=d.stratum.nunique(),
       commodities=d.commodity.nunique(),clusters=d.site_cluster.nunique(),n_dom=int(nums[0]),n_imp=int(nums[1]),events_dom=int(events[0]),events_imp=int(events[1]))


def serial(df):
    return json.loads(df.to_json(orient='records',force_ascii=False,double_precision=13))


@threadpool_limits.wrap(limits=1)
def analyses(s1,a,b,out,lock,start):
    m=pd.read_parquet(s1/'Main_analysis_cohort.parquet')
    prior=pd.read_csv(a/S2DIRS[2]/'递进Logistic与标准化.csv')
    assert m.sample_key.is_unique and len(m)==lock['expected']['main']
    assert m.site_cluster.nunique()==lock['expected']['site_clusters']
    m['partial_ge2']=m.n_partial_identity_common.ge(2)
    defs={k:estimable(m,[k]) for k in KEYS}
    shared=estimable(m,KEYS)
    assert len(shared)==lock['expected']['shared_n']
    bases={k+' model':d for k,d in defs.items()}|{'S10 shared':shared}
    ledger=m[['sample_key','year','commodity','stratum','site_cluster','single_lab','is_import']].copy()
    for k,d in defs.items():ledger[k]=ledger.sample_key.isin(d.sample_key)
    ledger['S10_shared']=ledger.sample_key.isin(shared.sample_key)
    all_cov=[]; coefs=[]; diagnostic=[]; prim=[]; sec=[]; sens=[]; align=[]; refit_siteyear=[]; contrast=[]; sens_bases=[]
    def record(fit_,ident,result_list=None,save_cov=False):
        row=dict(id=ident,**fit_.result)
        diagnostic.append(row)
        if result_list is not None: result_list.append(row)
        if save_cov and fit_.covariance is not None:
            v=fit_.covariance.rename_axis('term_i').rename_axis('term_j',axis=1).stack().rename('covariance').reset_index()
            all_cov.append(v.assign(id=ident,outcome=row['outcome'],model=row['model']))
            coefs.append(fit_.coefficients.rename_axis('term').rename('estimate').reset_index().assign(id=ident,outcome=row['outcome'],model=row['model']))
        return fit_
    for y,d in defs.items():
        assert y=='common_ge2' or depop(d,y,len(m))
        for model in ['Model 0','Model 1','Model 2']:
            fm=record(fit(d,y,model,LABELS[y],include_lab=False),'Primary',prim,save_cov=model=='Model 2')
            if fm.result['status']!='OK':
                raise ValueError(f'A required main model failed: {fm.result}')
            old=prior.loc[(prior.outcome.eq(y))&(prior.model.eq(model))].iloc[0]
            for k in ['n','n_dom','n_imp','events_dom','events_imp','strata','rd','rd_lo','rd_hi']:
                if not np.isclose(old[k],fm.result[k],rtol=0,atol=1e-10):
                    raise ValueError(f'Model reproduction mismatch for {y}, {model}, {k}')
        yearly=d.assign(site_cluster=d.site_cluster+'_'+d.year.astype(str))
        record(fit(yearly,y,'Model 2','State × site × release year',include_lab=False),'Cluster QA',refit_siteyear)
    for y in ['ptv_nt','common_ptv_v']:
        d=estimable(m,[y]);ledger[y]=ledger.sample_key.isin(d.sample_key)
        if depop(d,y,len(m)):
            for model in ['Model 0','Model 1','Model 2']:
                record(fit(d,y,model,LABELS[y],include_lab=False),'PTV subtype',sec)
        else:
            row=model_row_failed(d,y,'PTV subtype',LABELS[y],'Prespecified PTV gate: n coverage below 90% or inadequate events/strata')
            diagnostic.append(row);sec.append(row)
    logging.info('Nine main models reproduced. Running aligned, commodity and sensitivity estimates.')
    for y in KEYS:
        events=shared.groupby('is_import')[y].sum()
        assert y=='common_ge2' or (events.min()>=20 and shared.stratum.nunique()>=30)
        record(fit(shared,y,'Model 2',LABELS[y],include_lab=False),'S10',align)
    elig,joined,joint,commodity,w=joint_fit(m)
    assert elig.eligible.sum()==lock['expected']['joint_goods']
    ledger['commodity_interaction']=ledger.sample_key.isin(joined.sample_key)
    record(joint,'Interaction',save_cov=True)
    
    def sensitivity(id,y,base,target,gate=False):
        status=base.index.nunique()==len(base)
        assert status
        ledger[target]=ledger.sample_key.isin(base.sample_key)
        sens_bases.append(dict(id=id,target=target,outcome=y,n=len(base),strata=base.stratum.nunique(),commodities=base.commodity.nunique(),
                              events_dom=int(base.loc[base.is_import.eq(0),y].sum()),events_imp=int(base.loc[base.is_import.eq(1),y].sum())))
        if gate and not depop(base,y,len(m)):
            row=model_row_failed(base,y,id,target,'Prespecified PTV support gate not met')
            sens.append(row);diagnostic.append(row)
            return Fit({k:v for k,v in row.items() if k!='id'})
        return record(fit(base,y,'Model 2',target,include_lab=False),id,sens)

    natural=[('S1','actual_ge2',m,'S1_actual'),('S2','p95_ge2',m[m.in_panel95],'S2_95'),('S3','lod_ge2',m,'S3_lod'),
             ('S5','np_ge2',m[m.in_np],'S5_np'),('S5','no_mp_ge2',m[m.in_no_mp],'S5_no_mp'),('S6','partial_ge2',m,'S6_identity'),
             ('S7','common_ge2',m[m.boundary.eq('')],'S7_without_boundary'),
             *[('S8',f'common_ge{x}',m,f'S8_ge{x}') for x in (1,3,5)]]
    for k,y,base,target in natural:
        sensitivity(k,y,estimable(base,[y]),target)
    lab=m[m.lab_support].copy(); lab['stratum']=lab.stratum+'_'+lab.single_lab
    for y in KEYS:
        sensitivity('S4',y,estimable(lab,[y]),'S4_lab_'+y,gate=y!='common_ge2')
    pair_specs=[('S1+S3','ABC',m,['actual_ge2','common_ge2','lod_ge2']),('S2','strict_vs_95',m[m.in_panel95],['common_ge2','p95_ge2']),
          ('S5','NP_and_P',m[m.in_np&m.in_no_mp],['common_ge2','np_ge2','no_mp_ge2']),('S6','identity',m,['common_ge2','partial_ge2']),
          ('S8','thresholds',m,['common_ge2','common_ge1','common_ge3','common_ge5'])]
    for id,short,base,outcomes in pair_specs:
        d=estimable(base,outcomes)
        d1={y:sensitivity(id,y,d,f'{short}_paired_{y}') for y in outcomes}
        for y in outcomes[1:]:
            contrast.append(dict(id=id,group=short,**paired_change(d1[outcomes[0]],d1[y],y+' minus '+outcomes[0])))
        if short=='ABC':
            contrast.append(dict(id=id,group=short,**paired_change(d1['common_ge2'],d1['lod_ge2'],'lod_ge2 minus common_ge2')))
    direct_rows=[]; cells=[]; dir_compare=[]
    for y in KEYS:
        f1,c1=direct(m,y,'Complete 130-stratum cohort')
        f2,c2=direct(defs[y],y,'Endpoint-estimable strata, renormalized')
        direct_rows.extend([f1.result,f2.result]);cells.extend([c1,c2]);
        shift=paired_change(f1,f2,'Estimable-stratum direct minus full direct')
        shift['n_full']=f1.result['n'];shift['n_restricted']=f2.result['n'];shift.pop('n',None)
        dir_compare.append(dict(outcome=y,**shift))
    poptab=pd.DataFrame([cohort_summary(m,'Full')]+[cohort_summary(d,k)|dict(excluded=len(m)-len(d),excluded_strata=m.stratum.nunique()-d.stratum.nunique()) for k,d in bases.items()])
    removed=pd.read_csv(b/'恒定结局排除层与分组事件.csv')
    old_fails=pd.read_csv(a/S2DIRS[-1]/'v1.0_首次拟合留档'/'递进Logistic与标准化.csv').query('model=="Model 2"').assign(id='Historical Step 2A + lab')
    first,counts=group_summary(m)
    crud=pd.DataFrame([dict(target='Full cohort',**crude(m,y,'Full cohort')) for y in KEYS+['common_ge1','common_ge3','common_ge5']]+
                       [dict(target='Endpoint Model 0 target',**crude(d,y,'Same target as Models 0–2')) for y,d in defs.items()])
    parts,combinations,pareto,ptv_commodity=ptv_detail(s1,m)
    all_diagnostics=pd.concat([pd.DataFrame(diagnostic),old_fails],ignore_index=True,sort=False)
    independent=[]
    for y in KEYS:
        r=next(row for row in prim if row['outcome']==y and row['model']=='Model 2')
        independent_model(m,ledger,y,r)
        independent.append(dict(outcome=y,n=r['n'],rd=r['rd'],rd_lo=r['rd_lo'],rd_hi=r['rd_hi'],check='Independent statsmodels GLM, CR1 and delta',status='PASS'))
    for row in diagnostic:
        if row['status']=='OK':
            assert row['converged'] and row['cov_psd'] and row['rank']==row['cov_dim'] and row['clusters']>=4 and 0<=row['dom_prob']<=1 and 0<=row['imp_prob']<=1
            assert row['rd_lo']<=row['rd']<=row['rd_hi']
    packs=[{'Table1_样本构成与事件':first,'Table1_检测项目分布':counts,'完整与同目标粗率':crud},
           {'九项递进估计':pd.DataFrame(prim),'跨结局共同目标':pd.DataFrame(align),'分析目标与事件':poptab},
           {'总体Wald检验':w,'商品标准化明细':commodity,'商品支持与排除':elig},
           {'直接标准化结果':pd.DataFrame(direct_rows),'直接标准化分层权重':pd.concat(cells,ignore_index=True),'恒定层影响':pd.DataFrame(dir_compare),
             '敏感性模型':pd.DataFrame(sens),'敏感性配对差':pd.DataFrame(contrast),'敏感性模型目标':pd.DataFrame(sens_bases),'站点年份区间替代':pd.DataFrame(refit_siteyear)},
           {'PTV互斥分类及差值':parts,'PTV亚型调整':pd.DataFrame(sec),'PTV商品项目贡献':combinations,'PTV集中度':pareto,'商品产地样本PTV':ptv_commodity},
           {'全部模型诊断及历史失败':all_diagnostics,'恒定结局层排除':removed,'主要模型独立复算':pd.DataFrame(independent)}]
    for name,pack in zip(DIR3,packs):
        for k,d in pack.items(): csv_write(d,out/name/(k+'.csv'))
    ledger.to_parquet(out/DIR3[5]/'模型样本账本.parquet',index=False)
    pd.concat(all_cov).to_parquet(out/DIR3[5]/'主要及交互模型聚簇协方差.parquet',index=False)
    csv_write(pd.concat(coefs),out/DIR3[5]/'主要及交互模型系数.csv')
    done=now()
    status={key:serial(df) for key,df in dict(primary=pd.DataFrame(prim),aligned=pd.DataFrame(align),populations=poptab,
         crude=crud,commodity=commodity,wald=w,sens=pd.DataFrame(sens),contrasts=pd.DataFrame(contrast),
         direct=pd.DataFrame(direct_rows),direct_compare=pd.DataFrame(dir_compare),ptv=parts,ptv_subtype=pd.DataFrame(sec),
         pareto=pareto,cluster_qa=pd.DataFrame(refit_siteyear),ptv_top=combinations[(combinations.scope=='Any origin overall')&(combinations.type=='All annotations')].head(8)).items()}
    status.update(frozen_at=lock['frozen_at'],started=start,finished=done,quality='PASS',expected=lock['expected'],
        diagnostic_rows=len(all_diagnostics),diagnostic_ok=int(all_diagnostics.status.eq('OK').sum()),finite_cov_replications=len(independent),
        s6_n_codes_changed=int(m.n_codes_B_common.ne(m.n_partial_identity_common).sum()),
        s6_n_endpoint_changed=int(m.common_ge2.ne(m.partial_ge2).sum()))
    json_write(out/DIR3[-1]/'Step3结果摘要.json',status)
    logging.info('Step 3 complete: %s diagnostics, Wald %s, independent checks %s',len(all_diagnostics),w.status.iloc[0],len(independent))


def main():
    _,_,s1,a,b,out=paths()
    lock=frozen(b);start=now()
    assert start>lock['frozen_at']
    for f in DIR3: (out/f).mkdir(parents=True,exist_ok=True)
    log_at(out/DIR3[-1]/'Step3运行.log')
    logging.info('Step 3 primary fit begins at %s after verified freeze at %s',start,lock['frozen_at'])
    module_files=[Path(__file__),Path(__file__).with_name('pdp3_logistic.py'),Path(__file__).with_name('pdp23_common.py')]
    json_write(out/DIR3[-1]/'运行环境.json',dict(started=start,platform=platform.platform(),python=sys.version,executable=sys.executable,
        packages={p:version(p) for p in ['numpy','scipy','pandas','pyarrow','duckdb','statsmodels','threadpoolctl','openpyxl']},
        execution_code={p.name:sha(p) for p in module_files}))
    analyses(s1,a,b,out,lock,start)


if __name__=='__main__':
    main()
