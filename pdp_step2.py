"""Execute the registered exploratory USDA PDP Step 2A analyses."""
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import logging
import platform
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pdp12_common import ORIGINS,S1DIRS,S2DIRS,csv_write,json_read,json_write,log_at,paths,workbook
from pdp_logistic import Fit,crude,estimable,fit,paired_change


def gate_check(s1,s2):
    a=json_read(s1/S1DIRS[-1]/'Step1质量关卡.json')
    b=json_read(s2/S2DIRS[0]/'方案登记.json')
    plan=s2/S2DIRS[0]/'Step2A_预验证统计方案.md'
    if a['status']!='PASS' or b['source_cohort']!=a['fingerprints'] or b['timestamp']<a['timestamp']:
        raise ValueError('Step 1 pass gate and registered v1.0 plan required')
    amendment_path=s2/S2DIRS[0]/'方案修订登记_v1.1.json'
    amendment=json_read(amendment_path) if amendment_path.exists() else None
    expected=[(plan,b['sha256']),*((s1/key,h) for key,h in a['fingerprints'].items())]
    if amendment:
        if amendment['original_sha256']!=b['sha256'] or amendment['source_cohort']!=a['fingerprints'] or amendment['timestamp']<b['timestamp']:
            raise ValueError('Amendment does not reference original pre-model registration')
        expected.append((s2/S2DIRS[0]/'Step2A_预验证统计方案_修订v1.1.md',amendment['sha256']))
    for path,sha in expected:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
                raise ValueError(f'Frozen file hash changed: {path}')
    return a,b,amendment


def sample_characteristics(known,supported,main):
    data=[]
    for target,d in [('All identified fresh origins',known),('Commodity-year support',supported),('Strict panel cohort',main)]:
        for group,x in d.groupby('origin_group'):
            for field in ['category','year','season','claim','single_lab']:
                for value,k in x[field].value_counts(dropna=False).items():
                    data.append(dict(scope=target,origin=group,variable=field,value=str(value),n=k,denominator=len(x),rate=k/len(x)))
    return pd.DataFrame(data)


def use_lab(d):
    if d.empty:
        return False
    # Recompute overlap after all outcome-specific/paired restrictions.
    status=d.groupby(['stratum','single_lab']).is_import.transform('nunique').eq(2)
    return bool(status.groupby(d.is_import).mean().reindex([0,1],fill_value=0).min()>=.98)


def depop(d,outcome,main_n):
    e=d.groupby('is_import')[outcome].sum().reindex([0,1],fill_value=0)
    return e.min()>=20 and d.stratum.nunique()>=30 and len(d)>=.90*main_n


def seq(d,y,label,allow_lab):
    lab=allow_lab and use_lab(d)
    return [fit(d,y,model,label,include_lab=lab) for model in ['Model 0','Model 1','Model 2']]


def heterogeneity(d,cols,allow_lab):
    rows=[]; effects={k:{} for k in cols}; eligible=[]
    for code,g in d.groupby('commodity'):
        sub=estimable(g,cols)
        pre=g.is_import.value_counts().reindex([0,1],fill_value=0)
        n=sub.is_import.value_counts().reindex([0,1],fill_value=0)
        stats=dict(commodity=code,commodity_name=g.commodity_name.iloc[-1],n_dom_before_estimability=int(pre.loc[0]),
            n_imp_before_estimability=int(pre.loc[1]),n_dom=int(n.loc[0]),n_imp=int(n.loc[1]),strata=sub.stratum.nunique(),clusters=sub.site_cluster.nunique())
        reason=''
        if n.min()<50:
            reason='Fewer than 50 samples in one origin after concurrent outcome support'
        elif sub.site_cluster.nunique()<8:
            reason='Fewer than 8 sampling site clusters'
        else:
            for col in cols:
                event=sub.groupby('is_import')[col].sum().reindex([0,1],fill_value=0)
                if (event<5).any() or ((n-event)<5).any():
                    reason='Fewer than 5 positive or 5 negative in an origin: '+col
                    break
        if reason:
            rows.append(dict(**stats,status='NOT ESTIMABLE UNDER RULE',reason=reason))
            continue
        eligible.append(code)
        fits={col:fit(sub,col,'Model 2',f'Commodity {code} {col}',include_lab=allow_lab and use_lab(sub)) for col in cols}
        for col,ans in fits.items():
            effects[col][code]=ans
        for col,ans in fits.items():
            rr=ans.result
            body={k:v for k,v in rr.items() if k not in stats}
            rows.append(dict(**stats,**body))
    return pd.DataFrame(rows),effects,eligible


def ptv_detail(s1,d):
    x=d.copy()
    for prefix,a,b,any_col in [('actual','ptv_exceed','ptv_nt','ptv_any'),('common','common_ptv_x','common_ptv_v','common_ptv_any')]:
        x= x.assign(**{prefix+'_none':~x[any_col].astype(bool),prefix+'_x_only':x[a].astype(bool)&~x[b].astype(bool),
                       prefix+'_v_only':~x[a].astype(bool)&x[b].astype(bool),prefix+'_both':x[a].astype(bool)&x[b].astype(bool)})
        keys=[prefix+'_'+k for k in ['none','x_only','v_only','both']]
        if not x[keys].sum(axis=1).eq(1).all() or not (x[keys[1:]].any(axis=1)==x[any_col].astype(bool)).all():
            raise ValueError(f'PTV mutually exclusive decomposition failed: {prefix}')
    parts=pd.DataFrame([crude(x,col,label) for label,cols in [('Actual panel',['actual_none','actual_x_only','actual_v_only','actual_both','ptv_any','ptv_exceed','ptv_nt']),
            ('Strict panel',['common_none','common_x_only','common_v_only','common_both','common_ptv_any','common_ptv_x','common_ptv_v'])] for col in cols])
    for prefix,an in [('actual','ptv_any'),('common','common_ptv_any')]:
        v=parts[parts.outcome.isin([prefix+'_x_only',prefix+'_v_only',prefix+'_both'])].rd.sum()
        if not np.isclose(v,parts.loc[parts.outcome.eq(an),'rd'].iloc[0],rtol=0,atol=1e-13):
            raise ValueError('PTV contributions do not sum to Any RD')
    r=pd.read_parquet(s1/S1DIRS[0]/'历史PTV标注记录.parquet')
    meta=x[['sample_key','origin_group','country','country_key','commodity_name']]
    o=r.merge(meta,on='sample_key',validate='many_to_one')
    ref=pd.read_csv(s1/S1DIRS[1]/'农药检测代码与身份证据.csv',dtype={'code':str})[['year','code','label']]
    o=o.merge(ref,on=['year','code'],validate='many_to_one')
    combo=[]; pareto=[]
    for scope,g in [('Any origin overall',o),*((origin,o[o.origin_group.eq(origin)]) for origin in ORIGINS)]:
        for label,z in [('All annotations',g),*list(g.groupby('annotation_status'))]:
            tab=z.groupby(['commodity','code']).agg(records=('sample_key','size'),independent_samples=('sample_key','nunique'),
                commodity_name=('commodity_name','last'),code_label=('label',lambda x:' / '.join(sorted(set(x)))))
            tab=tab.reset_index().sort_values(['records','commodity','code'],ascending=[False,True,True]); tab['scope']=scope;tab['type']=label
            tab['share_records']=tab.records/len(z);tab['cum_share_records']=tab.share_records.cumsum()
            combo.append(tab)
            for k in [5,10,20]:
                top=tab.head(k); keys=top[['commodity','code']]
                tt=z.merge(keys,on=['commodity','code'],validate='many_to_one')
                pareto.append(dict(scope=scope,type=label,top_combinations=k,ptv_records=int(top.records.sum()),denominator_records=len(z),
                  ptv_record_share=top.records.sum()/len(z),independent_samples=tt.sample_key.nunique()))
    if len(o)!=int(x.ptv_records_reproduced.sum()):
        raise ValueError('PTV detailed records differ from sample summary')
    def detail(cols):
        u=x.groupby(cols,dropna=False).agg(samples=('sample_key','size'),ptv_samples=('ptv_any','sum'),exceed_samples=('ptv_exceed','sum'),
            no_tolerance_samples=('ptv_nt','sum'),both_samples=('ptv_both','sum'),records=('ptv_records_reproduced','sum'),
            common_ptv_samples=('common_ptv_any','sum')).reset_index()
        u['ptv_rate']=u.ptv_samples/u.samples
        return u
    return parts,pd.concat(combo,ignore_index=True),pd.DataFrame(pareto),detail(['commodity','commodity_name','origin_group']),
    

def geography(d):
    organic=d.groupby(['commodity','year','origin_group','claim']).agg(samples=('sample_key','size'),
       ge2=('common_ge2','sum'),any_ptv=('ptv_any','sum')).reset_index()
    groups=d[d.claim.isin(['Organic','No Claim'])].groupby(['commodity','year','claim']).agg(samples=('sample_key','size'),
      ge2=('common_ge2','sum'),ptv=('ptv_any','sum'))
    org2=groups.unstack('claim',fill_value=0)
    org2.columns=['_'.join(pair) for pair in org2.columns]
    org2=org2.reset_index()
    org2['both']=org2['samples_Organic'].gt(0)&org2['samples_No Claim'].gt(0)
    c=d.groupby(['country_key','country','origin_group','commodity','year']).agg(samples=('sample_key','size'),ge2=('common_ge2','sum'),
          ptv=('ptv_any','sum'),exceed=('ptv_exceed','sum'),no_tolerance=('ptv_nt','sum'),ptv_records=('ptv_records_reproduced','sum')).reset_index()
    c_all=d.groupby(['country_key','country','origin_group']).agg(samples=('sample_key','size'),commodities=('commodity','nunique'),years=('year','nunique'),
          ge2=('common_ge2','sum'),ptv=('ptv_any','sum'),exceed=('ptv_exceed','sum'),no_tolerance=('ptv_nt','sum')).reset_index()
    return organic,org2,c,c_all


@threadpool_limits.wrap(limits=1)
def analyses(s1,s2,g,reg,amendment):
    d=pd.read_parquet(s1/'Sensitivity_analysis_cohorts.parquet')
    m=pd.read_parquet(s1/'Main_analysis_cohort.parquet')
    if not m.sample_key.is_unique or len(m)!=g['main'] or set(m.sample_key)!=set(d.loc[d.main_eligible,'sample_key']):
        raise ValueError('Frozen sample key check failed')
    known=d[d.origin_known];supported=d[d.origin_support]
    active=amendment or reg
    allow_lab=amendment is None
    logging.info('Adjustment starts after registered v%s of %s, for %s main samples',active['version'],active['timestamp'],len(m))
    characteristics=sample_characteristics(known,supported,m)
    scope_pairs=[('All identified fresh origins',known),('Commodity-year support',supported),('Strict panel cohort',m)]
    descriptive=pd.DataFrame([crude(x,y,name) for name,x in scope_pairs for y in ['ge2','ge3','ge5','actual_ge2','ptv_any','ptv_exceed','ptv_nt','ptv_both']]+
        [crude(m,y,'Strict panel cohort') for y in ['common_ge1','common_ge2','common_ge3','common_ge5','common_ptv_any','common_ptv_x','common_ptv_v','common_ptv_both']])
    # Original Step 0, with both excluded origin levels retained for population reconciliation.
    baseline_full=d.groupby('origin_group').agg(samples=('sample_key','size'),ge2=('ge2','sum'),ge3=('ge3','sum'),ge5=('ge5','sum'),
        ptv=('ptv_any','sum'),exceed=('ptv_exceed','sum'),no_tolerance=('ptv_nt','sum'),both=('ptv_both','sum')).reset_index()
    for y in ['ge2','ge3','ge5','ptv','exceed','no_tolerance','both']:
        baseline_full[y+'_rate']=baseline_full[y]/baseline_full.samples

    outcome_models=[]; model_frame=[]
    cohort_ledger=m[['sample_key','stratum','is_import']].copy()
    for col,label in [('common_ge2','Co-occurrence strict B'),('ptv_any','Any PTV actual'),('common_ptv_any','Any PTV strict'),
                      ('ptv_nt','No tolerance actual'),('common_ptv_v','No tolerance strict')]:
        sample=estimable(m,[col]); cohort_ledger[col]=cohort_ledger.sample_key.isin(sample.sample_key)
        adequate=col=='common_ge2' or depop(sample,col,len(m))
        model_frame.append(dict(outcome=col,base_samples=len(m),fit_samples=len(sample),drop_homogeneous=len(m)-len(sample),
           strata=sample.stratum.nunique(),events_dom=int(sample.loc[sample.is_import.eq(0),col].sum()),events_imp=int(sample.loc[sample.is_import.eq(1),col].sum()),
           model_gate=adequate,lab_overlap=use_lab(sample)))
        if adequate:
            outcome_models.extend(a.result for a in seq(sample,col,label,allow_lab))
        else:
            for model in ['Model 0','Model 1','Model 2']:
                model_frame[-1]['model_gate']=False
                outcome_models.append(dict(label=label,outcome=col,model=model,n=len(sample),status='NOT ESTIMABLE',reason='PTV prespecified support gate not met'))
    main_model=pd.DataFrame(outcome_models)
    logging.info('Primary model states: %s',main_model.groupby(['model','status']).size().to_dict())
    hetero,by,eligible=heterogeneity(m,['common_ge2'],allow_lab)
    candidate=estimable(m[m.commodity.isin(eligible)],['common_ge2'])
    joint=fit(candidate,'common_ge2','Model 2','Import × commodity joint',include_lab=allow_lab and use_lab(candidate),interaction=True)
    joint_margins=pd.DataFrame(joint.strata_margins)
    # Supplemental same-target contrast across the two monitoring indicators.
    cross_target=estimable(m,['common_ge2','ptv_any'])
    cohort_ledger['cross_endpoints']=cohort_ledger.sample_key.isin(cross_target.sample_key)
    cross=pd.DataFrame([fit(cross_target,col,'Model 2','Shared endpoint support',include_lab=allow_lab and use_lab(cross_target)).result
            for col in ['common_ge2','ptv_any'] if col=='common_ge2' or depop(cross_target,col,len(m))])

    non_overlap=[]; pooled=[]; schemes=[('A Actual','actual_ge2',known),('B Strict','common_ge2',m),('C Strict + LOD','lod_ge2',m),('95% Complete','p95_ge2',d[d.in_panel95])]
    for label,col,base in schemes:
        sample=estimable(base,[col])
        pooled.append(dict(target='Available support',**fit(sample,col,'Model 2',label,include_lab=allow_lab and use_lab(sample)).result))
        non_overlap.append(crude(base,col,label))
    paired=estimable(m,['actual_ge2','common_ge2','lod_ge2']); cohort_ledger['ABC_paired']=cohort_ledger.sample_key.isin(paired.sample_key)
    pairfit={}
    for label,col,_ in schemes[:3]:
        z=fit(paired,col,'Model 2',label,include_lab=allow_lab and use_lab(paired))
        pairfit[col]=z; pooled.append(dict(target='ABC matched',**z.result))
        non_overlap.append(crude(paired,col,label+' · ABC matched'))
    pair95=estimable(m[m.in_panel95],['common_ge2','p95_ge2']);cohort_ledger['95_paired']=cohort_ledger.sample_key.isin(pair95.sample_key)
    pair95fit={}
    for label,col in [('B Strict','common_ge2'),('95% Complete','p95_ge2')]:
        z=fit(pair95,col,'Model 2',label,include_lab=allow_lab and use_lab(pair95));pair95fit[col]=z
        pooled.append(dict(target='B95 matched',**z.result));non_overlap.append(crude(pair95,col,label+' · B95 matched'))
    contrast=[paired_change(pairfit['actual_ge2'],pairfit['common_ge2'],'Strict minus actual'),
              paired_change(pairfit['common_ge2'],pairfit['lod_ge2'],'LOD minus strict'),
              paired_change(pairfit['actual_ge2'],pairfit['lod_ge2'],'LOD minus actual'),
              paired_change(pair95fit['common_ge2'],pair95fit['p95_ge2'],'95% minus strict')]
    measurement_table=pd.DataFrame(pooled)
    comm_measure,fit_by,meas_eligible=heterogeneity(paired,['actual_ge2','common_ge2','lod_ge2'],allow_lab)
    chg=[]
    for c in meas_eligible:
        for l,j,k in [('Strict minus actual','actual_ge2','common_ge2'),('LOD minus strict','common_ge2','lod_ge2'),('LOD minus actual','actual_ge2','lod_ge2')]:
            chg.append(dict(commodity=c,**paired_change(fit_by[j][c],fit_by[k][c],l)))
    commodity_change=pd.DataFrame(chg)

    sensitivity=[]
    for label,col,base in [('Strict ≥1','common_ge1',m),('Strict ≥3','common_ge3',m),('Strict ≥5','common_ge5',m),
          ('Include NP in strict panel','np_ge2',d[d.in_np]),('Exclude NP and P','no_mp_ge2',d[d.in_no_mp]),
          ('Within-stratum lab overlap','common_ge2',m[m.lab_support]),('Fresh fruit only','common_ge2',m[m.category.eq('Fresh fruit')]),
          ('Fresh vegetables only','common_ge2',m[m.category.eq('Fresh vegetable')]),('Without boundary commodities','common_ge2',m[m.boundary.eq('')])]:
        v=estimable(base,[col]); sensitivity.append(fit(v,col,'Model 2',label,include_lab=allow_lab and use_lab(v)).result)
    if amendment:
        lab_cells=m.loc[m.lab_support].copy()
        lab_cells['stratum']=lab_cells.stratum+'_'+lab_cells.single_lab
        for col in ['common_ge2','ptv_any','common_ptv_any']:
            sub=estimable(lab_cells,[col]);cohort_ledger['lab_fe_'+col]=cohort_ledger.sample_key.isin(sub.sample_key)
            adequate=col=='common_ge2' or depop(sub,col,len(m))
            if adequate:
                sensitivity.extend(z.result for z in seq(sub,col,'Same-lab fixed-effects '+col,False))
            else:
                sensitivity.append(dict(label='Same-lab fixed-effects '+col,outcome=col,n=len(sub),model='Model 2',status='NOT ESTIMABLE',
                                        reason='Prespecified PTV support gate; all outcomes shown in main data'))
    models_sensitivity=pd.DataFrame(sensitivity)
    modeled_populations=pd.DataFrame(model_frame)
    diag=pd.concat([main_model,measurement_table,comm_measure,hetero,models_sensitivity,cross,pd.DataFrame([joint.result])],ignore_index=True,sort=False)
    if amendment:
        previous=pd.read_csv(s2/S2DIRS[-1]/'v1.0_首次拟合留档'/'递进Logistic与标准化.csv')
        previous=previous[previous.model.eq('Model 2')].assign(model='Model 2 + lab (v1.0 diagnostic)')
        diag=pd.concat([diag,previous],ignore_index=True,sort=False)

    parts,combinations,pareto,ptv_commodity=ptv_detail(s1,m)
    ptv_code=combinations[combinations.scope.eq('Any origin overall')].groupby(['type','code'],as_index=False).agg(records=('records','sum'),
          code_label=('code_label',lambda x:' / '.join(sorted(set(x)))))
    organic,org2,country_commodity,country=geography(m)
    outcomes_by_commodity=m.groupby(['commodity','origin_group']).agg(samples=('sample_key','size'),primary_events=('common_ge2','sum'),
                                  ptv=('ptv_any','sum')).reset_index()
    cooc_secondary=m.groupby('origin_group').n_codes_B_common.agg(['size','mean','median','min','max']).reset_index()
    table_results={0:{},1:{'分析队列样本特征':characteristics,'Step0产地复算':baseline_full,'来源和面板粗率与区间':descriptive,
                      '商品结果概况':outcomes_by_commodity,'阳性项目计数描述':cooc_secondary,'有机标签分布':organic,
                      '有机标签同期共同支撑':org2,'国家样本汇总':country},
      2:{'递进Logistic与标准化':main_model,'商品单独模型和可估性':hetero,'商品交互模型标准化':joint_margins,
         '交互模型诊断':pd.DataFrame([joint.result]),'同目标跨结局补充':cross},
      3:{'PTV互斥类别和百分点贡献':parts,'商品农药事件集中清单':combinations,'PTV记录Pareto':pareto,
         '商品样本PTV':ptv_commodity,'单代码记录':ptv_code,'来源国商品':country_commodity},
      4:{'测量方案未调整':pd.DataFrame(non_overlap),'测量方案标准化':measurement_table,'配对测量差中差':pd.DataFrame(contrast),
         '商品测量方案':comm_measure,'商品配对变化':commodity_change},
      5:{'拟合与标准化诊断':diag,'结局估计目标与限制':modeled_populations},
      6:{'敏感性模型':models_sensitivity}}
    for folder,data in table_results.items():
        for name,table in data.items():
            csv_write(table,s2/S2DIRS[folder]/f'{name}.csv')
    cohort_ledger.to_parquet(s2/S2DIRS[5]/'模型样本可追溯账本.parquet',index=False)
    compact=dict(main_models=main_model,measurement=measurement_table,contrasts=pd.DataFrame(contrast),
         ptv_parts=parts,pareto=pareto,model_populations=modeled_populations,
         ptv_top=combinations[(combinations.scope=='Any origin overall')&(combinations.type=='All annotations')].head(10),
         crude=descriptive,sensitivity=models_sensitivity,commodity=hetero,commodity_joint=joint_margins,
         cross_endpoint=cross,commodity_changes=commodity_change)
    summary={k:json.loads(v.to_json(orient='records',force_ascii=False,double_precision=12)) for k,v in compact.items()}
    summary.update(data_quality=g,plan=reg,amendment=amendment,time_completed=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),paired_size=len(paired),model_diagnostics={'n_rows':len(diag),'ok':int(diag.status.eq('OK').sum()),'joint':joint.result['status']})
    json_write(s2/S2DIRS[-1]/'Step2A结果摘要.json',summary)
    logging.info('Step 2A fit summaries saved. Commodity main estimates %s/%s; paired measurement n=%s',int(hetero.status.eq('OK').sum()),len(hetero),len(paired))


def main():
    _,s1,s2,_=paths(2)
    logs=s2/S2DIRS[-1]; log_at(logs/'Step2A运行.log')
    environment={k:version(k) for k in ['numpy','scipy','pandas','pyarrow','duckdb','threadpoolctl','matplotlib','openpyxl']}
    json_write(logs/'运行环境.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages=environment))
    g,reg,amendment=gate_check(s1,s2)
    analyses(s1,s2,g,reg,amendment)


if __name__=='__main__':
    main()
