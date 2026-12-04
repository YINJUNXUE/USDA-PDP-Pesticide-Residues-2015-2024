"""Freeze the USDA PDP cohort using immutable Step 0 Parquet and annual codebooks."""
from datetime import datetime
import hashlib
import logging
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from pdp12_common import ORIGINS,S1DIRS,YEARS,csv_write,json_write,log_at,n,paths,pct,q,workbook,write

BASELINE = {'food':100675,'results':26369626,'fresh':71669,'fruit':28487,'vegetable':43182,'commodities':54,
            'domestic':46317,'imported':24861,'unknown':490,'mixed':1,'organic':3608,'no_claim':67834,
            'ge2':39873,'ge3':28128,'ge5':15093,'ptv':3754,'exceed':613,'no_tolerance':3342,'both':201,'lod_coverage':1,'strata':130}

# The families below are directly documented in 2024 Appendix B / Appendix J notes or
# the PTV discussion. Matching is by exact annual reference label, preserving code-year provenance.
FAMILIES = {
 'Spinosad':('Spinosad','Spinosad A','Spinosad D'),
 'Endosulfan':('Endosulfan I','Endosulfan II','Endosulfan sulfate'),
 'Permethrin':('Permethrin','Permethrins Total','Permethrin cis','Permethrin trans','cis-Permethrin','trans-Permethrin'),
 'Dimethoate':('Dimethoate','Omethoate'),
 'Imidacloprid':('Imidacloprid','Imidacloprid olefin','Imidacloprid Olefin'),
 'Fenamiphos':('Fenamiphos','Fenamiphos sulfone','Fenamiphos sulfoxide'),
}
SOURCE_2024='https://www.ams.usda.gov/sites/default/files/media/PDPAnnualSummary.pdf'
DOC='https://apps.ams.usda.gov/PDP/Docs/PDP%20Search%20App%20Data%20Dictionary.pdf'
ANNUAL='https://www.ams.usda.gov/datasets/pdp/pdpdata'


def parse_identity(mid,s0):
    ref=pd.read_csv(mid/'all_annual_reference_rows.csv',dtype={'code':str},keep_default_na=False)
    pest=ref[ref.sheet.eq('Pest Code')][['year','code','label','source','row']].copy()
    env=pd.read_excel(s0/'06_农药身份与共现审计'/'Pesticide_identity_audit.xlsx',sheet_name='年度身份候选',dtype={'code':str})
    env=env[['year','code','environmental_appendix_code','environmental_appendix_pdf_pages','identity_flag']]
    pest=pest.merge(env,on=['year','code'],validate='one_to_one')
    family={name.casefold():k for k,names in FAMILIES.items() for name in names}
    pest['documented_family']=pest.label.str.casefold().map(family).fillna('')
    pest['source_anchor']=np.where(pest.documented_family.ne(''),SOURCE_2024+'#page=33','')
    pest.loc[pest.documented_family.eq('Spinosad'),'source_anchor']=SOURCE_2024+'#page=153'
    pest.loc[pest.documented_family.isin(['Permethrin','Dimethoate','Imidacloprid','Fenamiphos']),'source_anchor']=SOURCE_2024+'#page=213'
    pest['year_code_label_variants']=pest.groupby('code').label.transform('nunique')
    patterns=r'metabolite|degradat|sulfox|sulfone|\bdes\w*|hydroxy|oxon|olefin|isomer|enantiomer|epimer|\bcis\b|\btrans\b|\btotal\b|\bsum\b|\+|carbendazim|tetrahydrophthalimide|methamidophos|metalaxyl|omethoate'
    pest['ambiguity_review']=~pest.environmental_appendix_code & pest.documented_family.eq('') & (pest.label.str.contains(patterns,case=False,regex=True)|pest.year_code_label_variants.gt(1))
    pest['partial_identity']=('code:'+pest.code).where(pest.documented_family.eq(''),'family:'+pest.documented_family)
    pest['status']=np.select([pest.environmental_appendix_code,pest.documented_family.ne(''),pest.ambiguity_review],
        ['Environment appendix excluded','Documented relationship','Unresolved relationship or label variation'],default='Code retained; identity exhaustiveness unverified')
    return ref,pest


def build(s0,out):
    mid=s0/'12_审计中间数据'; tab,measure,panels=[out/f for f in S1DIRS[:3]]
    s=pd.read_parquet(mid/'samples_all_audited.parquet')
    f=s[s.fresh].copy()
    f['stratum']=f.commodity+'_'+f.year.astype(str)
    f['site_cluster']=f.STATE.astype(str)+'_'+f.SITE.astype(str)
    f['claim_model']=f.claim.where(f.claim.isin(['Organic','No Claim']),'Other or missing claim')
    f['is_import']=f.origin_group.eq('Imported').astype('int8')
    f['origin_known']=f.origin_group.isin(ORIGINS)
    pair_counts=f[f.origin_known].groupby(['stratum','origin_group']).size().unstack(fill_value=0).reindex(columns=ORIGINS,fill_value=0)
    has_support=set(pair_counts[pair_counts.min(axis=1).gt(0)].index)
    f['origin_support']=f.origin_known&f.stratum.isin(has_support)
    f['lab_support']=False
    f.loc[f.origin_support,'lab_support']=f[f.origin_support].groupby(['stratum','single_lab']).origin_group.transform('nunique').eq(2)
    ref,pest=parse_identity(mid,s0)
    np_refs=ref[((ref.sheet.eq('Mean'))&ref.code.isin(['ND','NP','O','A','R']))|((ref.sheet.eq('Quantitate'))&ref.code.eq('P'))]
    csv_write(np_refs,measure/'NP年度官方定义.csv')
    require=set(np_refs.loc[np_refs.code.eq('NP')&np_refs.label.str.contains('Marginal',case=False),'year'])==set(YEARS)
    if not require:
        raise ValueError('NP annual evidence missing')
    with duckdb.connect(config={'threads':8,'memory_limit':'10GB'}) as con:
        con.register('samples',f[['year','SAMPLE_PK','sample_key','commodity','stratum','is_import','origin_support','single_lab']])
        con.register('identity',pest[['year','code','environmental_appendix_code','documented_family','partial_identity','ambiguity_review']])
        file=q(mid/'results_*.parquet')
        years,records,valid,valid_lod=con.execute(f'''SELECT list(DISTINCT audit_year ORDER BY audit_year),count(*),count(*) FILTER(WHERE valid),
          count(*) FILTER(WHERE valid AND lod_value>0 AND isfinite(lod_value) AND ppm_multiplier IS NOT NULL) FROM read_parquet({file})''').fetchone()
        if years!=YEARS or len(f)!=f.sample_key.nunique():
            raise ValueError('Unexpected years or nonunique fresh sample keys')
        controls = dict(food=int(s.food.sum()),results=records,fresh=len(f),fruit=int(f.category.eq('Fresh fruit').sum()),
          vegetable=int(f.category.eq('Fresh vegetable').sum()),commodities=f.commodity.nunique(),domestic=int(f.origin_group.eq('Domestic').sum()),
          imported=int(f.origin_group.eq('Imported').sum()),unknown=int(f.origin_group.eq('Unknown').sum()),mixed=int(f.mixed.sum()),
          organic=int(f.claim.eq('Organic').sum()),no_claim=int(f.claim.eq('No Claim').sum()),ge2=int(f.ge2.sum()),ge3=int(f.ge3.sum()),ge5=int(f.ge5.sum()),
          ptv=int(f.ptv_any.sum()),exceed=int(f.ptv_exceed.sum()),no_tolerance=int(f.ptv_nt.sum()),both=int(f.ptv_both.sum()),lod_coverage=valid_lod/valid,strata=len(has_support))
        checks=pd.DataFrame([(k,v,controls[k],'PASS' if controls[k]==v else 'FAIL') for k,v in BASELINE.items()],columns=['指标','Step 0给定','复算','状态'])
        csv_write(checks,tab/'Step0_controls.csv')
        if checks.状态.ne('PASS').any():
            raise ValueError(f'Baseline discrepancies\n{checks[checks.状态.ne("PASS")].to_string(index=False)}')
        logging.info('Reproduced all %s baseline controls and 10 release years',len(checks))
        con.execute(f'''CREATE TEMP TABLE r AS SELECT d.audit_year AS yr,s.sample_key,s.stratum,s.commodity,
            s.is_import,s.origin_support,s.single_lab,d.PESTCODE AS code,d.FILE_ROW,d.positive,d.valid,d.strict_valid,
            COALESCE(i.environmental_appendix_code,false) AS env,i.documented_family,i.ambiguity_review,i.partial_identity,
            d.QUANTITATE='P' IS TRUE AS mp,d.ANNOTATE LIKE 'Q%' IS TRUE AS bql,d.MEAN,d.ANNOTATE,d.annotation_status,d.ptv,
            CASE WHEN d.lod_value>0 AND isfinite(d.lod_value) THEN (d.lod_value*d.ppm_multiplier)::DOUBLE END AS lod_ppm,
            CASE WHEN d.conc_value>0 AND isfinite(d.conc_value) THEN (d.conc_value*d.ppm_multiplier)::DOUBLE END AS conc_ppm,
            d.CONUNIT,d.EXTRACT,d.DETERMIN,d.QUANTITATE,d.LAB,d.COMMOD AS result_commodity
            FROM read_parquet({file}) d JOIN samples s ON d.audit_year=s.year AND d.SAMPLE_PK=s.SAMPLE_PK
            LEFT JOIN identity i ON i.year=d.audit_year AND i.code=d.PESTCODE''')
        n_join, unresolved, conflict, matched_n, duplicate_extra=con.execute('''SELECT count(*),count(*) FILTER(WHERE partial_identity IS NULL),
           count(*) FILTER(WHERE result_commodity<>commodity OR LAB<>single_lab),count(DISTINCT sample_key),
           count(*)-count(DISTINCT (sample_key,code)) FROM r''').fetchone()
        if n_join!=int(f.result_rows.sum()) or matched_n!=len(f) or unresolved or conflict or duplicate_extra:
            raise ValueError(f'Fresh linkage, metadata, identity label or duplicate failure: {n_join,unresolved,conflict,matched_n,duplicate_extra}')
        logging.info('Fresh records checked: %s; samples %s; no code or metadata mismatches',n_join,matched_n)
        status=con.execute('''SELECT yr AS year,MEAN,QUANTITATE,CONUNIT,count(*) AS records,count(*) FILTER(WHERE positive) AS positive,
           count(*) FILTER(WHERE positive AND bql) AS bql_positive,count(*) FILTER(WHERE positive AND conc_ppm IS NULL) AS positive_unquantified
           FROM r GROUP BY ALL ORDER BY ALL''').df()
        csv_write(status,measure/'检测性能与单位汇总.csv')
        code=con.execute('''SELECT yr AS year,code,count(*) AS result_rows,count(*) FILTER(WHERE positive) AS positive_rows,
          count(*) FILTER(WHERE MEAN='NP') AS np_rows,count(*) FILTER(WHERE positive AND mp) AS p_positive_rows FROM r GROUP BY ALL''').df()
        pest=pest.merge(code,on=['year','code'],how='left',validate='one_to_one')
        csv_write(pest,measure/'农药检测代码与身份证据.csv')
        pp=pair_counts.rename(columns={'Domestic':'n_dom','Imported':'n_imp'}).reset_index()
        con.register('denom',pp)
        con.execute('''CREATE TEMP TABLE p AS WITH cov AS (
            SELECT yr,stratum,commodity,code,n_dom,n_imp,
                count(*) FILTER(WHERE is_import=0 AND valid) AS all_dom,count(*) FILTER(WHERE is_import=1 AND valid) AS all_imp,
                count(*) FILTER(WHERE is_import=0 AND strict_valid AND NOT env) AS strict_dom,
                count(*) FILTER(WHERE is_import=1 AND strict_valid AND NOT env) AS strict_imp,
                count(*) FILTER(WHERE is_import=0 AND strict_valid AND NOT env AND NOT mp) AS strict_mp_dom,
                count(*) FILTER(WHERE is_import=1 AND strict_valid AND NOT env AND NOT mp) AS strict_mp_imp,
                bool_or(env) AS environmental_code, count(*) FILTER(WHERE MEAN='NP') AS np_rows,count(*) FILTER(WHERE mp) AS mp_rows
            FROM r JOIN denom USING(stratum) WHERE origin_support GROUP BY ALL)
            SELECT *,all_dom=n_dom AND all_imp=n_imp AND NOT environmental_code AS p100_np,
              strict_dom=n_dom AND strict_imp=n_imp AS p100,
              100*strict_dom>=95*n_dom AND 100*strict_imp>=95*n_imp AS p95,
              strict_mp_dom=n_dom AND strict_mp_imp=n_imp AS p100_mp FROM cov''')
        panel=con.execute('SELECT * FROM p ORDER BY yr,commodity,code').df()
        csv_write(panel,panels/'共同面板检测代码清单.csv')
        pcount=con.execute('''SELECT yr AS year,stratum,commodity,first(n_dom) AS n_dom,first(n_imp) AS n_imp,
            count(*) FILTER(WHERE p100) AS codes_100,count(*) FILTER(WHERE p95) AS codes_95,
            count(*) FILTER(WHERE p100_np) AS codes_100_np,count(*) FILTER(WHERE p100_mp) AS codes_100_no_mp
            FROM p GROUP BY ALL ORDER BY year,commodity''').df()
        csv_write(pcount,panels/'共同面板分层规模.csv')
        con.execute('''CREATE TEMP TABLE thresh AS SELECT r.yr,r.stratum,r.commodity,r.code, count(*) AS n_lod,
              max(lod_ppm) AS max_lod_ppm, min(lod_ppm) AS min_lod_ppm,median(lod_ppm) AS med_lod_ppm,
              max(lod_ppm) FILTER(WHERE is_import=0) AS dom_max_lod_ppm,max(lod_ppm) FILTER(WHERE is_import=1) AS imp_max_lod_ppm,
              count(DISTINCT lod_ppm) AS distinct_lod,count(DISTINCT LAB) AS labs,
              count(DISTINCT (EXTRACT,DETERMIN)) AS methods
            FROM r JOIN p USING(yr,stratum,commodity,code) WHERE p100 AND lod_ppm IS NOT NULL AND origin_support GROUP BY ALL''')
        codes=con.execute('''SELECT t.*,count(*) FILTER(WHERE r.lod_ppm=t.max_lod_ppm) AS max_rows,
              count(*) FILTER(WHERE positive) AS positive_rows,
              count(*) FILTER(WHERE positive AND conc_ppm<t.max_lod_ppm) AS positive_below_threshold,
              count(*) FILTER(WHERE positive AND conc_ppm IS NULL) AS positive_unknown,
              count(*) FILTER(WHERE positive AND bql) AS bql_positive_rows,
              count(*) FILTER(WHERE positive AND bql AND conc_ppm>=t.max_lod_ppm) AS bql_above_or_at_threshold,
              string_agg(DISTINCT LAB||'/'||coalesce(EXTRACT,'')||'/'||coalesce(DETERMIN,''),',') FILTER(WHERE r.lod_ppm=t.max_lod_ppm) AS max_lod_lab_methods
            FROM thresh t JOIN r USING(yr,stratum,commodity,code) WHERE origin_support GROUP BY ALL''').df()
        codes['max_infrequent_10x']=codes.max_lod_ppm.gt(10*codes.med_lod_ppm)&codes.max_rows.div(codes.n_lod).le(.01)
        codes.to_parquet(panels/'共同LOD及方法审计.parquet',index=False)
        csv_write(codes[codes.max_infrequent_10x],panels/'候选异常高LOD.csv')
        lodlab=con.execute('''SELECT yr AS year,stratum,r.code,LAB,EXTRACT,DETERMIN,is_import,count(*) AS n,
             min(r.lod_ppm) AS min_lod_ppm,median(r.lod_ppm) AS median_lod_ppm,max(r.lod_ppm) AS max_lod_ppm
             FROM r JOIN thresh USING(yr,stratum,commodity,code) WHERE origin_support GROUP BY ALL''').df()
        lodlab.to_parquet(panels/'LOD按实验室方法.parquet',index=False)
        agg=con.execute('''SELECT r.sample_key,
          count(*) FILTER(WHERE positive AND valid) AS n_codes_A,
          count(*) FILTER(WHERE positive AND valid AND NOT env) AS n_codes_B_actual,
          count(DISTINCT partial_identity) FILTER(WHERE positive AND valid AND NOT env) AS n_partial_identity_actual,
          count(*) FILTER(WHERE positive AND valid AND NOT env AND documented_family<>'') AS family_support_positive,
          count(*) FILTER(WHERE positive AND ambiguity_review) AS ambiguous_positive,
          count(*) FILTER(WHERE positive AND p100 AND strict_valid) AS n_codes_B_common,
          count(DISTINCT partial_identity) FILTER(WHERE positive AND p100 AND strict_valid) AS n_partial_identity_common,
          count(*) FILTER(WHERE positive AND p100_np AND valid) AS n_codes_B_common_np,
          count(*) FILTER(WHERE positive AND p100_mp AND strict_valid AND NOT mp) AS n_codes_B_common_no_mp,
          count(*) FILTER(WHERE positive AND p95 AND strict_valid) AS n_codes_B_95,
          count(*) FILTER(WHERE p100 AND strict_valid) AS n_panel_100,
          count(*) FILTER(WHERE p95 AND strict_valid) AS n_panel_95_observed,
          count(*) FILTER(WHERE p100_np AND valid) AS n_panel_100_np,
          count(*) FILTER(WHERE p100_mp AND strict_valid AND NOT mp) AS n_panel_100_no_mp,
          count(*) FILTER(WHERE p100 AND strict_valid AND positive AND conc_ppm>=t.max_lod_ppm AND lod_ppm IS NOT NULL) AS n_codes_B_lod_low,
          count(*) FILTER(WHERE p100 AND strict_valid AND (t.max_lod_ppm IS NULL OR lod_ppm IS NULL OR (positive AND conc_ppm IS NULL))) AS n_lod_indeterminate,
          count(*) FILTER(WHERE p100 AND strict_valid AND positive AND conc_ppm<t.max_lod_ppm) AS positive_below_common_lod,
          count(*) FILTER(WHERE p100 AND strict_valid AND positive AND bql) AS bql_positive_common,
          count(*) FILTER(WHERE p100 AND strict_valid AND positive AND bql AND conc_ppm>=t.max_lod_ppm) AS bql_positive_lod,
          count(*) FILTER(WHERE p100 AND ptv) AS ptv_records_common,
          count(*) FILTER(WHERE p100 AND annotation_status='exceeds') AS exceed_common,
          count(*) FILTER(WHERE p100 AND annotation_status='no_tolerance') AS nt_common,
          count(*) FILTER(WHERE ptv) AS ptv_records_reproduced,
          count(*) FILTER(WHERE annotation_status='exceeds') AS exceed_reproduced,
          count(*) FILTER(WHERE annotation_status='no_tolerance') AS nt_reproduced
          FROM r LEFT JOIN p USING(yr,stratum,commodity,code) LEFT JOIN thresh t USING(yr,stratum,commodity,code)
          GROUP BY r.sample_key''').df()
        con.execute(f'''COPY (SELECT sample_key,yr AS year,commodity,stratum,code,FILE_ROW,ANNOTATE,annotation_status,
              coalesce(p100,false) AS in_common_100,coalesce(p95,false) AS in_common_95,positive
              FROM r LEFT JOIN p USING(yr,stratum,commodity,code) WHERE ptv) TO {q(tab/'历史PTV标注记录.parquet')} (FORMAT PARQUET,COMPRESSION ZSTD)''')
    outdata=f.merge(agg,on='sample_key',validate='one_to_one').merge(pcount.drop(columns=['year','commodity']),on='stratum',how='left',validate='many_to_one')
    if not (outdata.n_codes_A.eq(outdata.positive_codes)&outdata.ptv_records_reproduced.eq(outdata.ptv_rows)&
              outdata.nt_reproduced.eq(outdata.nt_rows)&outdata.exceed_reproduced.eq(outdata.exceed_rows)).all():
        raise ValueError('Independent full-panel positive or PTV reconstruction differs from Step 0')
    # A naturally lower common panel threshold of two codes is the minimum required by the binary endpoint.
    outdata['main_eligible']=outdata.origin_support & outdata.codes_100.ge(2)&outdata.n_panel_100.eq(outdata.codes_100)
    complete=outdata.origin_support & outdata.codes_95.ge(2) & outdata.n_panel_95_observed.eq(outdata.codes_95)
    good95=outdata[complete].groupby('stratum').origin_group.nunique()
    outdata['in_panel95']=complete & outdata.stratum.isin(good95[good95.eq(2)].index)
    outdata['in_np']=outdata.origin_support&outdata.codes_100_np.ge(2)&outdata.n_panel_100_np.eq(outdata.codes_100_np)
    outdata['in_no_mp']=outdata.origin_support&outdata.codes_100_no_mp.ge(2)&outdata.n_panel_100_no_mp.eq(outdata.codes_100_no_mp)
    outdata['exclusion']=np.select([~outdata.origin_known,~outdata.origin_support,~outdata.main_eligible],
      ['Unknown or mixed origin','No opposite-origin sample in commodity-release-year','Insufficient or incomplete strict non-environmental panel'],default='Included')
    for k,col,eligible in [('actual','n_codes_B_actual',outdata.origin_known),('common','n_codes_B_common',outdata.main_eligible),
                           ('np','n_codes_B_common_np',outdata.in_np),('no_mp','n_codes_B_common_no_mp',outdata.in_no_mp),('p95','n_codes_B_95',outdata.in_panel95)]:
        for cut in [1,2,3,5]:
            outdata[f'{k}_ge{cut}']=outdata[col].ge(cut).astype('boolean').where(eligible,pd.NA)
    outdata['n_codes_B_lod_high']=outdata.n_codes_B_lod_low+outdata.n_lod_indeterminate
    for cut in [1,2,3,5]:
        outdata[f'lod_ge{cut}']=outdata.n_codes_B_lod_low.ge(cut).astype('boolean').where(
             outdata.main_eligible & (outdata.n_codes_B_lod_low.ge(cut)|outdata.n_codes_B_lod_high.lt(cut)),pd.NA)
    outdata['in_lod']=outdata.lod_ge2.notna()
    outdata['common_ptv_x']=outdata.exceed_common.gt(0).astype('boolean').where(outdata.main_eligible,pd.NA)
    outdata['common_ptv_v']=outdata.nt_common.gt(0).astype('boolean').where(outdata.main_eligible,pd.NA)
    outdata['common_ptv_any']=outdata.common_ptv_x|outdata.common_ptv_v
    outdata['common_ptv_both']=outdata.common_ptv_x&outdata.common_ptv_v
    main=outdata[outdata.main_eligible].copy()
    if main.empty or not main.groupby('stratum').origin_group.nunique().eq(2).all() or (main.n_codes_B_lod_low>main.n_codes_B_common).any():
        raise ValueError('Main positivity/LOD nesting or origin overlap failed')
    if not (main.common_ptv_any.eq(main.ptv_records_common.gt(0))&(main.ptv_records_common<=main.ptv_records_reproduced)).all():
        raise ValueError('Common-panel PTV subtype union failed')
    main.to_parquet(out/'Main_analysis_cohort.parquet',index=False)
    outdata.to_parquet(out/'Sensitivity_analysis_cohorts.parquet',index=False)
    rows=[]
    for variant,elig,col,pcol in [('Original A',outdata.origin_known,'n_codes_A',None),('Full actual B',outdata.origin_known,'n_codes_B_actual',None),
          ('Strict 100 B',outdata.main_eligible,'n_codes_B_common','codes_100'),('95 B',outdata.in_panel95,'n_codes_B_95','codes_95'),
          ('100 B including NP',outdata.in_np,'n_codes_B_common_np','codes_100_np'),('100 B excluding NP and P',outdata.in_no_mp,'n_codes_B_common_no_mp','codes_100_no_mp'),
          ('Partial C actual',outdata.origin_known,'n_partial_identity_actual',None),('Partial C strict',outdata.main_eligible,'n_partial_identity_common','codes_100'),
          ('Strict B plus LOD',outdata.in_lod,'n_codes_B_lod_low','codes_100')]:
        for o,g in outdata[elig].groupby('origin_group'):
            yy=g.lod_ge2.sum() if variant=='Strict B plus LOD' else g[col].ge(2).sum()
            rows.append(dict(scheme=variant,origin=o,samples=len(g),strata=g.stratum.nunique(),commodities=g.commodity.nunique(),
               median_panel_codes=g[['stratum',pcol]].drop_duplicates()[pcol].median() if pcol else np.nan,ge2=int(yy),rate=yy/len(g),
               retention_rate=len(g)/int(outdata.origin_group.eq(o).sum())))
    v=pd.DataFrame(rows)
    csv_write(v,tab/'队列面板与结局口径.csv')
    flow=outdata.groupby(['exclusion','origin_group'],dropna=False).size().rename('samples').reset_index()
    csv_write(flow,tab/'排除原因审计.csv')
    boundary=f[f.boundary.ne('')].groupby(['commodity','commodity_name','category','boundary']).size().rename('candidate_samples').reset_index()
    boundary=boundary.merge(main.groupby('commodity').size().rename('main_samples'),on='commodity',how='left')
    csv_write(boundary,tab/'边界商品纳入依据.csv')
    coverage=pd.DataFrame([dict(scheme=k,n_samples=len(t),n_positive_covered=int(t.family_support_positive.sum()),n_samples_covered=int(t.family_support_positive.gt(0).sum()),
            ambiguous_positive_records=int(t.ambiguous_positive.sum()),ambiguous_samples=int(t.ambiguous_positive.gt(0).sum()),
            A_gt_B=int(t.n_codes_A.gt(t.n_codes_B_actual).sum()),B_gt_partial_C=int(t.n_codes_B_actual.gt(t.n_partial_identity_actual).sum()),
            B_ge2=int(t.n_codes_B_actual.ge(2).sum()),C_partial_ge2=int(t.n_partial_identity_actual.ge(2).sum()),
            B_common_gt_C=int(t.n_codes_B_common.gt(t.n_partial_identity_common).sum()),B_common_ge2=int(t.n_codes_B_common.ge(2).sum()),
            C_partial_common_ge2=int(t.n_partial_identity_common.ge(2).sum()))
          for k,t in [('All fresh',outdata),('Main cohort',main)]])
    csv_write(coverage,measure/'计数覆盖与歧义样本.csv')
    return checks,outdata,main,v,flow,boundary,pest,np_refs,coverage,pcount,codes,records,n_join


def main():
    s0,out,_,specs=paths(1)
    log_at(out/S1DIRS[-1]/'Step1运行.log')
    checks,d,m,v,flow,boundary,pest,nprefs,coverage,pcount,lod,records,n_join=build(s0,out)
    dom,imp=map(int,m.origin_group.value_counts().reindex(ORIGINS))
    fingerprint={name:hashlib.file_digest((out/name).open('rb'),'sha256').hexdigest() for name in ('Main_analysis_cohort.parquet','Sensitivity_analysis_cohorts.parquet')}
    metrics=dict(status='PASS',timestamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),main=len(m),domestic=dom,imported=imp,
        supported=int(d.origin_support.sum()),fresh=len(d),commodities=m.commodity.nunique(),strata=m.stratum.nunique(),
        results=records,fresh_results=n_join,median_panel=float(pcount.codes_100.median()),min_panel=int(pcount.codes_100.min()),max_panel=int(pcount.codes_100.max()),
        lod_samples=int(m.in_lod.sum()),lod_indeterminate_records=int(m.n_lod_indeterminate.sum()),lod_filtered_positive=int(m.positive_below_common_lod.sum()),
        lod_outlier_cells=int(lod.max_infrequent_10x.sum()),lod_cells=len(lod),lod_positive_bql_rows=int(m.bql_positive_common.sum()),lod_bql_retained=int(m.bql_positive_lod.sum()),
        confirmed_families=int(pest.loc[pest.documented_family.ne(''),'documented_family'].nunique()),
        family_code_year=int(pest.documented_family.ne('').sum()),ambiguous_code_year=int(pest.ambiguity_review.sum()),
        ambig_codes=int(pest.loc[pest.ambiguity_review,'code'].nunique()),ambig_samples=int(d.ambiguous_positive.gt(0).sum()),
        supported_family_rate=float(d.family_support_positive.sum()/d.n_codes_B_actual.sum()),supported_family_samples=int(d.family_support_positive.gt(0).sum()),
        B_to_partialC_lower=int(d.n_codes_B_actual.gt(d.n_partial_identity_actual).sum()),
        B_to_partialC_ge2_drop=int(d.n_codes_B_actual.ge(2).sum()-d.n_partial_identity_actual.ge(2).sum()),
        lab_overlap=float(m.lab_support.mean()),fingerprints=fingerprint)
    dictionary=pd.DataFrame([
      ('sample_key','发布年度:SAMPLE_PK','原始样本的联合键'),('year / date / season','发布年 / 实采日期 / 实采季度','DJF/MAM/JJA/SON'),
      ('commodity / stratum','年度官方商品代码 / 商品×发布年','鲜果、菜和边界商品同 Step 0'),
      ('origin_group / is_import','原产地分组 / 非混合进口标记','模型 0 本土、1 非混合进口'),
      ('STATE / SITE / site_cluster','采样州 / 发布站点号 / 州与站点联合代码','相关性推断簇'),
      ('claim / claim_model','原始标签 / 合并稀有标签协变量','No Claim 定义为无声明'),
      ('n_codes_A / n_codes_B_actual','实际检测的唯一阳性代码数 A / 排除官方环境代码后 B','用于复算及方案 A'),
      ('n_partial_identity_actual / common','有官方证据的有限归并 + 其余按代码','C 部分实现，仅用于测量审计'),
      ('main_eligible / origin_support / exclusion','最终主队列 / 同期两组支撑 / 排除原因','规则逐行可追溯'),
      ('codes_100 / n_panel_100 / n_codes_B_common','层共同代码数 / 个体有效覆盖数 / 其中阳性代码数','主规则逐层排除环境、NP'),
      ('common_ge1/ge2/ge3/ge5','严格面板阳性代码达到门槛','主结局为 common_ge2'),
      ('in_panel95 / p95_ge*','双方≥95% 经覆盖且个人全记录的集合 / 敏感性结局','缺项目的样本排除出该方案'),
      ('in_np / np_ge* / in_no_mp / no_mp_ge*','含NP / 同时排除NP与P定量标记的敏感性','均排除官方环境项目'),
      ('n_codes_B_lod_low/high / lod_ge*','阈值下界/上界与可识别二元结局','上下界跨门槛时为NA'),
      ('ptv_any / ptv_exceed / ptv_nt / ptv_both','实际全部检测历史注释的样本结局','亚型并集与交集'),
      ('common_ptv_any / common_ptv_x / common_ptv_v / common_ptv_both','面板限制的 PTV 样本结局','仅当前严格共同项目'),
    ],columns=['字段','定义','分析规则'])
    csv_write(dictionary,out/S1DIRS[1]/'分析变量字典.csv')
    workbook(specs,out/'Step1_Master_Summary.xlsx',门槛质控=checks,样本流=flow,面板规则=v,边界纳入=boundary,
        分层规模=pcount,归并覆盖=coverage,分析变量=dictionary,NP年度定义=nprefs,高LOD候选=lod[lod.max_infrequent_10x])
    write(out/'Step1_分析队列与变量定义冻结.md',f'''# USDA AMS PDP Step 1 分析队列与变量定义冻结

冻结时间 {metrics['timestamp']}。主队列 {n(len(m))} 份，本土 {n(dom)}、非混合进口 {n(imp)}，覆盖 {metrics['commodities']} 个商品和 {metrics['strata']} 个商品×发布年度层。源数据使用已通过 Step 0 审核的发布年度 TXT 对应 Parquet。保留 `发布年度 + SAMPLE_PK`、实际采样日/月/季、采样州与站点、实验室和原产品声明。食用菌、薯类、鲜香草、鲜豆荚及鲜甜玉米在年度商品代码及 `FR` 标签支撑下保留候选资格。未支撑的一侧商品年度、未知和混合产地逐样本留有排除原因。

## 计数与检测机会

- A 为原始实际检测面板的唯一阳性 PESTCODE 数。B 按年度环境污染物附录排除相关代码后计数。C 对 {metrics['confirmed_families']} 个有明确官方关系的族作有限归并，其他项目保留代码。有限 C 是可复现的试算，覆盖 {pct(metrics['supported_family_rate'])} 的 B 阳性记录，涉及 {n(metrics['supported_family_samples'])} 份候选样本。{n(metrics['ambiguous_code_year'])} 个年度×代码标出跨年标签或身份歧义，{n(metrics['ambig_samples'])} 份有相应阳性。多母体产物、总量、异构体及同名跨年标签仍需进一步核实。以 B 冻结主结局，称为多农药相关检测项目共现。[年度参考表和说明]({ANNUAL}) · [2024 年报 Appendix B/J 和 PTV 章节]({SOURCE_2024})
- 主面板在每个商品×发布年度层取本土和非混合进口所有样本均有合格结果的 B 代码交集。正结果 O、R、A 和验证良好的 ND 构成主面板，排除边缘性能未检出 NP。官方确认为阳性的 BQL 按阳性计数。`QUANTITATE=P` 的阳性保留，另有同时排除 NP 与 P 的敏感性。NP 表示边缘分析物的非检出，年度字典与 2015 年修订说明记录过 ND→NP 和阳性定量标记更改，缺少跨年度可统一的恢复率数据。[年度参考表和说明]({ANNUAL}) · [USDA Search App 字典]({DOC})
- 95% 方案要求代码在两组各覆盖至少 95%，再限定每份样本拥有整个集合，且每层仍有双方样本。保存各层代码、分母及完整样本损失。另使用含 NP 的严格面板和排除 P 的严格面板。共同面板可能随商品年度而变。
- 主要结局为严格面板 ≥2 项唯一阳性代码。次要结局为 ≥1、≥3、≥5 及阳性代码计数。历史 PTV 按 V/QV、X/QX 已核实注释派生各亚型、并集和重叠。分别构建实际检测面板与严格共同面板 PTV，分析单位为样本。
- 共同 LOD 方案以层内同一代码的最大有效 LOD（ppm）为候选阈值。阳性测得浓度达到阈值时计入。无法比较时记录不确定，并给出计数上下界。上下界跨越门槛时二元结局为缺失。含 BQL 的正式检出以原始数值判定阈值，单列记录数。没有用 LOD 替代 LOQ 或插补浓度。
''')
    write(out/'Step1_质量审核报告.md',f'''# USDA AMS PDP Step 1 质量审核

**PASS**。时间 {metrics['timestamp']}。重新读取记录布局并复算全部 {len(checks)} 项给定数值及 10 个发布年度。关联 {n(n_join)} 条鲜果蔬检测记录，样本及检测项目唯一性、年度商品和实验室字段、发布 PTV 三项复现均通过。主队列 {n(len(m))} 个键唯一。每个层至少 2 个检测代码且两组完整覆盖，面板规模中位数 {metrics['median_panel']:g}，范围 {metrics['min_panel']}–{metrics['max_panel']}。

主队列 LOD 阈值下的 ≥2 项结局可判定 {n(metrics['lod_samples'])}/{n(len(m))} 份。共同面板 {n(metrics['lod_indeterminate_records'])} 条记录不可判定，{n(metrics['lod_filtered_positive'])} 条正式阳性低于共同 LOD。{n(metrics['lod_outlier_cells'])} 个代码层的峰值超过中位数 10 倍且峰值频率不超过 1%，列出了峰值相关实验室和方法。该规则用于标记，不改写阈值。

所有原始样本的阳性代码数及历史 PTV 亚型均与 Step 0 一致。严格面板 PTV 是实际面板 PTV 的子集。有限身份归并使 {n(metrics['B_to_partialC_lower'])} 份候选样本的计数下降，{n(metrics['B_to_partialC_ge2_drop'])} 份跨过 ≥2 门槛。该有限归并未覆盖所有残留定义，故冻结 B。原始样本筛选完整账本为 `Sensitivity_analysis_cohorts.parquet`，面板和 LOD 等均有逐层清单。通过报告中的测量限制适用于 Step 2A。
''')
    json_write(out/S1DIRS[-1]/'Step1质量关卡.json',metrics)
    logging.info('Step 1 gate PASS: %s samples, %s strata; %s determinate LOD outcomes',len(m),metrics['strata'],metrics['lod_samples'])


if __name__=='__main__':
    main()
