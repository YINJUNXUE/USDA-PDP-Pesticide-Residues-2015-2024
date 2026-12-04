"""Auditable descriptive summaries, candidate comparison strata and plotting inputs."""
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
import logging
import re

import duckdb
import numpy as np
import pandas as pd

from audit_ingest import FOLDERS, YEARS, csv_out, json_out, parquet, paths, sql_string
from official_validation import ENV_CODES, ENV_PAGES, official_checks

FRUIT = set('AP AV BB BK BN CA CH CN GF GR KW MA NE OG PC PE PN PU ST TA WM'.split())
VEG = set('AS BR BS CB CE CF CG CL CR CT CU EP GB GK GL GO HP LH LL LT MG MU ON PO PP RD SN SP SS SW TO TT WS'.split())
BOUNDARY = {'PO':'Fresh tuber, retain provisionally', 'SW':'Fresh root, retain provisionally',
            'MU':'Fresh fungus, retain as a culinary vegetable and test exclusion',
            'GB':'Fresh edible pod, retain provisionally','SN':'Fresh edible pod, retain provisionally',
            'BS':'Fresh culinary herb, retain provisionally','CL':'Fresh culinary herb, retain provisionally',
            'CB':'Fresh sweet corn, separate from field corn grain CO',
            'AV':'Fresh avocado assigned to fruit for this audit', 'TT':'Fresh tomatillo assigned to culinary vegetables',
            'AL':'Tree nut, outside candidate fresh produce','PB':'Processed peanut product, outside candidate fresh produce',
            'SY':'Grain soybean, outside candidate fresh produce','CO':'Field corn grain, outside candidate fresh produce',
            'ZD':'Dried pulse, outside candidate fresh produce','ZB':'Canned pulse, outside candidate fresh produce'}
CATEGORIES = [('Frozen produce','AZ BZ CS CZ HZ KZ NZ PS SF SZ'),('Processed produce','AC CC IA IC IE IG IH IP IS NC OL PK RC SC SD TC TP ZB'),
              ('Dried produce or pulses','PD RA ZD'),('Juice','AJ GJ OJ'),('Grains or grain products','CO OA RI SY WF'),
              ('Animal foods','BU CM EG FS HY MK'),('Nuts or peanut products','AL PB'),('Nonfood water','WB')]
ORIGINS = {'1':'Domestic','2':'Imported','3':'Unknown'}
CLAIMS = {'PO':'Organic','NC':'No Claim','PP':'Pesticide-Free','PD':'No Pesticides Detected','OT':'Other Claim','':'Missing'}
DOM_IMP = ('Domestic','Imported')
ORG_NC = ('Organic','No Claim')
BOOKS = {
 'Annual_inventory':0, 'Cross_year_schema':1, 'Sample_linkage_audit':2, 'Official_report_validation':2,
 'Commodity_year_inventory':3, 'Origin_country_audit':3, 'Organic_claim_audit':3,
 'Panel_size_audit':4, 'Panel_overlap_audit':4, 'LOD_LOQ_audit':4, 'Pesticide_identity_audit':5,
 'Cooccurrence_preliminary':5, 'PTV_audit':6, 'Common_support_audit':7, 'Research_feasibility':7,
}


def read_csv(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')


def collect(mid, prefix):
    return pd.concat([pd.read_csv(mid/f'{prefix}_{y}.csv',keep_default_na=False) for y in YEARS], ignore_index=True)


def lookup(codes, sheet):
    a = codes[codes.sheet.eq(sheet)]
    if a.duplicated(['year','code']).any():
        raise ValueError(f'Nonunique reference table: {sheet}')
    return a.set_index(['year','code']).label.to_dict()


def load_data(mid):
    codes = pd.concat([read_csv(mid/f'codes_{y}.csv') for y in YEARS],ignore_index=True)
    codes.year = codes.year.astype(int)
    s = pd.concat([pd.read_parquet(mid/f'samples_{y}.parquet') for y in YEARS], ignore_index=True).fillna({c:'' for c in ['COUNTRY','CLAIM','SOURCE_ID','panel','strict_panel','positives','labs','method_combinations']})
    s = s.rename(columns={'audit_year':'year','COMMOD':'commodity','COUNTRY':'country_code','MONTH':'month','CLAIM':'claim_code'})
    s['sample_key'] = s.year.astype(str)+':'+s.SAMPLE_PK
    if s.sample_key.duplicated().any():
        raise ValueError('Duplicate composite sample keys')
    s['date'] = pd.to_datetime('20'+s.YEAR+s.month+s.DAY,format='%Y%m%d')
    s['collection_year'] = s.date.dt.year
    s['season'] = s.date.dt.month.map({12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'})
    com, country = lookup(codes,'Commodity'),lookup(codes,'Country')
    s['commodity_name'] = [com.get(k,'UNRESOLVED') for k in zip(s.year,s.commodity)]
    cat = {c:g for g,line in CATEGORIES for c in line.split()}
    cat.update({c:'Fresh fruit' for c in FRUIT})
    cat.update({c:'Fresh vegetable' for c in VEG})
    s['category'] = s.commodity.map(cat).fillna('UNRESOLVED')
    s.loc[s.category.isin(['Fresh fruit','Fresh vegetable']) & s.COMMTYPE.ne('FR'),'category'] = 'UNRESOLVED'
    s['fresh'] = s.category.isin(['Fresh fruit','Fresh vegetable'])
    s['food'] = s.category.ne('Nonfood water')
    s['boundary'] = s.commodity.map(BOUNDARY).fillna('')
    s['country_ref'] = [country.get(k,'') for k in zip(s.year,s.country_code)]
    s['mixed'] = s.country_code.str.fullmatch(r'M[A-Z0-9]{2}') & s.country_ref.str.contains(r'/|multi-country',case=False,regex=True)
    s['origin'] = s.ORIGIN.map(ORIGINS).fillna('UNRESOLVED')
    s['origin_group'] = s.origin.mask(s.mixed,'Mixed origin')
    s['country'] = s.country_ref.mask(s.origin.eq('Domestic') & s.country_code.eq(''),'United States (from ORIGIN 1)')
    s['country'] = s.country.mask(s.country_code.eq('') & s.origin.ne('Domestic'),'Unspecified country')
    s['country'] = s.country.mask(s.country.eq(''),'UNRESOLVED code '+s.country_code)
    s['country_key'] = s.country_code.mask(s.origin.eq('Domestic') & s.country_code.eq(''),'US*').mask(s.country_code.eq('') & s.origin.ne('Domestic'),'[blank]')
    s['origin_check'] = np.select(
        [s.origin.eq('Domestic') & s.country_code.eq(''), s.origin.eq('Imported') & s.mixed,
         s.origin.eq('Imported') & (s.country_code.isin(['','UNK'])|s.country_ref.str.contains('unknown',case=False)),
         s.origin.eq('Imported') & s.country_ref.eq(''), s.origin.eq('Domestic') & ~s.country_ref.str.contains('United States|^USA$',case=False),
         s.origin.eq('Imported') & s.country_ref.str.fullmatch('United States|USA',case=False),
         s.origin.eq('Unknown') & s.country_code.ne(''), s.origin.eq('Unknown')],
        ['Domestic blank expected','Mixed within raw import','Import country unknown/missing','Import code absent from annual reference',
         'Domestic country conflict','Import USA conflict','Unknown origin with country code','Unknown origin'], default='Other consistent')
    s['claim'] = s.claim_code.map(CLAIMS).fillna('UNRESOLVED')
    s['valid_sample'] = s.panel_size.fillna(0).gt(0)
    s['no_positive'] = s.valid_sample & s.positive_codes.eq(0)
    s['one_positive'] = s.valid_sample & s.positive_codes.eq(1)
    for n in [1,2,3,5]:
        s[f'ge{n}'] = s.valid_sample & s.positive_codes.ge(n)
    s['lt2'] = s.valid_sample & s.positive_codes.lt(2)
    s['ptv_any'] = s.ptv_rows.gt(0)
    s['ptv_exceed'] = s.exceed_rows.gt(0)
    s['ptv_nt'] = s.nt_rows.gt(0)
    s['ptv_both'] = s.ptv_exceed & s.ptv_nt
    s['ptv_multi'] = s.ptv_codes.gt(1)
    s['ptv_exemption'] = s.exemption_rows.gt(0)
    if not ((s.ptv_exceed|s.ptv_nt)==s.ptv_any).all():
        raise ValueError('PTV union differs from annotation-based summary')
    s['single_lab'] = s.labs.where(~s.labs.str.contains(','),'[multiple labs]').replace('','[missing lab]')
    s['search_id_candidate'] = (s.STATE + s.YEAR + s.month + s.DAY + s.SITE + s.commodity + s.labs + s.SOURCE_ID.str.strip()).where(~s.labs.str.contains(',') & s.labs.ne(''))
    s['panel_signature'] = s.panel.map({x:hashlib.sha256(x.encode()).hexdigest()[:16] for x in s.panel.unique()})
    return s,codes


def stats(s, group=()):
    aggs = dict(n=('sample_key','size'), n_valid=('valid_sample','sum'), n_zero=('no_positive','sum'),
                n_one=('one_positive','sum'), n_ge1=('ge1','sum'), n_ge2=('ge2','sum'), n_ge3=('ge3','sum'),
                n_ge5=('ge5','sum'), n_lt2=('lt2','sum'), ptv_any=('ptv_any','sum'), ptv_exceed=('ptv_exceed','sum'),
                ptv_no_tolerance=('ptv_nt','sum'), ptv_overlap=('ptv_both','sum'), ptv_multiple_codes=('ptv_multi','sum'),
                exemption_samples=('ptv_exemption','sum'), ptv_rows=('ptv_rows','sum'), exceed_rows=('exceed_rows','sum'),
                no_tolerance_rows=('nt_rows','sum'), exemption_rows=('exemption_rows','sum'),
                positive_codes_sum=('positive_evaluable','sum'), positive_median=('positive_evaluable','median'),
                positive_q1=('positive_evaluable',lambda x:x.quantile(.25)),positive_q3=('positive_evaluable',lambda x:x.quantile(.75)))
    a = s.assign(positive_evaluable=s.positive_codes.where(s.valid_sample))
    d = a.groupby(list(group),dropna=False,sort=True).agg(**aggs).reset_index() if group else a.groupby(lambda _:0).agg(**aggs).reset_index(drop=True)
    for c in ('zero','one','ge1','ge2','ge3','ge5'):
        d[f'{c}_rate'] = d[f'n_{c}'].div(d.n_valid.replace(0,np.nan))
    d['ptv_rate'] = d.ptv_any.div(d.n)
    return d


def panel_size(s, keys):
    a = s.assign(panel_x=s.panel_size.where(s.valid_sample))
    g = a.groupby(keys,dropna=False)
    d=g.agg(n=('sample_key','size'),n_valid=('valid_sample','sum'),min=('panel_x','min'),max=('panel_x','max'),
            mean=('panel_x','mean'),sd=('panel_x','std'),median=('panel_x','median'),distinct_panels=('panel_signature','nunique'),
            mean_valid_rows=('valid_rows','mean'),mean_nd_codes=('nd_codes','mean'),mean_strict_codes=('strict_panel_size','mean'))
    d = d.join(g.panel_x.quantile([.05,.25,.75,.95]).unstack().rename(columns={.05:'p05',.25:'q1',.75:'q3',.95:'p95'}))
    bounds = d.assign(low=d.q1-1.5*(d.q3-d.q1), high=d.q3+1.5*(d.q3-d.q1))[['low','high']]
    b = a.join(bounds,on=keys)
    b['outlier'] = b.panel_x.lt(b.low)|b.panel_x.gt(b.high)
    return d.join(b.groupby(keys,dropna=False).outlier.sum()).reset_index()


def panel_comparisons(fresh, mid):
    names = sorted({v for row in fresh.panel.unique() for v in row.split(',') if v})
    code_index = {name:i for i,name in enumerate(names)}
    s = fresh.reset_index(drop=True)
    @lru_cache(maxsize=None)
    def panel_indices(text):
        return tuple(code_index[c] for c in text.split(',') if c)
    mask = np.zeros((len(s),len(names)),dtype=bool)
    strict_mask=np.zeros_like(mask)
    for i,p in enumerate(s.panel):
        mask[i,list(panel_indices(p))] = True
    for i,p in enumerate(s.strict_panel):
        strict_mask[i,list(panel_indices(p))] = True
    valid_signature = s.loc[s.valid_sample].groupby('panel_size').agg(n=('sample_key','size'),distinct_signatures=('panel_signature','nunique')).reset_index()
    comparisons, candidates, membership, project_rows, strict_rows = [],[],[],[],[]
    designs = [('Origin',['commodity','year'],'origin_group',DOM_IMP),('Claim',['commodity','year'],'claim',ORG_NC),
               ('Years',['commodity'],'year',None),('Laboratories',['commodity','year'],'single_lab',None)]
    for design,keys,group,allowed in designs:
        data = s[s.valid_sample & (s[group].isin(allowed) if allowed else True)]
        for k,a in data.groupby(keys):
            info = dict(zip(keys,k if isinstance(k,tuple) else (k,)))
            groups = {label: v.index.to_numpy() for label,v in a.groupby(group)}
            for left,right in itertools.combinations(groups,2):
                if allowed:
                    left,right = allowed
                i,j = groups[left],groups[right]
                l,r = mask[i].mean(axis=0),mask[j].mean(axis=0)
                union, intersection = (l>0)|(r>0),(l>0)&(r>0)
                size_left = set(s.loc[i,'panel_size']); size_right = set(s.loc[j,'panel_size'])
                sig_left = set(s.loc[i,'panel_signature']); sig_right = set(s.loc[j,'panel_signature'])
                comparisons.append(dict(design=design,**info,group_a=left,group_b=right,n_a=len(i),n_b=len(j),
                                        union=union.sum(),intersection=intersection.sum(), jaccard=intersection.sum()/union.sum(),
                                        shared_sizes=len(size_left & size_right),shared_exact_panels=len(sig_left & sig_right),
                                        panel_profiles_a=len(sig_left),panel_profiles_b=len(sig_right)))
                for threshold in (.90,.95,1.0):
                    left_set,right_set=l>=threshold,r>=threshold
                    common = left_set & right_set
                    all_either = (left_set|right_set).sum()
                    ai,bj = (mask[i][:,common].all(axis=1), mask[j][:,common].all(axis=1)) if common.any() else (np.zeros(len(i),bool),np.zeros(len(j),bool))
                    candidates.append(dict(design=design,**info,group_a=left,group_b=right,threshold=threshold,
                      panel_codes=common.sum(),code_union=all_either,jaccard=common.sum()/all_either if all_either else np.nan,
                      n_a=len(i),n_b=len(j),complete_a=ai.sum(),complete_b=bj.sum(),retention_a=ai.mean(),retention_b=bj.mean()))
                    if design in ('Origin','Claim'):
                        labels=[names[c] for c in np.flatnonzero(common)]
                        panel_set=set(labels)
                        for ix in np.concatenate([i[ai],j[bj]]):
                            positive_project = len(panel_set.intersection(s.at[ix,'positives'].split(',')))
                            project_rows.append((design,info['commodity'],info['year'],threshold,s.at[ix,'sample_key'],positive_project))
                        membership.append(dict(design=design,**info,threshold=threshold,codes=','.join(labels)))
                        strict_common=(strict_mask[i].mean(axis=0)>=threshold)&(strict_mask[j].mean(axis=0)>=threshold)
                        si,sj=[strict_mask[idx][:,strict_common].all(axis=1).sum() if strict_common.any() else 0 for idx in (i,j)]
                        strict_rows.append(dict(design=design,**info,threshold=threshold,strict_panel_codes=int(strict_common.sum()),
                            base_panel_codes=int(common.sum()),n_a=len(i),n_b=len(j),strict_complete_a=int(si),strict_complete_b=int(sj)))
    cov=pd.DataFrame(candidates)
    pairs=pd.DataFrame(comparisons)
    project = pd.DataFrame(project_rows,columns=['design','commodity','year','threshold','sample_key','positive_common_codes'])
    project.to_parquet(mid/'common_panel_sample_outcomes.parquet',index=False)
    csv_out(pd.DataFrame(membership),mid/'candidate_panel_codes.csv')
    global_rows=[]
    total_dom=sum(s.origin_group.eq('Domestic')); total_imp=sum(s.origin_group.eq('Imported'))
    for (design,threshold), x in cov[cov.design.isin(['Origin','Claim'])].groupby(['design','threshold']):
        good=x[x.complete_a.gt(0)&x.complete_b.gt(0)&x.panel_codes.ge(2)]
        global_rows.append(dict(design=design,threshold=threshold,strata_compared=len(x),strata_both_retained=len(good),
          commodities=good.commodity.nunique(),years=good.year.nunique(),median_common_codes=good.panel_codes.median(),
          completed_a=int(good.complete_a.sum()),completed_b=int(good.complete_b.sum()),all_eligible_a=int(x.n_a.sum()),all_eligible_b=int(x.n_b.sum()),
          retention_a_in_support=good.complete_a.sum()/x.n_a.sum(),retention_b_in_support=good.complete_b.sum()/x.n_b.sum(),
          retention_a_all_fresh=good.complete_a.sum()/total_dom if design=='Origin' else good.complete_a.sum()/sum(s.claim.eq('Organic')),
          retention_b_all_fresh=good.complete_b.sum()/total_imp if design=='Origin' else good.complete_b.sum()/sum(s.claim.eq('No Claim'))))
    # Pooled thresholds require the same codes in both groups over the whole period.
    pool=[]
    for design, gcol,glabels in [('Origin','origin_group',DOM_IMP),('Claim','claim',ORG_NC)]:
        ii,jj=[s.index[s.valid_sample & s[gcol].eq(label)].to_numpy() for label in glabels]
        for t in (.90,.95,1.0):
            common=(mask[ii].mean(axis=0)>=t)&(mask[jj].mean(axis=0)>=t)
            a,b=[idx[mask[idx][:,common].all(axis=1)] if common.any() else np.array([],int) for idx in (ii,jj)]
            q=s.loc[np.concatenate([a,b])]
            pool.append(dict(design=design,threshold=t,panel_codes=common.sum(),n_a=len(ii),n_b=len(jj),
                 complete_a=len(a),complete_b=len(b),retention_a=len(a)/len(ii),retention_b=len(b)/len(jj),
                 commodities=q.commodity.nunique(),years=q.year.nunique(),codes=','.join(np.array(names)[common])))
    return pairs,cov,pd.DataFrame(global_rows),pd.DataFrame(pool),valid_signature,project,pd.DataFrame(strict_rows)


def support(s, group, labels, strata, name):
    sub = s[s[group].isin(labels)]
    a = stats(sub,[*strata,group])
    wanted=['n','n_valid','n_ge2','n_lt2','ptv_any','ptv_exceed','ptv_no_tolerance']
    w=a.pivot(index=strata,columns=group,values=wanted).fillna(0)
    w=w.reindex(columns=pd.MultiIndex.from_product([wanted,labels]),fill_value=0)
    w.columns=[f'{m}_'+('a' if g==labels[0] else 'b') for m,g in w.columns]
    w=w.reset_index()
    w['comparison']=name
    w['group_a'],w['group_b']=labels
    w['both']=w.n_a.gt(0)&w.n_b.gt(0)
    w['min_max_ratio']=w[['n_a','n_b']].min(axis=1)/w[['n_a','n_b']].max(axis=1)
    w['both_outcome_states_in_both_groups']=w[['n_ge2_a','n_ge2_b','n_lt2_a','n_lt2_b']].min(axis=1).gt(0)
    return w


def lod_and_ptv(out, mid, samples, codes):
    sql_mid=sql_string(mid/'results_*.parquet')
    with duckdb.connect(config={'threads':8,'memory_limit':'9GB'}) as con:
        con.register('sample_info',samples[['year','SAMPLE_PK','origin_group','fresh','food']])
        con.execute(f'''CREATE VIEW r AS SELECT t.*, s.origin_group, s.fresh, s.food,
          CASE WHEN lod_value>0 AND isfinite(lod_value) THEN lod_value*ppm_multiplier END AS lod_ppm,
          conc_value*ppm_multiplier AS conc_ppm
          FROM read_parquet({sql_mid}) t LEFT JOIN sample_info s ON s.year=t.audit_year AND s.SAMPLE_PK=t.SAMPLE_PK''')
        lod = con.execute('''SELECT audit_year AS year, coalesce(CONUNIT,'[blank]') AS unit, valid, mean_status,
          count(*) AS result_rows, count(lod_value) AS numeric_lod, count(lod_ppm) AS positive_lod_with_unit,
          count(*) FILTER(WHERE lod_value=0) AS lod_zero, count(*) FILTER(WHERE lod_value<0 OR NOT isfinite(lod_value)) AS lod_invalid,
          count(*) FILTER(WHERE nullif(trim(LOD),'') IS NOT NULL AND lod_value IS NULL) AS lod_non_numeric,
          count(*) FILTER(WHERE conc_value=0) AS concentration_zero,
          count(*) FILTER(WHERE conc_value<0 OR NOT isfinite(conc_value)) AS concentration_invalid,
          count(*) FILTER(WHERE positive AND conc_value IS NULL) AS positive_missing_concentration,
          count(*) FILTER(WHERE positive AND conc_ppm<lod_ppm) AS positive_below_stated_lod,
          count(*) FILTER(WHERE positive AND trim(ANNOTATE) LIKE 'Q%') AS positive_bql_rows, min(lod_ppm) AS min_ppm,
          max(lod_ppm) AS max_ppm FROM r GROUP BY ALL ORDER BY ALL''').df()
        query = '''SELECT audit_year AS year, COMMOD AS commodity, PESTCODE AS code, origin_group, LAB AS lab, fresh,
          count(*) AS n_valid_results, count(lod_ppm) AS n_positive_unit_lod, count(DISTINCT lod_ppm) AS n_distinct_lod,
          min(lod_ppm) AS min_lod_ppm, quantile_cont(lod_ppm,.5) AS median_lod_ppm, max(lod_ppm) AS max_lod_ppm,
          count(*) FILTER(WHERE positive) AS positive_rows FROM r WHERE valid GROUP BY ALL'''
        parquet(con,query,mid/'lod_by_code_commodity_year_origin_lab.parquet')
        tc = '''SELECT audit_year AS year, COMMOD AS commodity, PESTCODE AS code,
              max(lod_ppm) FILTER(WHERE origin_group='Domestic') AS max_domestic_lod_ppm,
              max(lod_ppm) FILTER(WHERE origin_group='Imported') AS max_imported_lod_ppm,
              min(lod_ppm) FILTER(WHERE origin_group='Domestic') AS min_domestic_lod_ppm,
              min(lod_ppm) FILTER(WHERE origin_group='Imported') AS min_imported_lod_ppm,
              quantile_cont(lod_ppm,.5) FILTER(WHERE origin_group='Domestic') AS median_domestic_lod_ppm,
              quantile_cont(lod_ppm,.5) FILTER(WHERE origin_group='Imported') AS median_imported_lod_ppm,
              least(count(lod_ppm) FILTER(WHERE origin_group='Domestic'),count(lod_ppm) FILTER(WHERE origin_group='Imported')) AS minimum_group_lod_records,
              greatest(max_domestic_lod_ppm,max_imported_lod_ppm) AS candidate_ppm
              FROM r WHERE valid AND fresh AND origin_group IN ('Domestic','Imported') GROUP BY ALL
              HAVING minimum_group_lod_records>0'''
        con.execute(f'CREATE TEMP TABLE thresh AS {tc}')
        detail = '''SELECT t.*, count(*) FILTER(WHERE r.positive AND r.origin_group='Domestic') AS positive_domestic,
          count(*) FILTER(WHERE r.positive AND r.origin_group='Imported') AS positive_imported,
          count(*) FILTER(WHERE r.positive AND r.conc_ppm>=t.candidate_ppm AND r.lod_ppm IS NOT NULL AND r.origin_group='Domestic') AS at_threshold_domestic,
          count(*) FILTER(WHERE r.positive AND r.conc_ppm>=t.candidate_ppm AND r.lod_ppm IS NOT NULL AND r.origin_group='Imported') AS at_threshold_imported
          FROM thresh t JOIN r ON t.year=r.audit_year AND t.commodity=r.COMMOD AND t.code=r.PESTCODE
          WHERE r.valid AND r.fresh AND r.origin_group IN ('Domestic','Imported') GROUP BY ALL'''
        parquet(con,detail,mid/'lod_candidate_thresholds.parquet')
        ls=con.execute(f'''SELECT year,count(*) AS comparable_code_commodity_cells,
           count(*) FILTER(WHERE max_domestic_lod_ppm<>max_imported_lod_ppm) AS different_max,
           count(*) FILTER(WHERE median_domestic_lod_ppm<>median_imported_lod_ppm) AS different_median,
           sum(positive_domestic) AS positive_domestic,sum(positive_imported) AS positive_imported,
           sum(at_threshold_domestic) AS at_threshold_domestic,sum(at_threshold_imported) AS at_threshold_imported
           FROM read_parquet({sql_string(mid/'lod_candidate_thresholds.parquet')}) GROUP BY year ORDER BY year''').df()
        lab=con.execute(f'''SELECT year,lab,origin_group,count(*) AS strata,sum(n_valid_results) AS valid_rows,
          sum(n_positive_unit_lod) AS rows_with_lod_and_unit, count(*) FILTER (WHERE n_distinct_lod>1) AS varying_lod_strata
          FROM read_parquet({sql_string(mid/'lod_by_code_commodity_year_origin_lab.parquet')}) GROUP BY ALL ORDER BY ALL''').df()
        ptv=con.execute('''SELECT audit_year AS year, COMMOD AS commodity, PESTCODE AS code, ANNOTATE AS annotation,
           annotation_status, origin_group,fresh,count(*) AS n_result_rows,count(DISTINCT SAMPLE_PK) AS n_samples,
           count(*) FILTER(WHERE NOT positive) AS not_mean_positive FROM r WHERE ptv OR annotation_status='exemption'
           GROUP BY ALL ORDER BY ALL''').df()
        parquet(con,"SELECT * FROM r WHERE ptv OR annotation_status='exemption'",mid/'ptv_flagged_results.parquet')
        tol=codes[codes.sheet.eq('Tolerance')][['year','code','label','value3','value4','value5','value6']]
        con.register('tolerance',tol)
        tq='''SELECT year,code,label AS commodity,count(*) AS reference_rows,count(DISTINCT value3) AS distinct_levels
              FROM tolerance GROUP BY ALL'''
        tcheck=con.execute(f'''WITH t AS ({tq}), a AS (SELECT audit_year AS year,PESTCODE AS code,COMMOD AS commodity,count(*) AS n
          FROM r GROUP BY ALL) SELECT a.year,sum(n) AS results,sum(n) FILTER(WHERE t.year IS NULL) AS missing_tolerance_rows,
          count(*) FILTER(WHERE t.year IS NULL) AS missing_pairs,
          count(*) FILTER(WHERE reference_rows>1) AS ambiguous_pairs,count(*) FILTER(WHERE distinct_levels>1) AS conflicting_level_pairs
          FROM a LEFT JOIN t USING(year,code,commodity) GROUP BY a.year ORDER BY a.year''').df()
        pst=con.execute('''SELECT audit_year AS year, PESTCODE AS code, count(*) AS result_rows,
          count(*) FILTER(WHERE valid) AS valid_rows,count(*) FILTER(WHERE positive) AS positive_rows,
          count(*) FILTER(WHERE ptv) AS ptv_rows,count(DISTINCT SAMPLE_PK) FILTER(WHERE positive) AS positive_samples
          FROM r GROUP BY ALL ORDER BY ALL''').df()
    return lod,ls,lab,ptv,tcheck,pst


def code_changes(codes):
    a=codes[~codes.sheet.eq('Tolerance')]
    d=a.groupby(['sheet','code']).agg(years=('year',lambda x:', '.join(map(str,sorted(x.unique())))),
         distinct_labels=('label','nunique'), labels=('label',lambda x:' | '.join(sorted(set(x))))).reset_index()
    return d[d.distinct_labels.gt(1)]


def wb(out, workbook, **sheets):
    mid=out/FOLDERS[11]/'workbook_inputs'
    mid.mkdir(exist_ok=True)
    data={}
    for name, frame in sheets.items():
        if len(frame)>12000:
            csv_out(frame,out/FOLDERS[BOOKS.get(workbook,11)]/f'{workbook}_{name}_full.csv')
            frame=frame.head(1000)
            name=(name[:23]+' preview')[:31]
        data[name]=dict(columns=list(frame.columns),rows=json.loads(frame.to_json(orient='values',force_ascii=False,date_format='iso')))
    dest=(out/FOLDERS[BOOKS[workbook]] if workbook in BOOKS else out)/(workbook+'.xlsx')
    json_out(dict(destination=str(dest),sheets=data),mid/f'{workbook}.json')


def main():
    args=paths(); out=args.out; mid=out/FOLDERS[11]
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
      handlers=[logging.FileHandler(out/FOLDERS[9]/'summary.log',mode='w',encoding='utf-8'),logging.StreamHandler()])
    annual=pd.read_csv(mid/'annual_ingest.csv')
    if list(annual.year)!=YEARS:
        raise ValueError('Annual ingestion is incomplete')
    s,codes=load_data(mid)
    food=s[s.food]; f=s[s.fresh]
    s.to_parquet(mid/'samples_all_audited.parquet',index=False)
    f.to_parquet(mid/'fresh_candidates.parquet',index=False)
    logging.info('Sample enrichment: total=%s food=%s fresh=%s',len(s),len(food),len(f))
    states=collect(mid,'states'); field_profile=collect(mid,'profile'); changes=code_changes(codes)
    csv_out(codes,mid/'all_annual_reference_rows.csv')
    csv_out(field_profile,out/FOLDERS[1]/'field_profiles.csv')
    members=pd.read_csv(out/FOLDERS[0]/'ZIP_members.csv')
    manifest=pd.read_csv(out/FOLDERS[0]/'File_manifest.csv',keep_default_na=False)
    cov_refs=codes.groupby(['year','sheet']).size().rename('reference_rows').reset_index()
    all_annual=stats(s,['year']); fresh_annual=stats(f,['year']); food_annual=stats(food,['year'])
    validations=official_checks(args.raw,s,codes)
    validation_count=validations.groupby(['status']).size().rename('n_checks').reset_index()
    csv_out(validations,out/FOLDERS[2]/'official_report_validation.csv')
    logging.info('Official validation: %s',dict(zip(validation_count.status,validation_count.n_checks)))
    annual=annual.merge(s.groupby('year').agg(commodities=('commodity','nunique'),multiple_labs=('single_lab',lambda x:x.eq('[multiple labs]').sum()),
             search_id_missing=('search_id_candidate',lambda x:x.isna().sum()),search_id_duplicate_rows=('search_id_candidate',lambda x:x.dropna().duplicated().sum())).reset_index(),on='year')
    annual['collection_release_year_difference']=annual.year.map(s.assign(outside=s.collection_year.ne(s.year)).groupby('year').outside.sum())
    annual=annual.merge(food_annual[['year','n']].rename(columns={'n':'food_samples'}),on='year').merge(fresh_annual[['year','n']].rename(columns={'n':'fresh_samples'}),on='year')
    pk=s.groupby('SAMPLE_PK').year.agg(['size','min','max']).reset_index().rename(columns={'size':'years_seen','min':'first_year','max':'last_year'})
    id_check=pd.DataFrame([dict(key='SAMPLE_PK',distinct=s.SAMPLE_PK.nunique(),duplicate_extra_rows=len(s)-s.SAMPLE_PK.nunique(),shared_across_years=pk.years_seen.gt(1).sum()),
                    dict(key='year + SAMPLE_PK',distinct=s.sample_key.nunique(),duplicate_extra_rows=s.sample_key.duplicated().sum(),shared_across_years=0),
                    dict(key='Search App candidate ID',distinct=s.search_id_candidate.nunique(),duplicate_extra_rows=s.search_id_candidate.dropna().duplicated().sum(),
                         shared_across_years=s.dropna(subset=['search_id_candidate']).groupby('search_id_candidate').year.nunique().gt(1).sum(),missing=s.search_id_candidate.isna().sum())])
    dup_id=s.loc[s.search_id_candidate.notna() & s.search_id_candidate.duplicated(keep=False),['year','sample_key','search_id_candidate','labs','commodity','date']]
    csv_out(pk,out/FOLDERS[2]/'annual_key_reuse.csv')
    code_name=s.groupby('commodity').commodity_name.agg(lambda x: x.iloc[-1]).to_dict()
    commodity = s.groupby(['commodity','category']).agg(samples=('sample_key','size'),years=('year',lambda x:','.join(map(str,sorted(x.unique())))),
       n_years=('year','nunique'),first_year=('year','min'),last_year=('year','max'),types=('COMMTYPE',lambda x:','.join(sorted(set(x))))).reset_index()
    def cycles(years):
        ys=list(map(int,years.split(',')))
        groups=[list(g) for _,g in itertools.groupby(enumerate(ys),key=lambda pair:pair[1]-pair[0])]
        return ', '.join(str(g[0][1]) if len(g)==1 else f'{g[0][1]}–{g[-1][1]}' for g in groups)
    commodity['continuous_cycles']=commodity.years.map(cycles)
    commodity['reentries']=commodity.continuous_cycles.str.count(',')
    commodity['commodity_name']=commodity.commodity.map(code_name)
    commodity['boundary_note']=commodity.commodity.map(BOUNDARY).fillna('')
    act=s.assign(collection_month=s.date.dt.to_period('M').astype(str))
    actual_dates=act.groupby(['commodity','year','collection_month']).size().rename('samples').reset_index()
    def month_runs(series):
        periods=sorted(set(pd.PeriodIndex(series,freq='M')))
        runs=[list(g) for _,g in itertools.groupby(enumerate(periods),key=lambda x:x[1].ordinal-x[0])]
        return ', '.join(str(g[0][1]) if len(g)==1 else f'{g[0][1]}–{g[-1][1]}' for g in runs)
    commodity=commodity.merge(act.groupby('commodity').collection_month.agg(month_runs).rename('actual_month_cycles').reset_index(),on='commodity')
    years_data=stats(s,['commodity','year'])
    months=s.groupby(['commodity','year']).month.agg(lambda x:', '.join(sorted(set(x)))).rename('actual_months').reset_index()
    all_pairs=pd.MultiIndex.from_product([sorted(s.commodity.unique()),YEARS],names=['commodity','year']).to_frame(index=False)
    cy=all_pairs.merge(years_data,on=['commodity','year'],how='left').merge(months,on=['commodity','year'],how='left')
    cy['state']=np.select([cy.n.isna(),cy.n_valid.eq(0),cy.n_ge1.eq(0)],['Not sampled','Sampled, no valid panel','Sampled, no detected codes'],default='Sampled, detected codes')
    cy['commodity_name']=cy.commodity.map(code_name)
    cw=years_data.pivot(index='commodity',columns='year',values='n').reset_index();cw.columns=cw.columns.map(str)
    origin=stats(s,['year','origin_group']); origin_fresh=stats(f,['year','origin_group']); country=stats(s,['country_key','country']); country_f=stats(f,['country_key','country']);
    country_meta=s.groupby(['country_key','country']).agg(n_commodities=('commodity','nunique'),n_years=('year','nunique'),years=('year',lambda x:', '.join(map(str,sorted(x.unique()))))).reset_index()
    country=country.merge(country_meta,on=['country_key','country']).merge(country_f[['country_key','country','n','n_ge2','ptv_any']].rename(columns={'n':'fresh_n','n_ge2':'fresh_ge2','ptv_any':'fresh_ptv'}),on=['country_key','country'],how='left')
    geo=stats(f,['commodity','country_key','country']); geo_a=stats(s,['commodity','country_key','country']); geo_y=stats(s,['year','country_key','country'])
    matrix=geo.pivot_table(index='commodity',columns='country_key',values='n',aggfunc='sum',fill_value=0).reset_index()
    country_cells = stats(f[f.origin_group.isin(DOM_IMP)],['commodity','year','country_key','country','origin_group'])
    dom_cells=country_cells[country_cells.origin_group.eq('Domestic')].groupby(['commodity','year'])[['n','n_ge2','n_lt2','ptv_any']].sum().add_prefix('domestic_').reset_index()
    country_support=country_cells[country_cells.origin_group.eq('Imported') & ~country_cells.country_key.isin(['UNK','[blank]']) & ~country_cells.country.str.startswith('UNRESOLVED')].merge(dom_cells,on=['commodity','year'],how='left')
    country_support['both_groups']=country_support.domestic_n.gt(0)
    country_support['both_20_and_two_outcomes']=country_support[['n','domestic_n']].min(axis=1,skipna=False).ge(20) & country_support[['n_ge2','n_lt2','domestic_n_ge2','domestic_n_lt2']].min(axis=1,skipna=False).gt(0)
    organic={
      'Annual all':stats(s,['year','claim']), 'Annual fresh':stats(f,['year','claim']),
      'Commodity fresh':stats(f,['commodity','claim']),'Commodity year claim':stats(f,['commodity','year','claim']),
      'Commodity origin claim':stats(f,['commodity','origin_group','claim']), 'Origin claim fresh':stats(f,['origin_group','claim'])}
    logging.info('Starting panel composition comparisons for %s fresh samples',len(f))
    pairs,cov,cov_global,pool,sizes,project,strict_candidates=panel_comparisons(f,mid)
    logging.info('Panel composition: %s comparisons, %s candidate strata, %s eligible sample-panel records',len(pairs),len(cov),len(project))
    s_panel=panel_size(s,['year']); f_panel=panel_size(f,['year']); pc=panel_size(f,['commodity','origin_group'])
    pcy=panel_size(f,['commodity','year','origin_group']); pl=panel_size(f,['year','single_lab']); pcl=panel_size(f,['commodity','year','single_lab'])
    lod,ls,lab,ptv,tol,pest=lod_and_ptv(out,mid,s,codes)
    logging.info('LOD detail, PTV and historical tolerance coverage exported')
    identities=codes[codes.sheet.eq('Pest Code')][['year','code','label','value3','value4','source']].rename(columns={'value3':'reference_test_class','value4':'official_results_count'})
    identities=pest.merge(identities,on=['year','code'],how='outer',validate='one_to_one')
    identities['identity_flag']=identities.label.fillna('').map(lambda label: 'UNRESOLVED' if not label else
       'Name flags metabolite or derivative' if re.search(r'metabolite|degrad|sulfone|sulfoxide|oxon|desethyl|desmethyl|hydroxy|desulfinyl',label,re.I) else
       'Name flags composite or convention' if re.search(r'\b(sum|total|combined|expressed as)\b|\+',label,re.I) else
       'Name flags isomer or stereochemistry' if re.search(r'isomer|\bcis\b|\btrans\b|\benantiomer|[op],\s*[op][’\']',label,re.I) else 'Identity not resolved by name alone')
    identities['candidate_counting_unit']='Annual validated detection code; no parent mapping frozen'
    identities['environmental_appendix_code']=identities.code.isin(ENV_CODES)
    identities['environmental_appendix_pdf_pages']=identities.year.map(ENV_PAGES).where(identities.environmental_appendix_code,'')
    same_label=identities.dropna(subset=['label','code']).groupby('label').agg(codes=('code',lambda x:', '.join(sorted(set(x)))),n_codes=('code','nunique')).reset_index().query('n_codes > 1')
    switches=changes[changes.sheet.eq('Pest Code')]
    supports={}
    for name,group,labels in [('Origin','origin_group',DOM_IMP),('Claim','claim',ORG_NC)]:
        for suffix,keys in [('commodity',['commodity']),('year',['commodity','year']),('season',['commodity','year','season']),('lab',['commodity','year','single_lab']),('exact panel',['commodity','year','panel_signature'])]:
            supports[f'{name} {suffix}']=support(f,group,labels,keys,name)
    summary_support=[]
    for design,d in supports.items():
        for threshold in [1,20,50,100,200]:
            good=d[d.n_a.ge(threshold)&d.n_b.ge(threshold)]
            summary_support.append(dict(design=design,minimum_per_group=threshold,total_strata=len(d),strata_both=len(good),commodities=good.commodity.nunique(),
                both_outcome_states_in_both_groups=good.both_outcome_states_in_both_groups.sum(),n_a=good.n_a.sum(),n_b=good.n_b.sum(),
                cooccurrence_a=good.n_ge2_a.sum(),cooccurrence_b=good.n_ge2_b.sum(),negative_a=good.n_lt2_a.sum(),negative_b=good.n_lt2_b.sum(),
                ptv_a=good.ptv_any_a.sum(),ptv_b=good.ptv_any_b.sum()))
    summary_support=pd.DataFrame(summary_support)
    cp=project.merge(f[['sample_key','origin_group','claim','ptv_any','ptv_exceed','ptv_nt']],on='sample_key',validate='many_to_one')
    cp['group']=cp.origin_group.where(cp.design.eq('Origin'),cp.claim)
    cp['positive']=cp.positive_common_codes.ge(2);cp['negative']=~cp.positive
    cps=cp.groupby(['design','commodity','year','threshold','group']).agg(n=('sample_key','size'),positive=('positive','sum'),negative=('negative','sum'),
          any_ptv=('ptv_any','sum'),exceed=('ptv_exceed','sum'),no_tolerance=('ptv_nt','sum')).reset_index()
    cps.to_csv(out/FOLDERS[7]/'candidate_panel_stratum_events.csv',encoding='utf-8-sig',index=False)
    overall=pd.concat([stats(s).assign(population='All PDP samples'),stats(food).assign(population='Food samples'),stats(f).assign(population='Fresh candidates')],ignore_index=True)
    evidence=build_feasibility(f,summary_support,cov_global,pool,ls,country_support)
    official_missing=pd.DataFrame([
        dict(item='Numerical LOQ',status='UNAVAILABLE',use='BQL can be identified from annual annotation, numerical LOQ requires additional annual laboratory/commodity data'),
        dict(item='Production methods for NC',status='UNAVAILABLE',use='No Claim only'),
        dict(item='Parent/metabolite mappings across matrices',status='UNRESOLVED',use='Appendix labels identify subsets and some totals, systematic equivalence mapping not established'),
        dict(item='Annual EPA tolerance snapshot',status='AVAILABLE',use='Use annual workbook Tolerance tab for audit. Generic web export is a navigation-only file.'),
        dict(item='Historical method and rotation files',status='AVAILABLE',use='Local official reference materials; realized collection months derived from sample table'),
    ])
    results_rollup=lod.groupby('valid').agg(result_rows=('result_rows','sum'),lod_numeric=('numeric_lod','sum'),lod_with_unit=('positive_lod_with_unit','sum')).reset_index()
    summary=dict(annual=annual.to_dict('records'),overall=overall.to_dict('records'),candidate_category=f.category.value_counts().to_dict(),
      candidate_origin=f.origin_group.value_counts().to_dict(), candidate_claim=f.claim.value_counts().to_dict(),fresh_commodities=f.commodity.nunique(),
      food_commodities=food.commodity.nunique(),raw_files=len(manifest),zip_members=len(members),zip_copy_sha_mismatches=members.loc[~members.local_match,['year','member']].to_dict('records'),
      validation=validation_count.to_dict('records'),valid_lod=results_rollup.to_dict('records'),
      fresh_panel=f.panel_size.describe(percentiles=[.25,.5,.75]).to_dict(), all_panel=s.panel_size.describe(percentiles=[.25,.5,.75]).to_dict(),
      capacity=summary_support.to_dict('records'),common_panel=cov_global.to_dict('records'),pooled_panel=pool.drop(columns='codes').to_dict('records'),
      ptv_fresh_origin=stats(f,['origin_group']).to_dict('records'),tolerance=tol.to_dict('records'),
      feasibility=evidence.to_dict('records'), key_checks=id_check.to_dict('records'),
      mean_rows=states.groupby(['mean_status','MEAN'],dropna=False).result_rows.sum().reset_index().to_dict('records'),
      exact_panel_size_nonunique=int(sizes.distinct_signatures.gt(1).sum()),lod_comparability=ls.to_dict('records'),
      lab_size=int(f.single_lab.nunique()),identity_missing=int(identities.label.isna().sum()),
      country_supported_strata=int(country_support.both_20_and_two_outcomes.sum()))
    # Write metrics before Excel packaging so all reports use the same data backbone.
    json_out(json.loads(pd.Series(summary).to_json(force_ascii=False,default_handler=str)),mid/'summary.json')
    wb(out,'Annual_inventory',年度核验=annual,ZIP成员=members,资料覆盖=official_missing,原始文件=manifest)
    wb(out,'Cross_year_schema',字段概况=field_profile,编码变化=changes,编码表覆盖=cov_refs,年度参考编码=codes[~codes.sheet.eq('Tolerance')],历史限量覆盖=tol)
    wb(out,'Sample_linkage_audit',年度关联=annual,主键验证=id_check,候选搜索ID重复=dup_id,年度流水号复用=pk)
    wb(out,'Official_report_validation',状态汇总=validation_count,逐项核验=validations)
    wb(out,'Commodity_year_inventory',商品=commodity,商品年度状态=cy,样本量矩阵=cw,实采月份=actual_dates,年度全部=all_annual,年度食品=food_annual,年度新鲜=fresh_annual)
    wb(out,'Origin_country_audit',全部产地年度=origin,新鲜产地年度=origin_fresh,来源国=countries_for_wb(country),来源国年度=geo_y,
       新鲜商品来源国=geo,所有商品来源国=geo_a,新鲜矩阵=matrix,编码一致性=s.groupby(['year','origin_check','ORIGIN','country_code','country_ref'],dropna=False).size().rename('n').reset_index())
    wb(out,'Organic_claim_audit',**organic)
    wb(out,'Panel_size_audit',年度全部=s_panel,年度新鲜=f_panel,新鲜商品产地=pc,新鲜商品年度产地=pcy,新鲜年度实验室=pl,新鲜商品年度实验室=pcl,结果码=states)
    wb(out,'Panel_overlap_audit',共同面板汇总=cov_global,全时期共同面板=pool,重叠比较=pairs,阈值分层=cov,排除NP候选=strict_candidates,规模与组成=sizes)
    wb(out,'LOD_LOQ_audit',覆盖单位状态=lod,产地可比阈值=ls,实验室分层=lab,历史限量覆盖=tol,资料覆盖=official_missing)
    wb(out,'Pesticide_identity_audit',年度身份候选=identities,同名不同码=same_label,跨年标签变化=switches,复测审计=annual[['year','exact_duplicate_groups','repeated_sample_code_pairs','repeat_multilab_pairs','repeat_method_variation_pairs','repeat_confirmation_variation_pairs','repeat_reextract_avg_pairs']])
    wb(out,'Cooccurrence_preliminary',总体=overall,年度食品=food_annual,年度新鲜=fresh_annual,
       **{f'新鲜_{k}':stats(f,g) for k,g in [('商品',['commodity']),('产地',['origin_group']),('国家',['country_key','country']),('声明',['claim']),('实验室',['single_lab']),('商品年度',['commodity','year'])]})
    wb(out,'PTV_audit',总体=overall,年度全部=all_annual,年度新鲜=fresh_annual,新鲜商品=stats(f,['commodity']),新鲜产地=stats(f,['origin_group']),
       全部产地=stats(s,['origin_group']),新鲜来源国=country_f,全部来源国=stats(s,['country_key','country']),新鲜商品来源国=geo,全部商品来源国=geo_a,注释与检测代码=ptv)
    wb(out,'Common_support_audit',门槛汇总=summary_support,共同面板事件=cps,来源国支撑=country_support,**supports)
    wb(out,'Research_feasibility',判断=evidence,共同支撑=summary_support,共同面板=cov_global,全时期共同面板=pool,LOD阈值=ls,资料缺口=official_missing)
    wb(out,'Step0_Master_Audit',研究可行性=evidence,总体结果=overall,年度完整性=annual,官方核验=validation_count,官方差异=validations[validations.status.ne('EXACT MATCH')],
       新鲜候选规模=fresh_annual,商品轮换=commodity,产地新鲜=origin_fresh,检测面板=f_panel,共同面板=cov_global,LOD阈值=ls,共同支撑=summary_support,资料缺口=official_missing)
    csv_out(cy,out/FOLDERS[3]/'commodity_year_state.csv')
    csv_out(geo,out/FOLDERS[3]/'fresh_commodity_country.csv')
    csv_out(cov,out/FOLDERS[4]/'candidate_panel_strata.csv')
    csv_out(annual,mid/'final_annual.csv')
    logging.info('Prepared %s workbooks',len(BOOKS)+1)


def countries_for_wb(df):
    return df.sort_values(['country_key','country'])


def build_feasibility(f,supports,panel,pool,lod,country):
    def c(design,n=1):
        return supports[(supports.design.eq(design))&(supports.minimum_per_group.eq(n))].iloc[0]
    origin=c('Origin year'); org=c('Claim year'); hetero=c('Origin commodity',50)
    p=panel[(panel.design.eq('Origin'))&panel.threshold.eq(.95)].iloc[0]
    exceed=int(f.ptv_exceed.sum()); nt=int(f.ptv_nt.sum()); any_ptv=int(f.ptv_any.sum())
    return pd.DataFrame([
      ('多检测项目共现的产地差异','CONDITIONAL GO',f'{int(origin.strata_both)} 个商品×年度有本土及非混合进口，{int(origin.both_outcome_states_in_both_groups)} 层两组均有阳性及阴性',
       '分层面板和LOD可比性仍影响代码计数。需核对同源代码与检出定义。','同商品同年度共同支撑，预先固定检测面板和结果口径。'),
      ('商品级产地异质性','CONDITIONAL GO',f'{int(hetero.commodities)} 个商品累计每组≥50，{int(hetero.both_outcome_states_in_both_groups)} 个均有共现阳性和阴性',
       '跨年累积掩盖同期、季节、实验室支撑和稀疏事件。','逐商品核对同期面板和事件。'),
      ('有机标签差异','CONDITIONAL GO',f'{int(org.strata_both)} 个商品×年度有两类声明，{int(org.both_outcome_states_in_both_groups)} 层两组均有事件状态',
       '有机标签组通常较小，且 NC 只表示无声明。','作为次要标签分析，报告重叠及选择范围。'),
      ('共同检测面板敏感性','GO',f'95%分组覆盖规则下 {int(p.strata_both_retained)} 层双方仍有至少一份完整样本且共同代码≥2',
       '商品年度共同集合可能不同。高覆盖候选集合会筛减样本。','报告严格面板与高覆盖完整样本的并行结果，核对NP。'),
      ('统一检出阈值','CONDITIONAL GO',f'{int(lod.comparable_code_commodity_cells.sum())} 个商品×年度×代码可计算两组最大LOD',
       '数值LOQ缺失，LOD可能随方法与实验室变化。','预定同项目可比阈值，比较保留率、BQL及方法变化。'),
      ('PTV 次要结局（描述）','GO',f'新鲜候选 {any_ptv} 例Any PTV，{exceed} 例超限，{nt} 例无既定限量',
       '分商品年度和实验室后易稀疏，PTV亚型重叠。','描述性报告。调整分析需先审核事件分布、来源与分层可估性。'),
      ('来源国差异','CONDITIONAL GO',f'{int(country.both_20_and_two_outcomes.sum())} 个商品×年度×进口来源组合与本土两组各≥20且有两种结局',
       '同一商品-国家跨年份支持不均，多国标签不能归属单个国家。','限支撑充足的预先定义组合做描述性比较。'),
      ('长期年度趋势','NO GO', '商品轮换与方法、面板、LOD、产地构成随年度变化',
       '年度粗率无法识别长期同一总体变化。','可描述年度结构。若重新定义同商品同检测条件的估计对象，另行评估。'),
      ('整体 Step 0','CONDITIONAL GO','十年原始数据和检测项目级面板可审计，主问题具有共同支撑',
       '需在 Step 1 前冻结可解释的计数、商品边界和分析层级。','可进入 Step 1 的规则制定与敏感性规划。')],
     columns=['研究方向','判断','证据','问题','后续建议'])


if __name__=='__main__':
    main()
