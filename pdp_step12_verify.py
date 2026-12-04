"""Independent source, model and workbook checks for USDA PDP Steps 1 and 2A."""
import hashlib
import math

import numpy as np
from openpyxl import load_workbook
import pandas as pd
from PIL import Image
from scipy.special import expit
from scipy.stats import t
import statsmodels.api as sm
from threadpoolctl import threadpool_limits

from pdp12_common import S1DIRS,S2DIRS,csv_write,json_read,json_write,paths
from pdp_step2 import gate_check


def close(x,y,tolerance=1e-9):
    if not np.isclose(x,y,rtol=tolerance,atol=tolerance):
        raise AssertionError(f'Values differ: {x!r} and {y!r}')


def check_workbook(spec_path,book_path):
    spec=json_read(spec_path)
    book=load_workbook(book_path,read_only=True)
    assert book.sheetnames==list(spec['sheets'])
    for name,data in spec['sheets'].items():
        sheet=book[name]
        rows=[data['columns'],*data['rows']]
        if sheet.max_row is None or sheet.max_column is None:
            sheet.calculate_dimension(force=True)
        assert sheet.max_row==len(rows) and sheet.max_column==len(rows[0]),(name,sheet.max_row,sheet.max_column)
        for rn,(expected,actual) in enumerate(zip(rows,sheet.iter_rows(),strict=True),1):
            for cn,(goal,cell) in enumerate(zip(expected,actual,strict=True),1):
                assert cell.data_type!='e',(name,rn,cn,cell.value)
                if isinstance(goal,float):
                    assert isinstance(cell.value,(float,int)) and math.isclose(goal,cell.value,rel_tol=1e-10,abs_tol=1e-10),(name,rn,cn,goal,cell.value)
                else:
                    assert goal==cell.value or goal in (None,'') and cell.value in (None,''),(name,rn,cn,goal,cell.value)
    count=len(book.sheetnames)
    book.close()
    return count


@threadpool_limits.wrap(limits=1)
def independent_model(m,ledger,outcome,result):
    sub=m[m.sample_key.isin(ledger.loc[ledger[outcome],'sample_key'])].reset_index(drop=True)
    assert len(sub)==result['n']
    x=pd.concat([pd.get_dummies(sub.stratum,dtype=float),sub.is_import.astype(float),
                 pd.get_dummies(sub.season,drop_first=True,dtype=float),pd.get_dummies(sub.claim_model,drop_first=True,dtype=float)],axis=1)
    fit=sm.GLM(sub[outcome].astype(int),x,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':sub.site_cluster},tol=1e-9,maxiter=100)
    assert fit.converged
    x0=x.copy();x0['is_import']=0
    x1=x.copy();x1['is_import']=1
    p0=expit(x0.to_numpy()@fit.params.to_numpy());p1=expit(x1.to_numpy()@fit.params.to_numpy())
    grad=(x1.to_numpy().T@(p1*(1-p1))-x0.to_numpy().T@(p0*(1-p0)))/len(x)
    se=np.sqrt(grad@fit.cov_params().to_numpy()@grad)
    rd=p1.mean()-p0.mean(); ci=t.ppf(.975,sub.site_cluster.nunique()-1)*se
    for value,key in [(p0.mean(),'dom_prob'),(p1.mean(),'imp_prob'),(rd,'rd'),(rd-ci,'rd_lo'),(rd+ci,'rd_hi'),(np.exp(fit.params['is_import']),'OR')]:
        close(value,result[key],1e-8)


def main():
    s0,s1,s2,specs=paths(2)
    raw=s0.parent/'原始数据'; logs=s2/S2DIRS[-1]; checks=[]
    gate,plan,amend=gate_check(s1,s2)
    manifest=pd.read_csv(s0/'01_原始文件完整性'/'File_manifest.csv')
    assert set(manifest.path)=={p.relative_to(raw).as_posix() for p in raw.rglob('*') if p.is_file()}
    for row in manifest.itertuples():
        with (raw/row.path).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==row.sha256,row.path
    checks.append(('源目录与Step 0 SHA-256',len(manifest),'PASS'))
    assert plan['timestamp']<amend['timestamp']
    checks.append(('冻结与登记哈希',4,'PASS'))
    m=pd.read_parquet(s1/'Main_analysis_cohort.parquet')
    assert m.sample_key.is_unique and len(m)==gate['main']
    assert m.groupby('stratum').origin_group.nunique().eq(2).all()
    assert m.n_panel_100.eq(m.codes_100).all() and m.codes_100.ge(2).all()
    assert m.common_ge2.eq(m.n_codes_B_common.ge(2)).all()
    assert m.lod_ge2.isna().sum()+gate['lod_samples']==len(m)
    assert m.ptv_any.eq(m.ptv_exceed|m.ptv_nt).all()
    assert m.common_ptv_any.eq(m.common_ptv_x|m.common_ptv_v).all()
    assert (~m.common_ptv_any|m.ptv_any).all()
    checks.append(('队列唯一性、逐样本面板覆盖、结局和PTV并集',len(m),'PASS'))
    z=json_read(logs/'Step2A结果摘要.json')
    assert z['time_completed']>amend['timestamp']
    ledger=pd.read_parquet(s2/S2DIRS[5]/'模型样本可追溯账本.parquet')
    for y in ('common_ge2','ptv_any'):
        r=next(x for x in z['main_models'] if x['outcome']==y and x['model']=='Model 2')
        independent_model(m,ledger,y,r)
    checks.append(('statsmodels独立复算标准化点估计、aOR与区间',2,'PASS'))
    p=pd.DataFrame(z['ptv_parts']).set_index('outcome')
    for pre,any_key in [('actual','ptv_any'),('common','common_ptv_any')]:
        keys=[f'{pre}_{suffix}' for suffix in ['none','x_only','v_only','both']]
        assert sum(p.loc[keys,'events_dom'])==gate['domestic']
        assert sum(p.loc[keys,'events_imp'])==gate['imported']
        close(sum(p.loc[keys[1:],'rd']),p.loc[any_key,'rd'])
    paired=pd.DataFrame(z['measurement']).query('target=="ABC matched"')
    assert len(paired)==3 and paired.n.nunique()==1 and paired.n.iloc[0]==ledger.ABC_paired.sum()
    checks.append(('PTV构成、配对N与估计范围',len(m),'PASS'))
    sheets=check_workbook(s1/S1DIRS[-1]/'workbook_inputs'/'Step1_Master_Summary.json',s1/'Step1_Master_Summary.xlsx')
    sheets+=check_workbook(specs/'Step2A_Master_Summary.json',s2/'Step2A_Master_Summary.xlsx')
    checks.append(('Excel逐单元格核验',sheets,'PASS'))
    files=list((s2/S2DIRS[7]).glob('Figure *.png'))
    assert len(files)==6
    for p in files:
        with Image.open(p) as im:
            assert im.width>700 and im.height>500
            im.verify()
    checks.append(('PNG格式和分辨率',len(files),'PASS'))
    csv_write(pd.DataFrame(checks,columns=['检查项','对象数','状态']),logs/'交付核验.csv')
    json_write(logs/'交付核验.json',dict(status='PASS',workbook_sheets=sheets,figures=len(files),main_n=len(m),raw_n=len(manifest)))
    print(f'PASS: {len(manifest)} source files, {len(m):,} main samples, {sheets} workbook tabs, two independent model checks, six figures')


if __name__=='__main__':
    main()
