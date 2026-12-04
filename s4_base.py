"""USDA PDP publication freeze. Set PDP_PROJECT to use another project root."""
from pathlib import Path
import pandas as pd, numpy as np, json, os, hashlib
ROOT=Path(os.environ.get("PDP_PROJECT",str(Path.cwd())))
s0,s1,s2a,s2b,s3=[next(ROOT.glob('Step '+s+'*')) for s in ('0','1','2A','2B','3')]
OUT=ROOT/'Step 4正式图表与写作冻结'
AUD,TAB,FIG,SUP,SRC,CODE,FREE,OUTLINE,QC=[OUT/n for n in ['01_最终统计复核','02_正文表格','03_正文图片','04_补充材料','05_图表源数据','06_分析及绘图脚本','07_最终统计结果冻结','08_论文写作框架','09_最终编辑审阅与QC']]
for place in [AUD,TAB,FIG,SUP,SRC,CODE,FREE,OUTLINE,QC]: place.mkdir(parents=True,exist_ok=True)
def write(p,s):p.write_text(s,encoding='utf-8')
def csv(d,p):d.to_csv(p,index=False,encoding='utf-8-sig')
def unique(p,name):return next(p.rglob(name))
def read(name,base=s3):return pd.read_csv(unique(base,name+'.csv'),float_precision='round_trip')
def rel(p):return p.relative_to(ROOT).as_posix()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
keys=['common_ge2','ptv_any','common_ptv_any']
ynames=dict(zip(keys,['Co-occurrence (≥2 positive codes)','Any PTV, actual panel','Any PTV, strict common panel']))
def fmt(x,k=2):
 if x==0:return f'{0:.{k}f}'
 while k<12 and round(x,k)==0:k+=1
 return f'{x:+.{k}f}'.replace('-','−')
def ci(x,k=2):return f'{fmt(x.rd_lo*100,k)} to {fmt(x.rd_hi*100,k)}'
def load_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))

