"""Read-only upstream paths and labels for USDA PDP Step 2B and Step 3."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
from zoneinfo import ZoneInfo

from pdp12_common import ROOT,csv_write,json_read,json_write,n,pct,pp,workbook,write

KEYS=['common_ge2','ptv_any','common_ptv_any']
LABELS={'common_ge2':'严格面板共现 ≥2','ptv_any':'实际面板 Any PTV','common_ptv_any':'严格面板 Any PTV',
        'ptv_nt':'实际面板无既定限量 PTV','common_ptv_v':'严格面板无既定限量 PTV',
        'common_ge1':'严格面板共现 ≥1','common_ge3':'严格面板共现 ≥3','common_ge5':'严格面板共现 ≥5',
        'actual_ge2':'全部实际面板 ≥2','p95_ge2':'95% 面板 ≥2','lod_ge2':'共同 LOD ≥2','np_ge2':'含 NP ≥2',
        'no_mp_ge2':'排除 NP 与 P ≥2','partial_ge2':'有限身份归并 ≥2'}
USDA='https://www.ams.usda.gov/sites/default/files/media/PDPAnnualSummary.pdf'
SOP='https://www.ams.usda.gov/sites/default/files/media/PDPSAMPSOP.pdf'
DICT='https://apps.ams.usda.gov/PDP/Docs/PDP%20Search%20App%20Data%20Dictionary.pdf'
DIR3=['01_基础描述','02_递进模型与共同目标','03_商品异质性','04_直接标准化与敏感性',
      '05_PTV补充监管结果','06_模型诊断与样本账本','07_代码与运行日志']
STEP2B_BOOK='Step2B_模型及敏感性分析清单.xlsx'
PLAN_NAMES=['Step2B_正式统计分析计划.md','Step2B_估计目标与分析总体定义.md','Step2B_变量及结局定义.md','Step2B_既往问题复核与更正记录.md']


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def paths():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    base=parser.parse_args().root.resolve()
    locations=tuple(base/x for x in ['原始数据','Step 0数据审计','Step 1分析队列构建','Step 2A候选科学问题预验证','Step 2B正式方案冻结','Step 3正式分析'])
    for root in locations[4:]:
        if any(root.resolve().is_relative_to(x.resolve()) for x in locations[:4]):
            raise ValueError('Output may not be inside immutable upstream inputs')
    return locations


def frozen(p2b):
    lock=json_read(p2b/'Step2B_冻结清单SHA256.json')
    if lock['status']!='PASS':
        raise ValueError('Formal execution requires a passed Step 2B freeze')
    for path,digest in lock['outputs'].items():
        if sha(p2b/path)!=digest:
            raise ValueError(f'Frozen protocol artifact changed: {path}')
    for path,digest in lock['inputs'].items():
        if sha(p2b.parent/path)!=digest:
            raise ValueError(f'Frozen input changed: {path}')
    return lock
