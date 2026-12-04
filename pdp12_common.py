"""Shared paths and serialization for USDA PDP Step 1 and Step 2A."""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
S2DIRS = ['01_统计分析方案','02_基础描述','03_故事1_产地差异与监测错位','04_故事2_PTV类型与贡献',
          '05_故事3_检测可比性','06_模型诊断','07_敏感性分析','08_内部预验证图表','09_文献与官方报告对照','10_代码与运行日志']
S1DIRS = ['01_队列与质控','02_测量规则与代码映射','03_共同面板与LOD','04_代码与运行日志']
YEARS = list(range(2015,2025))
ORIGINS = ['Domestic','Imported']


def paths(stage):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--specs',type=Path)
    args=p.parse_args()
    base=args.root.resolve()
    s0=base/'Step 0数据审计'; s1=base/'Step 1分析队列构建'; s2=base/'Step 2A候选科学问题预验证'
    for d in (s1 if stage==1 else s2,):
        if d.resolve()==s0.resolve() or d.resolve().is_relative_to(s0.resolve()) or d.resolve().is_relative_to((base/'原始数据').resolve()):
            raise ValueError('Output must remain outside original and Step 0 directories')
    out=s1 if stage==1 else s2
    for folder in (S1DIRS if stage==1 else S2DIRS):
        (out/folder).mkdir(parents=True,exist_ok=True)
    specs=(args.specs if args.specs else out/(S1DIRS[-1] if stage==1 else S2DIRS[-1])/'workbook_inputs').resolve()
    if specs.is_relative_to(s0.resolve()) or specs.is_relative_to((base/'原始数据').resolve()):
        raise ValueError('Workbook staging path must be writable and separate from inputs')
    specs.mkdir(parents=True,exist_ok=True)
    return s0,s1,s2,specs


def q(value):
    return "'"+str(value).replace("'","''")+"'"


def write(path,content):
    path.write_text(content.strip()+'\n',encoding='utf-8')


def json_write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n',encoding='utf-8')


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_write(frame,target):
    frame.to_csv(target,index=False,encoding='utf-8-sig')


def workbook(specs,destination,**sheets):
    data={name:{'columns':list(d.columns),'rows':json.loads(d.to_json(orient='values',force_ascii=False,date_format='iso',double_precision=12))}
          for name,d in sheets.items()}
    json_write(specs/(destination.stem+'.json'),dict(destination=str(destination),sheets=data))


def log_at(path):
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
          handlers=[logging.FileHandler(path,mode='w',encoding='utf-8'),logging.StreamHandler()])


def n(v):
    return f'{int(v):,}'


def pct(v):
    return f'{v:.2%}'


def pp(v):
    return f'{100*v:+.2f}'
