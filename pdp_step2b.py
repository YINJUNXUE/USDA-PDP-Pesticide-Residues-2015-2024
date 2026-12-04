"""Reconcile existing outputs and write the formal protocol without fitting new models."""
import numpy as np
import pandas as pd

from pdp12_common import S1DIRS,S2DIRS
from pdp23_common import DICT,KEYS,LABELS,PLAN_NAMES,SOP,STEP2B_BOOK,USDA,csv_write,json_read,json_write,n,now,paths,pct,pp,sha,workbook,write
from pdp_logistic import crude,estimable
from pdp_step2 import gate_check

SENS=[('S1','实际有效面板','同一已知环境污染物排除口径，所有有效发布阳性项目。ABC 另配对。'),
      ('S2','95%共同面板','两组覆盖≥95%，仅完整覆盖候选集合的样本。同时比较其严格面板。'),
      ('S3','严格面板加共同LOD','商品×发布年×代码的最大有效LOD，数值阳性浓度达到阈值。ABC配对。'),
      ('S4','同实验室双来源','商品×发布年×实验室固定效应。各可估层保留两组及结局变异。'),
      ('S5','纳入NP／排除NP及P','两种严格共同面板与主规则配对。'),
      ('S6','有限身份归并','仅Step 1已证实族，归并底层同一严格面板代码，和主计数配对。'),
      ('S7','剔除边界商品','排除Step 1全部有 boundary 标注的鲜品代码。'),
      ('S8','不同共现阈值','≥1、≥3、≥5及主阈值≥2，分别自然目标和四结局共同可估目标。'),
      ('S9','完整队列直接标准化','130层合并份额作为权重，独立组内层率，保留恒定层。与可估层同法对照。'),
      ('S10','跨结局共同目标','共现、实际及严格面板Any PTV都可估的同一批样本上拟合Model 2。')]


def cohort_summary(frame,scope):
    return dict(target=scope,samples=len(frame),domestic=int(frame.is_import.eq(0).sum()),imported=int(frame.is_import.eq(1).sum()),
          commodities=frame.commodity.nunique(),strata=frame.stratum.nunique(),site_clusters=frame.site_cluster.nunique(),
          **{f'{c}_{o}':int(frame.loc[frame.is_import.eq(z),c].sum()) for c in KEYS for z,o in enumerate(['dom','imp'])})


def main():
    _,s0,s1,a,b,_=paths()
    if (b/'Step2B_冻结清单SHA256.json').exists():
        raise ValueError('A freeze already exists. Do not overwrite registered protocol.')
    b.mkdir(exist_ok=True)
    spec=b/'workbook_inputs'; spec.mkdir(exist_ok=True)
    upstream,_,_=gate_check(s1,a)
    proof=json_read(a/S2DIRS[-1]/'交付核验.json')
    assert upstream['status']=='PASS' and proof['status']=='PASS'
    m=pd.read_parquet(s1/'Main_analysis_cohort.parquet')
    assert m.sample_key.is_unique and m.groupby('stratum').is_import.nunique().eq(2).all()
    assert m.n_panel_100.eq(m.codes_100).all() and m.codes_100.ge(2).all() and not m[KEYS].isna().any().any()
    assert m.ptv_any.eq(m.ptv_exceed|m.ptv_nt).all() and m.common_ptv_any.eq(m.common_ptv_x|m.common_ptv_v).all()
    assert (~m.common_ptv_any|m.ptv_any).all()
    models=pd.read_csv(a/S2DIRS[2]/'递进Logistic与标准化.csv')
    joint=pd.read_csv(a/S2DIRS[2]/'商品交互模型标准化.csv')
    initial=pd.read_csv(a/S2DIRS[-1]/'v1.0_首次拟合留档'/'递进Logistic与标准化.csv').query('model=="Model 2"')
    assert initial[initial.outcome.isin(KEYS)].reason.eq('separation').all()
    lab=pd.read_csv(a/S2DIRS[6]/'敏感性模型.csv')
    d2a=pd.read_csv(a/S2DIRS[1]/'来源和面板粗率与区间.csv')
    d2a=d2a[(d2a.scope=='Strict panel cohort')&(d2a.outcome=='common_ge2')].iloc[0]
    d=crude(m,'common_ge2','完整队列')
    assert all(np.isclose(d[x],d2a[x],rtol=0,atol=1e-11) for x in ['dom_prob','imp_prob','rd','rd_lo','rd_hi'])
    arow=lambda outcome,model: models[(models.outcome==outcome)&(models.model==model)].iloc[0]
    lab_row=lab[(lab.label=='Same-lab fixed-effects common_ge2')&(lab.model=='Model 2')].iloc[0]
    staged=[]; exc=[]; pops=[cohort_summary(m,'完整主队列')]
    for col in KEYS+['shared']:
        use=KEYS if col=='shared' else [col]
        t=estimable(m,use); name='三项结局共同可估' if col=='shared' else LABELS[col]+' 可估'
        summary=cohort_summary(t,name)
        pops.append(summary|dict(excluded=len(m)-len(t),excluded_strata=m.stratum.nunique()-t.stratum.nunique()))
        for st,f in m.loc[~m.sample_key.isin(t.sample_key)].groupby('stratum'):
            constants=', '.join(f'{x}={int(f[x].iloc[0])}' for x in use if f[x].nunique()==1)
            exc.append(dict(target=name,stratum=st,commod=f.commodity.iloc[0],year=f.year.iloc[0],reason='恒定结局 '+constants,**{x:cohort_summary(f,name)[x] for x in
              ['samples','domestic','imported',*('common_ge2_'+o for o in ['dom','imp']),*('ptv_any_'+o for o in ['dom','imp']),*('common_ptv_any_'+o for o in ['dom','imp'])]}))
        if col=='shared':
            continue
        record=arow(col,'Model 2')
        assert all(record[x]==y for x,y in [('n',len(t)),('strata',t.stratum.nunique()),('commodities',t.commodity.nunique()),('clusters',t.site_cluster.nunique()),
             ('n_dom',int(t.is_import.eq(0).sum())),('n_imp',int(t.is_import.eq(1).sum())),('events_dom',int(t.loc[t.is_import.eq(0),col].sum())),('events_imp',int(t.loc[t.is_import.eq(1),col].sum()))])
        assert models[models.outcome.eq(col)].n.nunique()==1
        staged.append((LABELS[col]+' 模型N',[67982,63754,63226][KEYS.index(col)],len(t)))
    p=pd.DataFrame(pops).fillna({'excluded':0,'excluded_strata':0})
    e=pd.DataFrame(exc)
    example=pd.read_csv(a/S2DIRS[4]/'商品配对变化.csv').query('contrast == "LOD minus actual" and commodity in ["SP","SN"]')
    official=pd.read_csv(s0/'12_审计中间数据'/'all_annual_reference_rows.csv',dtype={'code':str}).query('sheet=="Commodity" and code in ["SP","SN"]')
    assert np.isclose(example.loc[example.commodity.eq('SP'),'change'].iloc[0],-.2184629,atol=1e-5)
    assert official[official.code.eq('SP')].label.str.contains('Spinach',case=False).all()
    assert official[official.code.eq('SN')].label.str.contains('Snap Peas',case=False).all()
    cross=m.groupby(['STATE','SITE','site_cluster']).agg(samples=('sample_key','size'),years=('year','nunique'),
          first_release=('year','min'),last_release=('year','max'),facility_types=('DISTTYPE','nunique')).reset_index()
    check_sites=m.STATE.str.fullmatch('[A-Z]{2}',na=False)&m.SITE.str.fullmatch('[0-9]{4}',na=False)&m.SITE.ne('0000')
    assert check_sites.all() and m.site_cluster.eq(m.STATE+'_'+m.SITE).all() and cross.site_cluster.is_unique
    site_yr=m.groupby(['year','site_cluster']).size().rename('samples').reset_index()
    site_sum=pd.DataFrame([dict(cluster_definition='State × site',n_sites=len(cross),multi_year=int(cross.years.gt(1).sum()),
       changed_facility_type=int(cross.facility_types.gt(1).sum()),min=int(cross.samples.min()),p25=cross.samples.quantile(.25),
       median=cross.samples.median(),p75=cross.samples.quantile(.75),max=int(cross.samples.max()),missing=int((~check_sites).sum()),
       year_specific_clusters=len(site_yr))])
    res=[('主队列',68753,len(m)),('本土',45333,int(m.is_import.eq(0).sum())),('进口',23420,int(m.is_import.eq(1).sum())),
         ('商品',53,m.commodity.nunique()),('商品×发布年度层',130,m.stratum.nunique()),('严格面板中位数',187,m.groupby('stratum').codes_100.first().median()),
         *staged,*[(f'共现 {model} 概率差（百分点）',value,round(arow('common_ge2',model).rd*100,2)) for model,value in [('Model 0',-5.94),('Model 1',2.23),('Model 2',.84)]],
         ('实际 Any PTV调整（百分点）',2.42,round(arow('ptv_any','Model 2').rd*100,2)),('严格 Any PTV调整（百分点）',2.15,round(arow('common_ptv_any','Model 2').rd*100,2)),
         ('同实验室共现调整（百分点）',.42,round(lab_row.rd*100,2)),('商品交互模型覆盖',38,len(joint))]
    check=pd.DataFrame(res,columns=['检查指标','应复核值','复核结果']);check['状态']=np.where(check.应复核值.eq(check.复核结果),'PASS','FAIL')
    assert check.状态.eq('PASS').all()
    stamp=now()
    for table,name in [(check,'关键预验证数值复核'),(p,'总体组成与分母'),(e,'恒定结局排除层与分组事件'),(cross,'站点代码跨年审计'),
                       (site_yr,'按发布年度的站点代码及簇大小'),(example,'SP与SN配对证据'),(official,'SP与SN年度商品字典核对')]:
        csv_write(table,b/(name+'.csv'))
    plan=f'''# USDA AMS PDP Step 2B 正式统计分析计划

版本 1.0，编制时间 {stamp}（中国标准时间）。2015–2024 年 USDA PDP 发布样本的重复横断面二次分析。既往 Step 2A 使用相同数据做过探索。此方案锁定后进入正式运行，科学证据继续按同数据分析解释。[USDA PDP 数据发布](https://www.ams.usda.gov/datasets/pdp/pdpdata)

**目标**是在商品×发布年和相同检测机会内，量化非混合进口相对于本土的检测项目级共现和历史 Any PTV。主结局为严格共同面板中至少 2 项唯一阳性农药相关检测代码，排除官方环境污染物与边缘性能未检出 NP。关键次要报告实际与严格面板 Any PTV。其他次要阈值为 ≥1、≥3、≥5。超限量仅描述，无既定限量在事件和覆盖关卡通过时按同框架调整。

## 主模型与估计

- Model 0 仅有产地指示。Model 1 加商品×发布年度固定效应。Model 2 加实际采样季节及 `No Claim / Organic / Other or missing claim` 原产品声明类别。Model 2 为主调整模型，逻辑回归二项极大似然。
- 每个结局用同一可估队列运行三模型。主要差为以该队列协变量分布标准化的进口减本土概率差。两组分别设定产地后求预测平均，提供两组概率和区间。aOR 为补充。推断以采样州×发布站点代码聚簇，CR1 小样本修正、delta method、t 分位数自由度 G−1。推断条件于样本协变量分布和直接标准化经验权重。
- 保留既往含实验室主模型的分离档案。Model 2 不添加独立实验室效应。同实验室敏感性使用双来源且可估的商品×发布年度×实验室固定效应。PTV 模型常规关卡仍为两组各≥20 事件、≥30 个双来源事件变异层及覆盖≥90% 的主队列。共同目标复算按交集层单独记录覆盖并核查两组各≥20 PTV 事件及≥30 个层。
- 跨结局共同目标仅含共现、实际 Any PTV、严格 Any PTV 各有层内变异的同一批双来源样本。分别拟合 Model 2，跨结局并列概率差。无需跨结局联立检验。
- 商品交互模型采用与 Step 2A 相同的冻结规则。同期估计样本两组各≥50、各≥5 事件及≥5 非事件、≥8 个站点簇。共同模型含商品年、产地、产地×商品、季节、声明。以各商品本身的可估样本分布标准化。总体 Wald 评估全部 K−1 产地×商品系数，使用 CR1 交互协方差。只有实际交互列全可估、协方差子矩阵正定且满秩、条件数≤1e12、簇数大于检验维数才报告 F(q,G−1) 与 P。商品区间探索性呈现。
- S9 完整主队列直接标准化以 130 个商品×发布年层的合并 N 占比为权重，计算两组带权层内实测概率，保留全阴性或全阳性层。固定权重下按两组层内二项率残差构造州×站点簇影响函数，G/(G−1) 校正及 t 区间。另在各模型可估层重新归一化，核查去除恒定层的影响。该估计控制商品年结构，季节及产品声明由 Model 2 另行调整。
- 主要聚簇依据发布采样州与四位站点代码。已核查字段格式及缺失、十年重现和簇规模。2025 年 SOP 支持代码管理与跨年保留规则，公开文件无法逐地址核查个别迁址。另锁定对主要 Model 2 用州×站点×发布年重算区间作为编码假设检查。主报告优先呈现允许跨年度相关的州×站点方案。[USDA 抽样 SOP §5.1.7–5.1.11]({SOP}) · [USDA PDP 字典]({DICT})

## 敏感性方案

'''+'\n'.join(f'- **{k} {title}**　{desc}' for k,title,desc in SENS)+'''

S1/S2/S3/S5/S6/S8 提供具备共同测量支持且所有待比结局在层内变异的配对目标结果。配对概率差的变化区间使用相同州×站点的模型簇影响函数差。S7 延用已冻结边界标签。各模型记录样本键、目标、事件、条目排除、收敛、线性规划分离、秩、协方差、极端预测和区间。独立软件复算三项主要 Model 2。Table 1 以样本量、比例及分布概括。

所有产地比较解释为实际监测样本中的关联。报告主要差异的大小、精度、样本范围和测量稳健性；结局和方案不随 P 值调整。
'''
    write(b/PLAN_NAMES[0],plan)
    def frame_markdown(df):
        return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |',
               *['| '+' | '.join(str(x) for x in r)+' |' for r in df.itertuples(index=False,name=None)]])
    write(b/PLAN_NAMES[1],f'''# Step 2B 估计目标与分析总体

主队列包含 {n(len(m))} 份样本。每个目标内，以所有观察记录作为标准化的经验权重。直接标准化以商品年层样本份额为权重。恒定层是有观测且层内一致的结局，在固定效应 Logistic 中没有有限截距。全部层仍用于完整队列粗率、Table 1 与 S9。三项结局共同可估目标按同一层交集定义。

{frame_markdown(p[['target','samples','domestic','imported','commodities','strata','excluded','excluded_strata']].astype({'excluded':'int','excluded_strata':'int'}))}

三项结局、各产地事件数及各排除层及理由见 `总体组成与分母.csv` 和 `恒定结局排除层与分组事件.csv`。

{len(cross)} 个州×站点簇中，{int(cross.years.gt(1).sum())} 个在多个发布年度出现，{int(cross.years.eq(10).sum())} 个出现于全部十年。站点代码有效率 100%，簇大小中位数 {cross.samples.median():g}，IQR {cross.samples.quantile(.25):g}–{cross.samples.quantile(.75):g}，范围 {cross.samples.min()}–{cross.samples.max()}。同一公开代码下 {int(cross.facility_types.gt(1).sum())} 簇记录有多个分销设施类型。该变量可随采样记录变化，公开表未提供逐年度地址交叉表，故区间另查州×站点×发布年方案。[USDA PDP 抽样 SOP]({SOP})
''')
    write(b/PLAN_NAMES[2],'''# Step 2B 变量及结局定义

- 观测单位为 Step 1 的鲜果蔬样本，键为发布年和样本主键。未知和混合产地排除。主要比较为非混合进口相对于美国本土。年度指发布年度，季节按实际采样日期划分。No Claim 指无声明。
- 按严格共通机会，在商品与发布年度两组全部样本均有合格检测结果的代码范围内判定。排除官方环境污染物及 NP。`O`、`R`、`A` 阳性编码包括可确认的 BQL 阳性。主结局至少 2 个唯一阳性检测代码，补充 ≥1、≥3、≥5 与阳性数。数值 LOQ 未取得。有限身份归并只用于 S6。检测项目不自动等同于有效成分。
- `ptv_any` 为全部实际检测 `ptv_exceed ∪ ptv_nt`。`common_ptv_any` 为严格面板范围内 `common_ptv_x ∪ common_ptv_v`。两类标记分别源于年度发布历史 X/QX 与 V/QV。同样本同时触发两类时 Any PTV 计一次。无、仅 X、仅 V、重叠四类互斥。标记属于推定监测结果。
- 全部有效面板、95% 面板、含 NP 严格面板、排除 P 严格面板、有限身份等口径复用 Step 1。共同 LOD 比较以层内同代码最大有效 LOD。数值不能比较时依上下界决定结局，否则记不可判定。数值 0 与缺失分别保留。
''')
    write(b/PLAN_NAMES[3],f'''# Step 2B 既往问题复核与更正记录

复核时间 {stamp}。{len(check)} 项给定数值全部复现。此记录保存既往文件的原有内容，并为正式报告指定经核实的数值。

| 问题 | 证据 | 正式使用 |
|---|---|---|
| −21.85 个百分点对应商品 | 既往商品配对表 `SP`、ABC 配对 N=1,410，C－A −21.85 个百分点（−35.48 至 −8.21）。Step 0 年度商品字典 `SP` 为 Spinach，`SN` 为 Snap Peas。`SN` 的配对变化约 +0.04 个百分点，N=1,411。磁盘完整报告写的是 Spinach，上一轮对话及既往研究建议出现 Snap Peas／荷兰豆误称。 | 使用菠菜（Spinach，SP）。 |
| 完整队列粗率差区间 | 冻结 Parquet 重新计算分母 45,333/23,420、事件 25,421/11,786，按 634 个州×站点簇汇总两率影响函数差。得到 {pp(d['rd'])}（{pp(d['rd_lo'])} 至 {pp(d['rd_hi'])}）个百分点。与既往基础 CSV、磁盘完整报告一致。上一轮对话的 −6.72 至 −4.79 与该结果不同，其额外精度来源无法从留档输出复现。 | 对话摘要转录不一致。完整队列使用 {pp(d['rd'])}（{pp(d['rd_lo'])} 至 {pp(d['rd_hi'])}）。 |
| 完整队列和 Model 0 | 同目标 Model 0 使用可估共现 N=67,982、127 层，估计 {pp(arow('common_ge2','Model 0').rd)}（{pp(arow('common_ge2','Model 0').rd_lo)} 至 {pp(arow('common_ge2','Model 0').rd_hi)}），样本不同导致真实目标差异。 | 并列两组描述。模型递进图表用 Model 0 同目标粗率。 |
| 模型分母、事件与层数 | 逐结局重建所有恒定层，原始标记和实验室分离史一致。三项主要结局的 Model 0/1/2 在各自目标内分母、地区组及事件完全一致，明细随附。 | 冻结队列和每个结局可估队列分开。 |
| PTV 两面板 | 实际 Any PTV 独立样本 3,675，严格面板 3,375。分别核对历史标记亚型并集及集合包含。 | 在完整队列各自报告，模型基于各自可估层。 |
''')
    checklist=pd.DataFrame([(k,t,x) for k,t,x in SENS],columns=['编号','分析','冻结规则'])
    mods=pd.DataFrame([('Model 0','产地','同结局可估目标'),('Model 1','产地＋商品×发布年固定效应','同目标'),('Model 2','Model 1＋季节＋产品声明','主模型，州×站点CR1'),
         ('商品交互','Model 2＋产地×商品','冻结跨组及事件门槛，CR1 Wald'),('直接标准化','130层合并样本权重','完整目标和同结局可估层目标')],columns=['模型','构成','注意事项'])
    workbook(spec,b/STEP2B_BOOK,模型=mods,敏感性=checklist,既往数值复核=check,模型目标=p,排除层=e,聚簇概况=site_sum,商品名称更正=example)
    used=[s1/'Main_analysis_cohort.parquet',s1/'Sensitivity_analysis_cohorts.parquet',s1/S1DIRS[-1]/'Step1质量关卡.json',
          s1/S1DIRS[0]/'历史PTV标注记录.parquet',s1/S1DIRS[1]/'农药检测代码与身份证据.csv',
          a/S2DIRS[-1]/'交付核验.json',a/S2DIRS[0]/'方案登记.json',a/S2DIRS[0]/'方案修订登记_v1.1.json',
          a/S2DIRS[0]/'Step2A_预验证统计方案.md',a/S2DIRS[0]/'Step2A_预验证统计方案_修订v1.1.md',
          a/S2DIRS[2]/'递进Logistic与标准化.csv',a/S2DIRS[2]/'商品交互模型标准化.csv',a/S2DIRS[1]/'来源和面板粗率与区间.csv',
          a/S2DIRS[4]/'商品配对变化.csv',a/S2DIRS[6]/'敏感性模型.csv',a/S2DIRS[-1]/'v1.0_首次拟合留档'/'递进Logistic与标准化.csv',
          s0/'12_审计中间数据'/'all_annual_reference_rows.csv',s0/'01_原始文件完整性'/'File_manifest.csv']
    locks={f.relative_to(b.parent).as_posix():sha(f) for f in used}
    json_write(b/'方案登记待冻结.json',dict(status='AUDIT PASS',version='1.0',prepared=stamp,checks=len(check),inputs=locks,
         expected=dict(main=len(m),site_clusters=len(cross),shared_n=int(p.iloc[-1].samples),joint_goods=len(joint))))
    print(f'Audit PASS: {len(check)} benchmarks; verified targets, site keys, and corrections. XLSX specification ready.')


if __name__=='__main__':
    main()
