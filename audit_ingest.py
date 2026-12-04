"""Stage 0 ingestion for the USDA AMS PDP annual distribution files."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import io
import json
import logging
from pathlib import Path
import platform
import re
import sys
import zipfile

import duckdb
import pandas as pd
from pypdf import PdfReader

BASE = Path.cwd()
FOLDERS = ['01_原始文件完整性', '02_字段结构与编码', '03_样本关联与官方核验',
           '04_商品及产地审计', '05_检测面板与LOD审计', '06_农药身份与共现审计',
           '07_PTV审计', '08_共同支撑与可行性', '09_审计图表', '10_分析脚本与日志',
           '11_官方补充资料', '12_审计中间数据']
YEARS = list(range(2015, 2025))
SAMPLE = 'SAMPLE_PK STATE YEAR MONTH DAY SITE COMMOD SOURCE_ID VARIETY ORIGIN COUNTRY DISTTYPE COMMTYPE CLAIM QUANTITY GROWST PACKST DISTST'.split()
RESULT = 'SAMPLE_PK COMMOD COMMTYPE LAB PESTCODE TESTCLASS CONCEN LOD CONUNIT CONFMETHOD CONFMETHOD2 ANNOTATE QUANTITATE MEAN EXTRACT DETERMIN'.split()


def paths():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, default=BASE/'原始数据')
    parser.add_argument('--out', type=Path, default=BASE/'Step 0数据审计')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.raw, args.out = args.raw.resolve(), args.out.resolve()
    if not args.raw.is_dir() or args.out.is_relative_to(args.raw):
        raise ValueError('Verify raw input and use a separate output directory')
    for f in FOLDERS:
        (args.out/f).mkdir(parents=True, exist_ok=True)
    return args


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def csv_out(frame, target):
    frame.to_csv(target, index=False, encoding='utf-8-sig')


def json_out(data, target):
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def parquet(con, query, target):
    con.execute(f'COPY ({query}) TO {sql_string(target)} (FORMAT PARQUET, COMPRESSION ZSTD)')


def stream_sha(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def manifest(raw, out):
    files = []
    for p in sorted(x for x in raw.rglob('*') if x.is_file()):
        with p.open('rb') as f:
            magic = f.read(1024)
            f.seek(0)
            digest = stream_sha(f)
        ext = p.suffix.lower()
        issue, detail = '', ''
        try:
            if ext == '.pdf':
                pdf = PdfReader(p)
                detail = f'{len(pdf.pages)} pages; page 1 text chars={len(pdf.pages[0].extract_text() or "")}'
            elif ext in ('.xlsx', '.xls'):
                with pd.ExcelFile(p) as x:
                    detail = f'{len(x.sheet_names)} worksheets'
            elif ext in ('.txt', '.csv', '.json', '.html', '.md'):
                if ext != '.html' and re.search(br'<(?:html|!doctype\s+html)\b', magic, re.I):
                    raise ValueError('HTML signature in a data or text file')
                if ext == '.json':
                    json.loads(p.read_text(encoding='utf-8-sig'))
                detail = 'Expected text signature; annual TXT fully parsed in ingestion'
            elif ext == '.mdb':
                if b'Standard Jet DB' not in magic and b'Standard ACE DB' not in magic:
                    raise ValueError('Unknown Access signature')
                detail = 'Access import template per annual instructions'
            elif ext == '.zip':
                detail = 'See ZIP_members.csv for full extraction and CRC checks'
        except Exception as e:
            issue = f'{type(e).__name__}: {e}'
            logging.error('%s: %s', p, issue)
        years = re.findall(r'(?<!\d)(20(?:1[5-9]|2[0-4]))(?!\d)', p.relative_to(raw).as_posix())
        files.append(dict(path=p.relative_to(raw).as_posix(), extension=ext, year=years[0] if years else '',
                          bytes=p.stat().st_size, sha256=digest, modified_utc=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                          read_check=detail, issue=issue))
    df = pd.DataFrame(files)
    df['identical_physical_files'] = df.groupby('sha256')['path'].transform('size')
    csv_out(df, out/FOLDERS[0]/'File_manifest.csv')
    return df.set_index('path').to_dict('index')


def archive(raw, y, files, mid):
    path, = (raw/'01_年度原始ZIP').glob(f'{y}PDPDatabase.*')
    extracted = raw/'02_年度原始数据解压'/str(y)
    records, inputs = [], {}
    with zipfile.ZipFile(path) as archive_file:
        for entry in archive_file.infolist():
            with archive_file.open(entry) as f:
                digest = stream_sha(f)  # ZipExtFile verifies the CRC on complete consumption.
            copy = extracted/entry.filename
            item = files.get(copy.relative_to(raw).as_posix(), {})
            match = item.get('sha256') == digest
            records.append(dict(year=y, zip=path.name, member=entry.filename, bytes=entry.file_size,
                                crc32=f'{entry.CRC:08x}', crc_pass=True, sha256=digest, local_match=match))
            if not match:
                if copy.exists():
                    logging.warning('ZIP and extracted file differ: %s', copy)
                dest = mid/'verified_zip_members'/str(y)
                dest.mkdir(parents=True, exist_ok=True)
                if Path(entry.filename).name != entry.filename:
                    raise ValueError(f'Unexpected ZIP member {entry.filename}')
                copy = Path(archive_file.extract(entry, dest))
            inputs[entry.filename.lower()] = copy
    return path, inputs, records


def annual_references(path, year):
    refs, lookup = [], {}
    with pd.ExcelFile(path) as x:
        for name in x.sheet_names:
            grid = x.parse(name, header=None, dtype=str, keep_default_na=False).values.tolist()
            header = next(i for i, row in enumerate(grid) if len(row) > 1 and re.search(r'code', str(row[0]), re.I) and row[1])
            display = name.replace(' ', '').lower()
            lookup[display] = {}
            for n, row in enumerate(grid[header+1:], header+2):
                cells = [str(v).strip() for v in row]
                if not cells[0] or not cells[1]:
                    continue
                code, label = cells[:2]
                if display in ('pestcode', 'country', 'tolerance') and code.isdigit():
                    code = code.zfill(3)
                refs.append(dict(year=year, sheet=name, row=n, code=code, label=label,
                                 value3=cells[2] if len(cells)>2 else '', value4=cells[3] if len(cells)>3 else '',
                                 value5=cells[4] if len(cells)>4 else '', value6=cells[5] if len(cells)>5 else '', source=path.name))
                lookup[display][code] = label
    return pd.DataFrame(refs), lookup


def dictionary(path):
    reader = PdfReader(path)
    counts, defs = {}, {}
    table = None
    for page in reader.pages:
        for line in page.extract_text(extraction_mode='layout').splitlines():
            match = re.search(r'Table in Database:\s+(\S+)', line)
            if match:
                table = 'sample' if 'Sample' in match[1] else ('result' if 'Result' in match[1] else 'tolerance')
            count = re.search(r'Contains\s+([\d,]+)', line)
            if count and table:
                counts[table] = int(count[1].replace(',', ''))
            field = re.match(r'\s*([A-Z][A-Z_0-9]*)\s+(Text\s*\(\d+\)|Num\s*\([^)]+\)|Char\s*\(\d+\))\s+(.+)', line)
            if field and table:
                defs[table, field[1]] = (field[2], field[3].strip())
    return counts, defs


def read_txt(con, table, path, cols):
    schema = ', '.join(f'{sql_string(c)}: \'VARCHAR\'' for c in cols)
    projection = ', '.join(f'"{c}"' for c in cols)
    con.execute(f'''CREATE TABLE {table} AS SELECT row_number() over ()::INTEGER AS FILE_ROW, {projection}
                    FROM read_csv({sql_string(path)}, delim='|', header=false, columns={{{schema}}},
                    quote='', escape='', sample_size=1, strict_mode=true, ignore_errors=false, parallel=false)''')


def profile(con, table, cols, y, defs, source):
    rows = []
    for c in cols:
        field = 'nullif(trim("'+c+'"), \'\')'
        n, unique, maxlen, non_ascii = con.execute(
            f'SELECT count({field}), count(DISTINCT {field}), max(length({field})), count(*) FILTER (WHERE NOT regexp_full_match("{c}", \'[ -~]*\')) FROM {table}').fetchone()
        top = con.execute(f'SELECT {field} v, count(*) n FROM {table} WHERE v IS NOT NULL GROUP BY v ORDER BY n DESC,v LIMIT 8').fetchall()
        typ, definition = defs.get((table,c), ('UNRESOLVED','UNRESOLVED'))
        max_defined = re.search(r'(?:Text|Char)\s*\((\d+)\)', typ)
        over = con.execute(f'SELECT count(*) FROM {table} WHERE length({field})>{int(max_defined[1])}').fetchone()[0] if max_defined and maxlen and maxlen>int(max_defined[1]) else 0
        risk = {'SAMPLE_PK':'年度内关联键，跨年须加年度', 'COUNTRY':'主要给进口编码，本土空白符合定义',
                'CONCEN':'空白保留，解释需联合 MEAN', 'LOD':'与 CONUNIT 联用，LOD 和 LOQ 分开',
                'CLAIM':'NC 表示无声明', 'PESTCODE':'检测代码保留前导零，年度身份与总量项目需核实',
                'ANNOTATE':'逐年核实，空白为无注释', 'MEAN':'按年度参考表核实，NP 单列',
                'EPATOL':'年度参考快照，允许文本标记，禁止按当前限量重判'}.get(c,'')
        rows.append(dict(year=y, table=table, position=cols.index(c)+1, field=c, present=True, official_type=typ,
                         official_definition=definition, storage_type='VARCHAR (lossless)', nonmissing=n, distinct=unique,
                         max_length=maxlen, over_documented_length=over, non_ascii=non_ascii,
                         top_values=json.dumps(top,ensure_ascii=False), source=source, risk=risk))
    return rows


def annual(con, y, inputs, mid, out):
    input_for = lambda tag: next(v for k,v in inputs.items() if tag in k)
    sx, rx = input_for('samples.txt'), input_for('results.txt')
    dict_path, ref_path = input_for('datadictionary'), next(v for k,v in inputs.items() if 'referencetables' in k and '.xls' in k)
    counts, defs = dictionary(dict_path)
    ref, look = annual_references(ref_path, y)
    csv_out(ref, mid/f'codes_{y}.csv')
    for t, p, cols in [('sample',sx,SAMPLE),('result',rx,RESULT)]:
        con.execute(f'DROP TABLE IF EXISTS {t}')
        read_txt(con,t,p,cols)
    sn, unique, year_mis, invalid = con.execute('''SELECT count(*), count(distinct SAMPLE_PK),
       count(*) FILTER (WHERE "YEAR"<>?), count(*) FILTER (WHERE try_cast(SAMPLE_PK AS INTEGER) IS NULL OR
       try_strptime("YEAR"||MONTH||DAY,'%y%m%d') IS NULL) FROM sample''',[str(y)[-2:]]).fetchone()
    if sn != unique or invalid:
        raise ValueError(f'{y} nonunique sample key or invalid collection date: {sn}, {unique}, {invalid}, {year_mis}')
    if year_mis:
        logging.warning('%s release has %s collection dates outside release year',y,year_mis)
    rn, unique_r, matched, orphans, mismatches, typemismatch = con.execute('''SELECT count(*), count(DISTINCT r.SAMPLE_PK),
      count(*) FILTER (WHERE s.SAMPLE_PK IS NOT NULL), count(*) FILTER (WHERE s.SAMPLE_PK IS NULL),
      count(*) FILTER (WHERE s.COMMOD IS DISTINCT FROM r.COMMOD AND s.SAMPLE_PK IS NOT NULL),
      count(*) FILTER (WHERE s.COMMTYPE IS DISTINCT FROM r.COMMTYPE AND s.SAMPLE_PK IS NOT NULL)
      FROM result r LEFT JOIN sample s USING (SAMPLE_PK)''').fetchone()
    if (sn,rn) != (counts.get('sample'),counts.get('result')):
        logging.warning('%s source row count differs from annual dictionary: %s vs %s',y,(sn,rn),counts)
    status = {}
    for k,v in look['mean'].items():
        status[k] = ('positive' if v.lower().startswith('detect') else
                     'nd_validated' if k=='ND' else 'nd_marginal' if k=='NP' else
                     'non_detect_other' if v.lower().startswith('non-detect') else 'nonvalid_documented')
    ann = {k: ('no_tolerance' if 'presumptive violation - no tolerance' in v.lower() else
              'exceeds' if 'presumptive violation - exceeds tolerance' in v.lower() else
              'exemption' if 'exemption' in v.lower() else 'other') for k,v in look['annotate'].items()}
    def mapping(col, values):
        return 'CASE trim('+col+') '+' '.join(f'WHEN {sql_string(k)} THEN {sql_string(v)}' for k,v in values.items())+ " ELSE CASE WHEN nullif(trim("+col+"),'') IS NULL THEN 'missing' ELSE 'UNRESOLVED' END END"
    con.execute('DROP VIEW IF EXISTS interpreted')
    con.execute(f'''CREATE VIEW interpreted AS SELECT {y} AS audit_year, *,
        {mapping('MEAN',status)} AS mean_status,
        {mapping('ANNOTATE',ann)} AS annotation_status,
        try_cast(CONCEN AS DOUBLE) AS conc_value, try_cast(LOD AS DOUBLE) AS lod_value,
        CASE trim(CONUNIT) WHEN 'M' THEN 1.0 WHEN 'B' THEN 0.001 WHEN 'T' THEN 0.000001 END AS ppm_multiplier
        FROM result''')
    con.execute('DROP VIEW IF EXISTS marked')
    con.execute('''CREATE VIEW marked AS SELECT *,
      mean_status IN ('positive','nd_validated','nd_marginal','non_detect_other') AND nullif(trim(PESTCODE),'') IS NOT NULL AS valid,
      mean_status IN ('positive','nd_validated','non_detect_other') AND nullif(trim(PESTCODE),'') IS NOT NULL AS strict_valid,
      mean_status='positive' AS positive,
      annotation_status IN ('no_tolerance','exceeds') AS ptv
      FROM interpreted''')
    parquet(con,'SELECT * FROM marked',mid/f'results_{y}.parquet')
    states = con.execute('''SELECT MEAN,mean_status,ANNOTATE,annotation_status,count(*) result_rows,
       count(distinct SAMPLE_PK) sample_keys, count(conc_value) numeric_concentrations,
       count(*) FILTER(WHERE nullif(trim(CONCEN),'') IS NOT NULL AND conc_value IS NULL) invalid_concen,
       count(*) FILTER(WHERE nullif(trim(LOD),'') IS NOT NULL AND lod_value IS NULL) invalid_lod
       FROM marked GROUP BY ALL ORDER BY result_rows DESC''').df()
    states.insert(0,'audit_year',y)
    csv_out(states,mid/f'states_{y}.csv')
    id_cols = ', '.join('"'+c+'"' for c in RESULT)
    dup_q = f'SELECT {id_cols},count(*) n, list(FILE_ROW ORDER BY FILE_ROW) source_rows FROM result GROUP BY ALL HAVING count(*)>1'
    parquet(con,dup_q,mid/f'exact_duplicates_{y}.parquet')
    exact_groups, exact_extra = con.execute(f'SELECT count(*),coalesce(sum(n-1),0) FROM ({dup_q})').fetchone()
    pair_q = '''SELECT SAMPLE_PK,PESTCODE,count(*) AS n, count(DISTINCT LAB) AS laboratories,
      count(DISTINCT (EXTRACT,DETERMIN,QUANTITATE)) AS methods,
      count(DISTINCT coalesce(CONFMETHOD,'')||'/'||coalesce(CONFMETHOD2,'')) AS confirm_patterns,
      count(DISTINCT COALESCE(MEAN,'')) AS mean_codes, count(*) FILTER (WHERE positive) AS positive_rows,
      count(*) FILTER (WHERE trim(MEAN) IN ('A','R')) AS reextract_or_average_rows,
      count(*) FILTER (WHERE CONFMETHOD IS NOT NULL OR CONFMETHOD2 IS NOT NULL) AS confirmation_present_rows,
      list(FILE_ROW ORDER BY FILE_ROW) source_rows FROM marked GROUP BY ALL HAVING count(*)>1'''
    parquet(con,pair_q,mid/f'repeat_pairs_{y}.parquet')
    pair = con.execute(f'''SELECT count(*),coalesce(sum(n-1),0),
      count(*) FILTER(WHERE laboratories>1),count(*) FILTER(WHERE methods>1),
      count(*) FILTER(WHERE confirm_patterns>1),count(*) FILTER(WHERE mean_codes>1),
      count(*) FILTER(WHERE reextract_or_average_rows>0),count(*) FILTER(WHERE confirmation_present_rows>0)
      FROM ({pair_q})''').fetchone()
    sample_q = f'''WITH a AS (SELECT SAMPLE_PK, count(*) AS result_rows, count(*) FILTER(WHERE valid) AS valid_rows,
       count(*) FILTER(WHERE mean_status LIKE 'nd_%' OR mean_status='non_detect_other') AS nd_rows,
       count(DISTINCT PESTCODE) AS reported_codes,
       count(DISTINCT PESTCODE) FILTER(WHERE valid) AS panel_size,
       count(DISTINCT PESTCODE) FILTER(WHERE strict_valid) AS strict_panel_size,
       count(DISTINCT PESTCODE) FILTER(WHERE mean_status LIKE 'nd_%' OR mean_status='non_detect_other') AS nd_codes,
       count(DISTINCT PESTCODE) FILTER(WHERE positive) AS positive_codes, count(*) FILTER(WHERE positive) AS positive_rows,
       count(DISTINCT PESTCODE) FILTER(WHERE ptv) AS ptv_codes, count(*) FILTER(WHERE ptv) AS ptv_rows,
       count(*) FILTER(WHERE annotation_status='no_tolerance') AS nt_rows,
       count(*) FILTER(WHERE annotation_status='exceeds') AS exceed_rows,
       count(*) FILTER(WHERE annotation_status='exemption') AS exemption_rows,
       count(*) FILTER(WHERE valid AND lod_value>0 AND ppm_multiplier IS NOT NULL) AS valid_lod_rows,
       string_agg(DISTINCT PESTCODE, ',' ORDER BY PESTCODE) FILTER (WHERE valid) AS panel,
       string_agg(DISTINCT PESTCODE, ',' ORDER BY PESTCODE) FILTER (WHERE strict_valid) AS strict_panel,
       string_agg(DISTINCT PESTCODE, ',' ORDER BY PESTCODE) FILTER (WHERE positive) AS positives,
       string_agg(DISTINCT LAB, ',' ORDER BY LAB) AS labs,
       string_agg(DISTINCT coalesce(EXTRACT,'')||'/'||coalesce(DETERMIN,'')||'/'||coalesce(QUANTITATE,''), ',') AS method_combinations
       FROM marked GROUP BY SAMPLE_PK)
       SELECT {y} AS audit_year,s.*,a.* EXCLUDE(SAMPLE_PK) FROM sample s LEFT JOIN a USING (SAMPLE_PK) ORDER BY s.FILE_ROW'''
    if pair[0] == 0:
        sample_q = sample_q.replace('count(DISTINCT PESTCODE)', 'count(PESTCODE)').replace('string_agg(DISTINCT PESTCODE,', 'string_agg(PESTCODE,')
    parquet(con,sample_q,mid/f'samples_{y}.parquet')
    parquet(con,'SELECT r.* FROM marked r ANTI JOIN sample USING (SAMPLE_PK)',mid/f'orphan_results_{y}.parquet')
    csv_out(con.execute('SELECT s.* FROM sample s ANTI JOIN result USING (SAMPLE_PK)').df(),mid/f'unlinked_samples_{y}.csv')
    panel_count, no_result = con.execute(f'SELECT count(*) FILTER(WHERE panel_size>0),count(*) FILTER(WHERE result_rows IS NULL) FROM read_parquet({sql_string(mid/f"samples_{y}.parquet")})').fetchone()
    if matched+orphans != rn or rn != states.result_rows.sum():
        raise ValueError(f'{y} results reconciliation failed')
    prof = profile(con,'sample',SAMPLE,y,defs,dict_path.name)+profile(con,'result',RESULT,y,defs,dict_path.name)
    tol = ref[ref.sheet=='Tolerance'].copy()
    for i,(col,c) in enumerate(zip(['code','label','value3','value4','value5','value6'],['PESTCODE','COMMOD','EPATOL','TOLUNIT','NOTE','COMMENT'])):
        v = tol[col].replace('',pd.NA).dropna()
        typ, desc = defs.get(('tolerance',c), ('UNRESOLVED','UNRESOLVED'))
        prof.append(dict(year=y,table='tolerance',position=i+1,field=c,present=True,official_type=typ,
                         official_definition=desc,storage_type='VARCHAR',nonmissing=len(v),distinct=v.nunique(),max_length=v.str.len().max(),
                         top_values=json.dumps([(k,int(n)) for k,n in v.value_counts().head(8).items()],ensure_ascii=False),source=ref_path.name))
    for c in ['Sample ID (search app)','LOQ']:
        prof.append(dict(year=y,table='sample' if c.startswith('Sample') else 'result',field=c,present=False,
                         official_definition='Derived identifier in Search App' if c.startswith('Sample') else 'BQL annotation available in annual reference; numerical LOQ absent',source=dict_path.name))
    prof = pd.DataFrame(prof)
    prof['records'] = prof.table.map({'sample':sn,'result':rn,'tolerance':len(tol)})
    prof['nonmissing_rate'] = prof.nonmissing/prof.records
    csv_out(prof,mid/f'profile_{y}.csv')
    row = dict(year=y,sample_rows=sn,unique_sample_pk=unique,result_rows=rn,distinct_result_sample_pk=unique_r,matched_result_rows=matched,
               collection_release_year_difference=year_mis,
               orphan_result_rows=orphans,unlinked_samples=no_result,covered_samples=sn-no_result,valid_panel_samples=panel_count,
               sample_link_rate=(sn-no_result)/sn,result_link_rate=matched/rn,sample_pk_duplicate_rows=sn-unique,
               commodity_conflict_rows=mismatches,commodity_type_conflict_rows=typemismatch,exact_duplicate_groups=exact_groups,
               exact_extra_result_rows=exact_extra,repeated_sample_code_pairs=pair[0],repeated_extra_result_rows=pair[1],
               repeat_multilab_pairs=pair[2],repeat_method_variation_pairs=pair[3],repeat_confirmation_variation_pairs=pair[4],
               repeat_mean_variation_pairs=pair[5],repeat_reextract_avg_pairs=pair[6],repeat_confirmation_present_pairs=pair[7],
               dictionary_samples=counts.get('sample'),dictionary_results=counts.get('result'),tolerance_rows=len(tol),
               dictionary_tolerance_rows=counts.get('tolerance'),nd_rows=int(states.loc[states.mean_status.str.startswith('nd_') | states.mean_status.eq('non_detect_other'),'result_rows'].sum()),
               data_dictionary=dict_path.name,reference_workbook=ref_path.name,sample_file=sx.name,result_file=rx.name,
               sample_bytes=sx.stat().st_size,result_bytes=rx.stat().st_size)
    logging.info('%s samples=%s results=%s linked=%s valid-panel=%s exact-duplicate-extra=%s',y,sn,rn,matched,panel_count,exact_extra)
    return row


def main():
    args = paths()
    mid = args.out/FOLDERS[11]
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(args.out/FOLDERS[9]/'ingestion.log',mode='a' if args.resume else 'w',encoding='utf-8'),logging.StreamHandler()])
    versions = {p:md.version(p) for p in ['duckdb','pandas','pyarrow','numpy','matplotlib','pypdf','xlrd','openpyxl']}
    json_out(dict(python=sys.version, executable=sys.executable, platform=platform.platform(), packages=versions, raw=str(args.raw), out=str(args.out)), args.out/FOLDERS[9]/'environment.json')
    files = manifest(args.raw,args.out)
    members, annual_rows = [],[]
    def process(y):
        try:
            path, inputs, records = archive(args.raw,y,files,mid)
            checkpoint = mid/f'run_{y}.json'
            hashes = [r['sha256'] for r in records]
            previous = json.loads(checkpoint.read_text(encoding='utf-8')) if args.resume and checkpoint.exists() else {}
            if previous.get('input_member_sha256') == hashes:
                row = previous['row']
            else:
                with duckdb.connect(config={'threads': 3, 'memory_limit':'4GB'}) as con:
                    row = annual(con,y,inputs,mid,args.out)
                row.update(zip_name=path.name,zip_bytes=path.stat().st_size,zip_sha256=files[path.relative_to(args.raw).as_posix()]['sha256'],
                           zip_crc='PASS', extracted_members_match=sum(x['local_match'] for x in records),n_zip_members=len(records),
                           annual_report=f'PDP_Annual_Summary_{y}.pdf',encoding='UTF-8 strict; ASCII subset if field profile non_ascii=0',
                           structure='Headerless pipe-delimited, 18 sample fields, 16 result fields',mdb_use='USDA Access template; duplicates excluded by source selection')
                json_out(dict(input_member_sha256=hashes,row=row),checkpoint)
            return row, records
        except Exception:
            logging.exception('Fatal ingestion error for %s',y)
            raise
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for row, records in workers.map(process, YEARS):
            annual_rows.append(row)
            members.extend(records)
            csv_out(pd.DataFrame(members),args.out/FOLDERS[0]/'ZIP_members.csv')
            csv_out(pd.DataFrame(annual_rows),mid/'annual_ingest.csv')


if __name__ == '__main__':
    main()
