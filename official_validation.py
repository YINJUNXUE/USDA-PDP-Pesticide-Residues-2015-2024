"""Transcribed USDA Annual Summary controls, with PDF page-level provenance."""
import re

import pandas as pd
from pypdf import PdfReader

# Total rows of Table 2, ordered as printed, with scope-specific additions from the report.
TABLE = {
 2015:(17,'AP CB CH CU GB GF GR LT NE OG PC PE PO SP ST TO WM CS CZ PB','708 468 232 378 754 177 708 378 578 707 362 705 707 708 706 708 370 65 453 315'),
 2016:(17,'AP CA CH CU GB GF GR LT OG PE PO SP ST SW TO AC AZ CZ OL TC EG MK','531 156 30 754 567 704 708 756 708 707 708 707 530 532 582 190 25 144 189 189 294 708'),
 2017:(17,'AS CA CG CU GF GK LT MA ON SN SW AC AZ NC OL PD TC ZB HY MK WB','354 311 354 378 526 708 378 177 708 710 701 570 428 756 754 191 566 189 315 711 756'),
 2018:(17,'AS CG CL GK GO KW MA SN SW AZ CC OL PD PS RA RC SF SZ ZB RI WF CM','709 707 177 707 707 530 532 703 177 150 755 569 567 189 756 379 188 189 566 189 758 341'),
 2019:(17,'AS BN BS CF CG CL CN GL HP KW MG PP RD TA OJ PS SC SD SF SZ TP ZD OA RI','298 708 343 176 300 176 354 187 651 704 595 354 712 180 191 126 375 379 189 564 189 686 695 565'),
 2020:(18,'BB BN BR CF CN CR EP GB GL KW PP RD SS TA WS AJ BZ OJ TP','168 703 675 692 694 499 661 177 514 177 675 689 176 687 677 724 7 499 506'),
 2021:(18,'BB BR CE CF CN CR EP GB PC PE PP PU SS TA WM WS BZ GJ HZ BU CO','692 708 354 531 328 708 703 700 518 707 328 277 698 531 175 706 14 700 54 177 418'),
 2022:(22,'BB CE CR GB GR MU PC PE PO PU SS TO WM BZ HZ IG IH IP IS BU PB CO SY','482 706 177 530 706 707 419 708 529 593 530 709 709 51 258 173 171 177 177 531 705 309 608'),
 2023:(18,'AP AV BK CB CE GR MU ON PO PU TO TT WM CS IA IC IE IG IH IP IS KZ AL','354 173 338 151 349 709 709 177 709 305 708 175 525 26 710 711 699 533 511 532 535 16 177'),
 2024:(18,'AP AV BK CB CT CU LH LL OG ON PN PO TT CS KZ NZ PK AL FS','704 706 685 607 529 708 708 706 709 708 656 177 679 101 24 52 706 531 176'),
}
# n, organic, n organic-scope, organic PDF page, published origin percentages (domestic/import/unknown/mixed),
# no-detection %, single %, multiple %, PDF page, exceed, no tolerance, overlap, explicit any, PTV PDF page(s).
CONTROLS = {
 2015:(10187,360,10187,15,(76.1,23.0,.9,None),15.5,11.5,73.0,30,54,394,7,441,'31–32'),
 2016:(10365,502,10365,16,(81.2,18.3,.5,None),22.7,15.7,61.6,30,48,273,3,318,'31–32'),
 2017:(10541,609,9785,16,(72.4,26.0,.5,1.1),53.0,19.5,27.5,30,58,320,10,368,'32–33'),
 2018:(10545,710,10545,16,(66.2,32.1,.4,1.3),47.8,21.0,31.2,30,82,642,20,704,'32–33'),
 2019:(9697,845,9697,18,(64.5,32.2,.8,2.5),42.5,16.6,40.9,30,128,794,89,832,'32–33'),
 2020:(9600,706,9600,17,(59.5,34.9,.7,4.9),30.0,22.3,47.7,31,47,303,9,341,'32–33'),
 2021:(10127,643,9709,17,(67.8,30.8,.5,.9),24.0,18.5,57.5,32,54,374,5,423,'34–35'),
 2022:(10665,568,9748,20,(70.0,29.2,.8,'<0.1'),27.6,26.3,46.1,37,56,269,5,320,'39–40'),
 2023:(9832,902,9832,16,(73.1,25.9,.9,.1),38.8,23.7,37.5,31,48,198,6,240,'32–33'),
 2024:(9872,620,9872,16,(60.1,38.9,.9,'<0.1'),42.3,17.9,39.8,32,76,361,58,379,'33–34'),
}
ORIGIN_EXACT = {
 2015:(7754,2337,96,None,'169–170'),2016:(8417,1898,50,None,'177–178'),2017:(7627,2745,51,118,'185–187'),
 2018:(6975,3384,45,141,'191–193'),2019:(6257,3124,78,238,'211–213'),2020:(5711,3347,67,475,'184–186'),
 2021:(6453,3116,48,92,'188–190'),2022:(6821,2848,76,3,'219–220'),2023:(7191,2548,87,6,'207–208'),
 2024:(5936,3842,92,2,'193–194'),
}
FINDING_APPENDIX = {2015:185,2016:192,2017:196,2018:204,2019:228,2020:200,2021:209,2022:236,2023:225,2024:205}
ENV_PAGES = {2015:'161–167',2016:'169–175',2017:'177–183',2018:'183–189',2019:'202–209',2020:'176–182',
             2021:'180–186',2022:'210–217',2023:'199–205',2024:'185–191'}
# Annual appendix entries for aldrin–dieldrin, BHC, chlordanes, DDT-related rows, endrin,
# heptachlor, HCB, mirex and oxychlordane, transcribed against the annual Pest Code references.
ENV_CODES = set('001 014 028 034 044 050 143 172 173 321 349 352 903 904 905 906 907 908 909 910 911 AFC ALH AOL'.split())


def official_checks(raw, samples, codes):
    rows = []
    official_docs = raw/'03_年度官方报告'
    for y, control in CONTROLS.items():
        n, organ, org_den, organ_page, orig, none, one, many, finding_page, ex, nt, overlap, any_reported, ptv_page = control
        path=official_docs/f'PDP_Annual_Summary_{y}.pdf'
        report=PdfReader(path)
        page_count,pdf_codes,pdf_counts=TABLE[y]
        physical_text=(report.pages[page_count-1].extract_text() or '').lower()
        if 'distribution of samples' not in re.sub(r'\s+',' ',physical_text):
            raise ValueError(f'{y}: Table 2 PDF page does not match transcribed controls')
        finding_appendix=FINDING_APPENDIX[y]
        results_text=report.pages[finding_appendix-1].extract_text(extraction_mode='layout')
        counts_line=next(l for l in results_text.splitlines() if re.match(r'\s*Samples\s+[\d,]+\s+[\d,]+\s+[\d,]+\s',l))
        frequency=[int(x.replace(',','')) for x in counts_line.split()[1:]]
        if sum(frequency)!=n:
            raise ValueError(f'{y}: official residue appendix count row sums to {sum(frequency)} rather than {n}')
        raw_y=samples[samples.year.eq(y)]; food=raw_y[raw_y.food]
        organ_y=raw_y[~raw_y.commodity.isin({2017:['WB'],2021:['CO'],2022:['CO','SY']}.get(y,[]))]
        origin_y=organ_y if y==2022 else raw_y
        ptv_y=food if y==2017 else raw_y
        url='https://www.ams.usda.gov/reports/pdp-annual-summary-reports'
        def row(ind,a,b,unit,page,numerator=None,denominator=None,note='',status=None,official_denominator=None):
            diff=a-b if isinstance(b,(int,float)) and a is not None else None
            if status is None:
                if b is None:
                    status='NOT AVAILABLE'
                elif isinstance(b,str) and b.startswith('<'):
                    status='EXACT MATCH' if a<float(b[1:]) else 'UNRESOLVED DIFFERENCE'
                elif (round(a,1)==b if unit=='percent' else a==b):
                    status='EXACT MATCH'
                else:
                    status='UNRESOLVED DIFFERENCE'
            rows.append(dict(year=y,indicator=ind,raw_data=a,official_report=b,difference=diff,
                 difference_percent=(diff/b*100 if diff is not None and b else None),unit=unit,status=status,
                 raw_numerator=numerator,raw_denominator=denominator,official_denominator=official_denominator,
                 source=path.name,pdf_page=page,pdf_total_pages=len(report.pages),source_url=url,explanation=note))
        row('All released sample records',len(raw_y),n,'samples',page_count,note='2017 includes bottled water.' if y==2017 else '')
        row('Food samples',len(food),9785 if y==2017 else n,'samples',ptv_page if y==2017 else page_count,
            note='2017 annual files contain 756 bottled water samples, excluded from food-only counts.' if y==2017 else '')
        pairs=dict(zip(pdf_codes.split(),map(int,pdf_counts.split()),strict=True))
        row('Commodity code count including water',raw_y.commodity.nunique(),len(pairs),'commodities',page_count,note='Count of named commodities in Table 2 and grain entries where separately documented.')
        row('Food commodity count',food.commodity.nunique(),len(pairs)-int('WB' in pairs),'commodities',page_count)
        for c,official in sorted(pairs.items()):
            actual=int(raw_y.commodity.eq(c).sum())
            note=''; st=None
            if (y,c)==(2016,'TO'):
                note='Table 2 printed tomato total 582. The same row gives fresh subtotal 8,626 and its other cells sum to 8,098, implying 528. The USDA annual ZIP Commodity reference also gives 528.'
                st='EXPLAINED DIFFERENCE' if actual==528 else None
            if (y,c)==(2021,'HZ'):
                note='Table 2 printed total 54. The same row gives frozen/processed subtotal 868, with the other components 14 and 700. This gives 154, consistent with the annual ZIP Commodity reference.'
                st='EXPLAINED DIFFERENCE' if actual==154 else None
            if (y,c)==(2022,'WM'):
                note='Table 2 labels the column WS. Its legend identifies WM as Watermelon. The annual ZIP lists WM with 709 and contains no WS.'
                st='EXPLAINED DIFFERENCE' if actual==official else None
            if y in (2021,2022) and c in ('CO','SY'):
                note='Grain count from annual report laboratory operations and sampling overview.'
            row(f'Commodity {c}',actual,official,'samples',page_count if not(y in (2021,2022) and c in ('CO','SY')) else '7, 26' if y==2021 else '12, 37',note=note,status=st)
        if set(raw_y.commodity.unique())!=set(pairs):
            for c in sorted(set(raw_y.commodity.unique())-set(pairs)):
                row(f'Commodity {c}',int(raw_y.commodity.eq(c).sum()),None,'samples',page_count,note='Annual PDF commodity control unavailable.')
        row('Organic labels',int(organ_y.claim.eq('Organic').sum()),organ,'samples',organ_page,denominator=len(organ_y),official_denominator=org_den,
            note='2017 excludes water; 2021 excludes corn grain; 2022 excludes corn and soybean grain, as applicable. The 2015 discrepancy is against the revised ZIP PO code count.' if y in (2015,2017,2021,2022) else '')
        origin_page=12 if y==2022 else 8 if y>=2023 else 7
        a,b,c,d,origin_exact_pages=ORIGIN_EXACT[y]
        exact_origin_y=organ_y if y in (2021,2022) else raw_y
        for label,b,exact in zip(['Domestic','Imported','Unknown','Mixed origin'],orig,[a,b,c,d]):
            count=int(origin_y.origin_group.eq(label).sum())
            exact_count=int(exact_origin_y.origin_group.eq(label).sum())
            origin_note='2021 Appendix F and 2022 Appendix H exclude grain with distinct sampling frame, as applicable.' if y in (2021,2022) else 'Exact origin appendix sample counts.'
            origin_status=None
            if y==2021 and label in ('Unknown','Mixed origin') and abs(exact_count-exact)==1:
                origin_note+=' The annual reference M99 is Multi-Country Origin – Countries Unknown. Step 0 treats it as mixed. The appendix totals align if it is assigned to unknown origin.'
                origin_status='EXPLAINED DIFFERENCE'
            row(f'{label} appendix count',exact_count,exact,'samples',origin_exact_pages,denominator=len(exact_origin_y),
                note=origin_note,status=origin_status,official_denominator=len(exact_origin_y))
            percent_status='EXPLAINED DIFFERENCE' if (isinstance(b,float) and round(count/len(origin_y)*100,1)!=b and exact_count==exact) else None
            row(f'{label} share in official origin scope',count/len(origin_y)*100,b,'percent',origin_page,count,len(origin_y),
                ('Exact appendix count agrees. The printed summary percentage differs from standard one-decimal rounding.' if percent_status else
                 'Rounded to publication precision. Mixture codes assigned separately. 2022 excludes corn and soybean grain.'),status=percent_status,official_denominator=len(origin_y))
        valide=raw_y[raw_y.valid_sample]
        env=ENV_CODES & set(codes.loc[codes.year.eq(y)&codes.sheet.eq('Pest Code'),'code'])
        comparable_no=int(valide.positives.map(lambda x:not(set(x.split(','))-{''}-env)).sum())
        comparable_note=f'Excluded the report’s environmental appendix codes (PDF pages {ENV_PAGES[y]}). Grouping positive codes within a parent family cannot change the zero/nonzero split.'
        row('No detectable pesticide after environmental exclusions',comparable_no,frequency[0],'samples',finding_appendix,
            denominator=len(valide),note=comparable_note,official_denominator=n)
        row('At least one detectable pesticide after environmental exclusions',len(valide)-comparable_no,n-frequency[0],'samples',finding_appendix,
            denominator=len(valide),note=comparable_note,official_denominator=n)
        appendix_many=sum(frequency[2:])*100/n
        if round(appendix_many,1)!=many:
            row('Official appendix multiple frequency divided by N versus prose percentage',appendix_many,many,'percent',finding_appendix,
                denominator=n,note='Both controls are from the same annual PDF. Printed summary percentage differs from rounding the appendix count.',status='EXPLAINED DIFFERENCE')
        for ind,mask,b,official_n in [('No positive code',valide.no_positive,none,frequency[0]),('At least one positive code',valide.ge1,100-none,n-frequency[0]),
                          ('Exactly one positive code',valide.one_positive,one,frequency[1]),('At least two positive codes',valide.ge2,many,sum(frequency[2:]))]:
            a=int(mask.sum()); frac=a/len(valide)*100
            st=None
            note='PDP report combines parent compounds and metabolites and excludes environmental contaminants. Step 0 code count includes these codes. Report frequency is transcribed from the all-sample distribution appendix.'
            if ind in ('Exactly one positive code','At least two positive codes') and round(frac,1)!=b:
                st='EXPLAINED DIFFERENCE'
            if ind in ('No positive code','At least one positive code') and a!=official_n and comparable_no==frequency[0]:
                st='EXPLAINED DIFFERENCE'
            if ind=='At least one positive code':
                note+=' Official percentage derived as 100 minus the no-detection percentage.'
            row(ind,a,official_n,'samples',finding_appendix,denominator=len(valide),note=note,status=st,official_denominator=n)
            row(ind+' share',frac,b,'percent',finding_page,a,len(valide),note,st if round(frac,1)!=b else None,official_denominator=n)
        for ind,col,expected in [('Exceeds tolerance','ptv_exceed',ex),('No tolerance established','ptv_nt',nt),('Both PTV subtypes','ptv_both',overlap),('Any PTV','ptv_any',any_reported)]:
            note='Annual ANNOTATE codes, aggregated once per sample. 2017 excludes WB from the official PTV scope.' if y==2017 else 'Annual ANNOTATE codes, aggregated once per sample.'
            pst=None
            if y==2019 and ind=='Both PTV subtypes' and int(ptv_y[col].sum())==ex+nt-any_reported:
                note+=' The printed overlap is 89 but the report’s explicit union (832) and subtype counts imply 90, consistent with ZIP annotation.'
                pst='EXPLAINED DIFFERENCE'
            row(ind,int(ptv_y[col].sum()),expected,'samples',ptv_page,denominator=len(ptv_y),note=note,status=pst,official_denominator=len(ptv_y))
        row('Any PTV derived from official subtype union',int(ptv_y.ptv_any.sum()),ex+nt-overlap,'samples',ptv_page,
            denominator=len(ptv_y),note='Official excess plus no-tolerance minus explicit overlap. In 2019 the result 833 differs from the report’s separately stated Any PTV (832).',
            status='EXPLAINED DIFFERENCE' if y==2019 and int(ptv_y.ptv_any.sum())==any_reported else None,official_denominator=len(ptv_y))
        rr=codes[(codes.year.eq(y)) & codes.sheet.eq('Commodity')]
        for r in rr.itertuples():
            if r.value3.isdecimal():
                row(f'ZIP reference commodity count {r.code}',int(raw_y.commodity.eq(r.code).sum()),int(r.value3),'samples','ZIP Excel Commodity',
                    note=f'{r.source}, worksheet {r.sheet}, row {r.row}. Secondary source check.',official_denominator=n)
    return pd.DataFrame(rows)
