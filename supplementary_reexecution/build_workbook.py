"""Write the recall results to an Excel workbook whose summary tables mirror manuscript
Tables 6-13.  Summary cells are AVERAGEIFS formulas over the 'Results' sheet.

usage: python build_workbook.py <results_dir> <manuscript.md> <out.xlsx> <stage_spec>
  stage_spec e.g.  "FS=colon,darwin;IS=colon,darwin;SEQ=colon;DR="  (datasets complete per table group)
"""
import sys, os, re, json
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import summarize
from build_tables import FS_ROWS, IS_ROWS, SEQ_ROWS

RES_DIR, MS_MD, OUT, SPEC = sys.argv[1:5]
NOTES = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
spec = dict(kv.split('=') for kv in SPEC.split(';') if kv)
spec = {k: [d for d in v.split(',') if d] for k, v in spec.items()}

DISPLAY = {'Drug': 'Drug_induced_Autoimmunity_Prediction', 'pd_speech': 'pd_speech_features',
           'Body': 'Body signal of smoking', 'arcene200': 'arcene'}
ORDER = ['Body', 'Drug', 'darwin', 'pd_speech', 'toxicity', 'colon', 'DLBCL', 'arcene200', 'arcene', 'SMK_CAN_187', 'GLI_85']
NO_SVM = {'Body'}          # datasets on which the SVM was not run

# ---------------------------------------------------------------- manuscript reference values
def manuscript_tables(path):
    """{table_no: [(xgb, rf, svm, avg), ...]} read from the pandoc text of the manuscript."""
    out, cur = {}, None
    for line in open(path, encoding='utf8'):
        m = re.match(r'\*\*Table (\d+)\*\*', line)
        if m:
            cur = int(m.group(1)); out[cur] = []; continue
        if cur is None or not (6 <= cur <= 13):
            continue
        clean = re.sub(r'\[(\d\.\d+)\]\{\.underline\}', r'\1', line)
        nums = re.findall(r'(?<![\d.])(\d\.\d{3})(?![\d])', clean)
        if len(nums) >= 4 and re.search(r'\(\d+\)', clean):
            out[cur].append(tuple(float(x) for x in nums[-4:]))
    return out

MS = manuscript_tables(MS_MD)

T12_ROWS, T13_ROWS = [], []
def _dr(rows, base, lab):
    for k in ('CC', 'SMT', 'SMTE'):
        rows.append((f'{base}>DR:{k}', f'{lab} → {k}'))
    for k in ('CC', 'SMT', 'SMTE'):
        rows.append((f'DR:{k}>{base}', f'{k} → {lab}'))
for base, lab in (('FS:C-M-G', 'C-M-G'), ('IS:ENN|GA', 'E∪G'), ('FSIS:CART>ENN', 'CART+ENN (FS→IS)'), ('ISFS:GA>GA', 'GA+GA (IS→FS)')):
    _dr(T12_ROWS, base, lab)
for base, lab in (('FS:C-M-G', 'C-M-G'), ('IS:ENN|CNN|GA', 'E∪C∪G'), ('FSIS:GA>GA', 'GA+GA (FS→IS)'), ('ISFS:GA>GA', 'GA+GA (IS→FS)')):
    _dr(T13_ROWS, base, lab)
SEQ_T = [('IS:ENN', 'ENN (IS only)'), ('IS:CNN', 'CNN (IS only)'), ('IS:GA', 'GA (IS only)')] + SEQ_ROWS[1:]

GROUPS = [  # sheet name, title, stage key, rows, manuscript (AUC table, F1 table), include baseline row
    ('T6-7 FS', 'Feature selection: single and ensemble methods (cf. manuscript Tables 6 and 7)', 'FS', FS_ROWS, (6, 7)),
    ('T8-9 IS', 'Instance selection: single and ensemble methods (cf. manuscript Tables 8 and 9)', 'IS', IS_ROWS, (8, 9)),
    ('T10-11 FS-IS', 'Feature selection combined with instance selection (cf. manuscript Tables 10 and 11)', 'SEQ', [('Baseline', 'Baseline')] + SEQ_T, (10, 11)),
    ('T12 Resampling', 'Resampling combined with the AUC-best methods (cf. manuscript Table 12)', 'DR', [('Baseline', 'Baseline')] + T12_ROWS, (12, None)),
    ('T13 Resampling', 'Resampling combined with the F1-best methods (cf. manuscript Table 13)', 'DR', [('Baseline', 'Baseline')] + T13_ROWS, (None, 13)),
]

# ---------------------------------------------------------------- styles
FONT = 'Arial'
f_norm = Font(name=FONT, size=10); f_bold = Font(name=FONT, size=10, bold=True)
f_title = Font(name=FONT, size=13, bold=True); f_note = Font(name=FONT, size=9, italic=True, color='555555')
fill_h = PatternFill('solid', start_color='D9E1F2'); fill_recall = PatternFill('solid', start_color='E2EFDA')
fill_ref = PatternFill('solid', start_color='F2F2F2')
thin = Side(style='thin', color='BFBFBF'); border = Border(top=thin, bottom=thin, left=thin, right=thin)
center = Alignment(horizontal='center', vertical='center', wrap_text=True)
left = Alignment(horizontal='left', vertical='center', wrap_text=True)

def put(ws, r, c, v, font=f_norm, fill=None, align=None, fmt=None, b=True):
    cell = ws.cell(row=r, column=c, value=v); cell.font = font
    if fill: cell.fill = fill
    if align: cell.alignment = align
    if fmt: cell.number_format = fmt
    if b: cell.border = border
    return cell

# ---------------------------------------------------------------- data
df = pd.DataFrame(summarize(RES_DIR))
all_ds = [d for d in ORDER if d in set(sum(spec.values(), []))]
df = df[df.dataset.isin(all_ds)].copy()
df['dataset_name'] = df.dataset.map(lambda d: DISPLAY.get(d, d))
df['order'] = df.dataset.map(ORDER.index)
df = df.sort_values(['order', 'method', 'clf']).reset_index(drop=True)

wb = Workbook()

# ---------------- Results sheet (one row per dataset x method x classifier)
wr = wb.active; wr.title = 'Results'
cols = [('Dataset', 'dataset_name', 34), ('Method key', 'method', 22), ('Classifier', 'clf', 10), ('Completed', 'ok', 10),
        ('AUC', 'auc', 9), ('F1 (weighted)', 'f1_weighted', 12), ('Precision', 'precision', 10), ('Recall', 'recall', 9),
        ('Specificity', 'specificity', 11), ('F1 (positive class)', 'f1_pos', 12), ('G-mean', 'gmean', 9),
        ('TP', 'tp', 7), ('FP', 'fp', 7), ('TN', 'tn', 7), ('FN', 'fn', 7),
        ('Features used', 'n_features', 11), ('Mean training size', 'n_train', 12), ('Mean positives in training', 'n_train_pos', 14),
        ('Selected setting (best mean AUC)', 'cfg', 58)]
for j, (h, _, w) in enumerate(cols, 1):
    put(wr, 1, j, h, f_bold, fill_h, center); wr.column_dimensions[get_column_letter(j)].width = w
for i, r in enumerate(df.itertuples(index=False), 2):
    for j, (_, key, _) in enumerate(cols, 1):
        v = getattr(r, key) if key in df.columns else None
        if isinstance(v, float) and np.isnan(v): v = None
        if key == 'ok': v = 'yes' if v else 'no'
        fmt = '0.000' if key in ('auc', 'f1_weighted', 'precision', 'recall', 'specificity', 'f1_pos', 'gmean') else ('0.0' if key in ('n_train', 'n_train_pos') else None)
        put(wr, i, j, v, f_norm, None, None, fmt, b=False)
wr.freeze_panes = 'A2'; wr.row_dimensions[1].height = 30
NR = len(df) + 1
COL = {key: get_column_letter(j) for j, (_, key, _) in enumerate(cols, 1)}
def rng(key): return f"Results!${COL[key]}$2:${COL[key]}${NR}"

# ---------------- summary sheets
def summary_sheet(name, title, stage, rows, ms_tabs, exclude=()):
    ds = [d for d in ORDER if d in spec.get(stage, []) and d not in exclude]
    if not ds:
        return None
    if exclude:
        name = name + ' (9)'
        title = title + ' - nine datasets, all three classifiers'
    ws = wb.create_sheet(name)
    put(ws, 1, 2, title, f_title, b=False)
    nosvm = [DISPLAY.get(d, d) for d in ds if d in NO_SVM]
    extra = (' The SVM was not run on ' + ', '.join(nosvm) + ', so the SVM column is a mean over the other ' + str(len(ds) - len(nosvm)) + ' datasets.') if nosvm else ''
    put(ws, 2, 2, f"Mean over {len(ds)} datasets: " + ', '.join(DISPLAY.get(d, d) for d in ds) + '.' + extra, f_note, b=False)
    put(ws, 3, 2, 'Recall and precision refer to the minority (positive) class. A method that could not be run on a dataset is left out of that mean; column "n" counts the datasets behind the RF mean.', f_note, b=False)
    # the dataset filter: summary formulas only use the datasets listed in the hidden helper column
    hdr = 6
    blocks = [('Recall', 'recall', fill_recall), ('Precision', 'precision', None), ('AUC (re-run)', 'auc', None), ('F1 weighted (re-run)', 'f1_weighted', None)]
    put(ws, hdr, 1, 'Method key', f_bold, fill_h, center); put(ws, hdr, 2, 'Method', f_bold, fill_h, center)
    put(ws, hdr - 1, 1, '', b=False)
    c = 3; pos = {}
    for bname, key, fill in blocks:
        ws.merge_cells(start_row=hdr - 1, start_column=c, end_row=hdr - 1, end_column=c + (5 if key == 'recall' else 3))
        put(ws, hdr - 1, c, bname, f_bold, fill or fill_h, center)
        for j, h in enumerate(['XGB', 'RF', 'SVM', 'Avg.'] + (['Rank', 'n'] if key == 'recall' else [])):
            put(ws, hdr, c + j, h, f_bold, fill or fill_h, center)
        pos[key] = c; c += (6 if key == 'recall' else 4)
    ref_c = c
    ws.merge_cells(start_row=hdr - 1, start_column=c, end_row=hdr - 1, end_column=c + 1)
    put(ws, hdr - 1, c, 'Reported in manuscript (Avg.)', f_bold, fill_ref, center)
    put(ws, hdr, c, 'AUC', f_bold, fill_ref, center); put(ws, hdr, c + 1, 'F1', f_bold, fill_ref, center)
    first, last = hdr + 1, hdr + len(rows)
    ms_auc = MS.get(ms_tabs[0], []) if ms_tabs[0] else []; ms_f1 = MS.get(ms_tabs[1], []) if ms_tabs[1] else []
    # manuscript rows are in the same order as `rows` minus an added Baseline row where the table has none
    def ms_val(tab_rows, tab_no, i, key):
        if not tab_rows: return None
        has_base = tab_no in (6, 7, 8, 9)
        idx = i if has_base else i - 1
        if key == 'Baseline' and not has_base:
            return {10: 0.844, 11: 0.783, 12: 0.844, 13: 0.783}.get(tab_no)
        return tab_rows[idx][3] if 0 <= idx < len(tab_rows) else None
    dsn = [DISPLAY.get(d, d) for d in ds]
    for i, (key, label) in enumerate(rows):
        r = first + i
        put(ws, r, 1, key, f_note); put(ws, r, 2, label, f_bold if key == 'Baseline' else f_norm, None, left)
        for bname, mkey, fill in blocks:
            c0 = pos[mkey]
            for j, clf in enumerate(('XGB', 'RF', 'SVM')):
                terms = '+'.join(f'SUMIFS({rng(mkey)},{rng("method")},$A{r},{rng("clf")},"{clf}",{rng("dataset_name")},"{d}")' for d in dsn)
                cnt = '+'.join(f'COUNTIFS({rng(mkey)},"<>",{rng("method")},$A{r},{rng("clf")},"{clf}",{rng("dataset_name")},"{d}")' for d in dsn)
                put(ws, r, c0 + j, f'=IFERROR(({terms})/({cnt}),"-")', f_norm, fill, center, '0.000')
            a, b_, cc = (get_column_letter(c0 + k) for k in range(3))
            put(ws, r, c0 + 3, f'=IFERROR(AVERAGE({a}{r}:{cc}{r}),"-")', f_bold, fill, center, '0.000')
            if mkey == 'recall':
                av = get_column_letter(c0 + 3)
                put(ws, r, c0 + 4, f'=IF(ISNUMBER({av}{r}),RANK({av}{r},${av}${first}:${av}${last}),"-")', f_norm, fill, center, '0')
                cnt = '+'.join(f'COUNTIFS({rng(mkey)},"<>",{rng("method")},$A{r},{rng("clf")},"RF",{rng("dataset_name")},"{d}")' for d in dsn)
                put(ws, r, c0 + 5, f'={cnt}', f_norm, fill, center, '0')
        put(ws, r, ref_c, ms_val(ms_auc, ms_tabs[0], i, key), f_norm, fill_ref, center, '0.000')
        put(ws, r, ref_c + 1, ms_val(ms_f1, ms_tabs[1], i, key), f_norm, fill_ref, center, '0.000')
    ws.column_dimensions['A'].width = 20; ws.column_dimensions['B'].width = 26
    for j in range(3, ref_c + 2): ws.column_dimensions[get_column_letter(j)].width = 8.5
    ws.column_dimensions['A'].hidden = True
    ws.freeze_panes = ws.cell(row=hdr + 1, column=3)
    note_r = last + 2
    put(ws, note_r, 2, 'Grey columns are the averages printed in the manuscript, for reference; they are typed in, not computed here.', f_note, b=False)
    return ws

for g in GROUPS:
    summary_sheet(*g)
if any(d in NO_SVM for v in spec.values() for d in v if v is not spec.get('BODY')):
    for g in GROUPS:
        summary_sheet(*g, exclude=NO_SVM)

# ---------------- per-dataset recall (RF, XGB, SVM)
def per_dataset_sheet(name, title, stage, rows, metric='recall'):
    ds = [d for d in ORDER if d in spec.get(stage, [])]
    if not ds:
        return
    ws = wb.create_sheet(name)
    put(ws, 1, 1, title, f_title, b=False)
    put(ws, 2, 1, f'Minority-class {metric} per dataset; "-" marks a method that was not run or could not be run on that dataset.', f_note, b=False)
    r0 = 4
    for clf in ('RF', 'XGB', 'SVM'):
        put(ws, r0, 1, f'Classifier: {clf}', f_bold, b=False)
        put(ws, r0 + 1, 1, 'Dataset', f_bold, fill_h, center)
        for j, (key, label) in enumerate(rows, 2):
            put(ws, r0 + 1, j, label, f_bold, fill_h, center); put(ws, r0 + 2, j, key, f_note, None, center)
        put(ws, r0 + 2, 1, 'Method key', f_note)
        for i, d in enumerate(ds):
            r = r0 + 3 + i
            put(ws, r, 1, DISPLAY.get(d, d), f_norm, None, left)
            for j in range(2, len(rows) + 2):
                cl = get_column_letter(j)
                f = (f'=IF(COUNTIFS({rng(metric)},"<>",{rng("method")},{cl}${r0 + 2},{rng("clf")},"{clf}",{rng("dataset_name")},$A{r})=0,"-",'
                     f'SUMIFS({rng(metric)},{rng("method")},{cl}${r0 + 2},{rng("clf")},"{clf}",{rng("dataset_name")},$A{r}))')
                put(ws, r, j, f, f_norm, None, center, '0.000')
        r = r0 + 3 + len(ds)
        put(ws, r, 1, 'Avg.', f_bold, fill_recall)
        for j in range(2, len(rows) + 2):
            cl = get_column_letter(j)
            put(ws, r, j, f'=IFERROR(AVERAGE({cl}{r0 + 3}:{cl}{r - 1}),"-")', f_bold, fill_recall, center, '0.000')
        ws.row_dimensions[r0 + 2].hidden = True
        r0 = r + 3
    ws.column_dimensions['A'].width = 36
    for j in range(2, len(rows) + 2): ws.column_dimensions[get_column_letter(j)].width = 11
    ws.freeze_panes = 'B4'

per_dataset_sheet('Per-dataset FS', 'Recall per dataset: feature-selection methods', 'FS', FS_ROWS)
per_dataset_sheet('Per-dataset IS', 'Recall per dataset: instance-selection methods', 'IS', IS_ROWS)
per_dataset_sheet('Per-dataset FS-IS', 'Recall per dataset: FS-IS sequences', 'SEQ', [('Baseline', 'Baseline')] + SEQ_T)
dr_all = [('Baseline', 'Baseline')] + T12_ROWS + [r for r in T13_ROWS if r not in T12_ROWS]
per_dataset_sheet('Per-dataset Resampling', 'Recall per dataset: resampling combinations', 'DR', dr_all)
# the tenth dataset, run only for the methods without a genetic algorithm (RF and XGBoost)
BODY_ROWS = [r for r in FS_ROWS if r[0] in ('Baseline', 'FS:CART', 'FS:MI', 'FS:CART|MI', 'FS:CART&MI')] + \
            [r for r in IS_ROWS if r[0] in ('IS:ENN', 'IS:CNN', 'IS:ENN|CNN', 'IS:ENN&CNN')]
per_dataset_sheet('Body signal (partial)', 'Body signal of smoking: recall for the methods run so far (RF and XGBoost only)', 'BODY', BODY_ROWS)
per_dataset_sheet('Body signal precision', 'Body signal of smoking: precision for the methods run so far (RF and XGBoost only)', 'BODY', BODY_ROWS, metric='precision')

# ---------------- thesis check
if NOTES.get('thesis_tables'):
    T = json.load(open(NOTES['thesis_tables']))
    ws = wb.create_sheet('Check vs thesis')
    put(ws, 1, 1, 'Re-run AUC and weighted F1 compared with the thesis appendix (per dataset)', f_title, b=False)
    put(ws, 2, 1, 'Thesis values are typed in from thesis appendix tables 1-6 and 8-13. Differences are re-run minus thesis.', f_note, b=False)
    heads = ['Dataset', 'Method', 'Classifier', 'AUC re-run', 'AUC thesis', 'Difference', 'F1 re-run', 'F1 thesis', 'Difference']
    for j, h in enumerate(heads, 1): put(ws, 4, j, h, f_bold, fill_h, center)
    tabs = {('FS', 'RF'): ('1', '4'), ('FS', 'XGB'): ('2', '5'), ('FS', 'SVM'): ('3', '6'), ('IS', 'RF'): ('8', '11'), ('IS', 'XGB'): ('9', '12'), ('IS', 'SVM'): ('10', '13')}
    r = 5
    for d in [x for x in ORDER if x in spec.get('FS', [])]:
        tk = {'Body': 'Body signal of smoking'}.get(d, DISPLAY.get(d, d))
        for kind, rows in (('FS', FS_ROWS), ('IS', IS_ROWS[1:])):
            for j, (key, label) in enumerate(rows):
                jj = j if kind == 'FS' else j + 1
                for clf in ('RF', 'XGB', 'SVM'):
                    m = df[(df.dataset == d) & (df.method == key) & (df.clf == clf)]
                    if m.empty or tk not in T[tabs[(kind, clf)][0]] or tk not in T[tabs[(kind, clf)][1]]: continue
                    # a few thesis rows have a blank cell and cannot be aligned reliably: skip them
                    if len(T[tabs[(kind, clf)][0]][tk]) != 13 or len(T[tabs[(kind, clf)][1]][tk]) != 13: continue
                    m = m.iloc[0]
                    ta = T[tabs[(kind, clf)][0]][tk][jj]; tf = T[tabs[(kind, clf)][1]][tk][jj]
                    mine_a = None if (not m.ok or pd.isna(m.auc)) else float(m.auc)
                    mine_f = None if (not m.ok or pd.isna(m.f1_weighted)) else float(m.f1_weighted)
                    put(ws, r, 1, DISPLAY.get(d, d)); put(ws, r, 2, ('FS: ' if kind == 'FS' and key != 'Baseline' else ('IS: ' if kind == 'IS' else '')) + label); put(ws, r, 3, clf, align=center)
                    put(ws, r, 4, mine_a, fmt='0.000', align=center); put(ws, r, 5, ta, fmt='0.000', align=center, fill=fill_ref)
                    put(ws, r, 6, f'=IF(AND(ISNUMBER(D{r}),ISNUMBER(E{r})),D{r}-E{r},"-")', fmt='+0.000;-0.000;0.000', align=center)
                    put(ws, r, 7, mine_f, fmt='0.000', align=center); put(ws, r, 8, tf, fmt='0.000', align=center, fill=fill_ref)
                    put(ws, r, 9, f'=IF(AND(ISNUMBER(G{r}),ISNUMBER(H{r})),G{r}-H{r},"-")', fmt='+0.000;-0.000;0.000', align=center)
                    r += 1
    last = r - 1
    put(ws, 4, 11, 'Summary', f_bold, fill_h, center); put(ws, 4, 12, 'AUC', f_bold, fill_h, center); put(ws, 4, 13, 'F1', f_bold, fill_h, center)
    put(ws, 5, 11, 'Comparisons'); put(ws, 5, 12, f'=COUNT(F5:F{last})', fmt='0', align=center); put(ws, 5, 13, f'=COUNT(I5:I{last})', fmt='0', align=center)
    put(ws, 6, 11, 'Within ±0.0005 (identical to 3 d.p.)'); put(ws, 6, 12, f'=SUMPRODUCT((ISNUMBER(F5:F{last}))*(ABS(IF(ISNUMBER(F5:F{last}),F5:F{last},1))<0.00051))', fmt='0', align=center)
    put(ws, 6, 13, f'=SUMPRODUCT((ISNUMBER(I5:I{last}))*(ABS(IF(ISNUMBER(I5:I{last}),I5:I{last},1))<0.00051))', fmt='0', align=center)
    put(ws, 7, 11, 'Within ±0.02'); put(ws, 7, 12, f'=SUMPRODUCT((ISNUMBER(F5:F{last}))*(ABS(IF(ISNUMBER(F5:F{last}),F5:F{last},1))<=0.02))', fmt='0', align=center)
    put(ws, 7, 13, f'=SUMPRODUCT((ISNUMBER(I5:I{last}))*(ABS(IF(ISNUMBER(I5:I{last}),I5:I{last},1))<=0.02))', fmt='0', align=center)
    put(ws, 8, 11, 'Mean absolute difference'); put(ws, 8, 12, f'=SUMPRODUCT(ABS(IF(ISNUMBER(F5:F{last}),F5:F{last},0)))/L5', fmt='0.000', align=center)
    put(ws, 8, 13, f'=SUMPRODUCT(ABS(IF(ISNUMBER(I5:I{last}),I5:I{last},0)))/M5', fmt='0.000', align=center)
    for j, w in enumerate([36, 14, 10, 11, 11, 11, 11, 11, 11, 3, 34, 9, 9], 1): ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = 'A5'

# ---------------- README (first sheet)
ws = wb.create_sheet('README', 0)
lines = NOTES.get('readme', [])
put(ws, 1, 1, NOTES.get('title', 'Recall results'), f_title, b=False)
for i, (head, text) in enumerate(lines, 3):
    put(ws, i, 1, head, f_bold, None, Alignment(vertical='top', wrap_text=True), b=False)
    put(ws, i, 2, text, f_norm, None, Alignment(vertical='top', wrap_text=True), b=False)
    ws.row_dimensions[i].height = max(15, 15 * (1 + len(text) // 105))
ws.column_dimensions['A'].width = 26; ws.column_dimensions['B'].width = 110
wb.save(OUT)
print('saved', OUT, 'rows', len(df))
