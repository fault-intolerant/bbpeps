"""Write gross_family.csv (Fig. 9 of the paper) and colour_threshold.csv (Fig. 10) from ../summary.json.

  python3 make_csv.py

Both files are columns of data/summary.json, which scripts/summarize.py makes from the per-shot files in
ml/ and bposd/.  All errors are one standard error.  soft is the mean of 1 - max_h q(h|s), the estimate of the
ML failure rate that the figures show; ic is I_c / k.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
rows = json.load(open(os.path.join(DATA, 'summary.json')))
NOTE = '# source: data/summary.json; errors are one standard error\n'

GROSS = ['Lx', 'Ly', 'n', 'k', 'p', 'shots', 'ml_fail', 'ml_fail_se', 'soft', 'soft_se', 'ic', 'ic_se', 'osd0', 'osd0_se',
         'osd_cs10', 'osd_cs10_se', 'osd0_ratio', 'osd0_ratio_se', 'osd_cs10_ratio', 'osd_cs10_ratio_se', 'full_chains',
         'seconds']
with open(os.path.join(HERE, 'gross_family.csv'), 'w', newline='') as f:
    f.write(NOTE)
    w = csv.writer(f)
    w.writerow(GROSS)
    for r in sorted((r for r in rows if r['code'] == 'gross'), key=lambda r: (r['Lx'], r['p'])):
        w.writerow([r[c] for c in GROSS])

# column of colour_threshold.csv: key of summary.json
COLOUR = {'L': 'Lx', 'p': 'p', 'N': 'shots', 'soft_fail': 'soft', 'soft_fail_se': 'soft_se', 'Ic_over_k': 'ic',
          'Ic_over_k_se': 'ic_se', 'ml_fail': 'ml_fail', 'ml_fail_se': 'ml_fail_se'}
with open(os.path.join(HERE, 'colour_threshold.csv'), 'w', newline='') as f:
    f.write(NOTE)
    w = csv.writer(f)
    w.writerow(list(COLOUR) + ['source'])
    for r in sorted((r for r in rows if r['code'] == 'colour'), key=lambda r: (r['Lx'], r['p'])):
        w.writerow([r[c] for c in COLOUR.values()] + ['bbpeps data/ml'])
print('wrote gross_family.csv and colour_threshold.csv')
