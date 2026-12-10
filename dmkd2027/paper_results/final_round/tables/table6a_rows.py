"""Rows for Table 6A (same definitions as the published table): mean Class-NMI / max regret over the 3 confirmation sets,
the 11 dual-backbone sets and all 14; regret = (best of DCH and the 10 centroids on that set) - method; W/T/L with +-.005;
mean Delta = mean(DCH - method). Best centroid per set copied from Table 5 (tab:master-14)."""
import json, glob, numpy as np
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'  # paper_results/final_round/
rows = {}
for f in glob.glob(R + 'F12/*.json') + glob.glob(R + 'FBIG/*.json'):
    d = json.load(open(f)); rows[{'imnet': 'imagenet', 'inat': 'inat21'}.get(d['name'], d['name'])] = d['class_nmi_primary']
best_cent = dict(domainnet=.694, nabirds=.815, dbpedia=.578, imagenet=.800, cifar100=.850, cub200=.889, inat21=.763, places365=.550,
                 aircraft=.779, wos=.699, **{'20ng': .797}, shapenet55=.436, modelnet40=.300, scannet200=.375)
assert set(best_cent) == set(rows), (set(best_cent) ^ set(rows))
conf = ['domainnet', 'nabirds', 'dbpedia']; dual = [n for n in rows if n not in ('shapenet55', 'modelnet40', 'scannet200')]; all14 = list(rows)
orc = {n: max(best_cent[n], rows[n]['DCH']) for n in rows}
def stat(m):
    out = []
    for S in (conf, dual, all14):
        v = [rows[n][m] for n in S]; reg = [orc[n] - rows[n][m] for n in S]
        out.append(f"{np.mean(v):.3f} / {max(reg):.3f}")
    d = [rows[n]['DCH'] - rows[n][m] for n in all14]
    w, t, l = sum(x > .005 for x in d), sum(abs(x) <= .005 for x in d), sum(x < -.005 for x in d)
    return out + [f"{w} / {t} / {l}", f"{np.mean(d):+.3f}"]
for m in ['DCH', 'M1 Mean-Prob', 'M2 Cache+L2H (P)', 'M3 Cache+L2H (log P)', 'F2 Centroid-Softmax+DCH (plain)', 'F2 Centroid-Softmax+DCH (mc)', 'F6 DCH forced sum', 'F6 DCH forced mean']:
    print(f"{m:34s}", " & ".join(stat(m)))
print('dual-set count', len(dual))
# single encoder (22 cells)
cells = []
for f in sorted(glob.glob(R + 'F56/f5_*.json')):
    d = json.load(open(f))
    for l, e in d['encoders'].items(): cells.append((d['name'], ['first', 'second'][int(l)], e))
for n in ('imnet', 'inat'):
    d = json.load(open(R + f'FBIG/{n}.json'))
    for l, e in d['F5'].items(): cells.append((n, l, e))
print(len(cells))
for comp in ('mean-centered UPGMA', 'best'):
    d = [e['cls']['DCH'] - (max(v for k, v in e['cls'].items() if k != 'DCH') if comp == 'best' else e['cls'][comp]) for _, _, e in cells]
    print(comp, sum(x > .005 for x in d), sum(abs(x) <= .005 for x in d), sum(x < -.005 for x in d), f"{np.mean(d):+.3f}")
json.dump([dict(set=n, encoder=l, kernel=e['kernel'], **{k: v for k, v in e['cls'].items()}) for n, l, e in cells], open(R + 'tables/f5_cells.json', 'w'), indent=1)
