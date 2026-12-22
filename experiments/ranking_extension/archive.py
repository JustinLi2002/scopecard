"""All study inputs are existing files. Write only below this script's results folder."""
from pathlib import Path
from itertools import combinations
import csv, sys, hashlib, json
import numpy as np

HERE = Path(__file__).resolve().parent
import os
ROOT = Path(os.environ.get('REPLAY_EXPERIMENTS',HERE.parent))
OUT = HERE/'results'
GW = ROOT/'results/gowalla'
WN = ROOT/'results/wn18rr_runs/E2'
WN_MODELS = ('complex','conve','distmult','rescal','transe','popularity')
GW_MODELS = ('lgcn2','lgcn3','mf','popularity')
sys.path.insert(0,str(ROOT/'scripts'))
import analyze_wn18rr as wn
from bounds import METRICS, bounds, rank, blocks, value

def dump(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',encoding='utf8',newline='') as file:
        wr = csv.DictWriter(file,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check_record(table, model,seed,key,z):
    v = table[model,str(seed),key]
    assert abs(np.mean(z)-v)<1e-9,(model,seed,key,v,np.mean(z))

def records(kind):
    path = GW/'analysis/records.tsv' if kind=='gw' else ROOT/'results/wn18rr_analysis/records.tsv'
    with path.open(encoding='utf8') as f:
        rows = csv.DictReader(f,delimiter='\t')
        return {(r['subject'],r['seed'],r['quantity']): float(r['value']) for r in rows
                if (r['design'],r['estimand'])==(('gowalla','E2_primary') if kind=='gw' else ('E2','primary'))
                and r['seed'].isdigit() and r['subject'] in WN_MODELS+GW_MODELS}

def runs(models):
    for m in models:
        for s in range(1 if m=='popularity' else 5):
            yield m,s

def load_raw_wn():
    table = records('wn')
    seen = None
    for m,s in runs(WN_MODELS):
        d = WN/f'{m}_s{s}'/'score_bench_test'
        q, tid, side, saved, cc = wn.load_score(d)
        (n,a,t),(nu,b,u) = wn.region_sets(cc,'primary')
        assert len(q)==len(set(q))==6266 and len(set(tid))==3133
        assert np.all((a+t<=n)&(b+u<=nu)) and np.min(cc)>=0
        if seen is not None:
            assert all(np.array_equal(i,j) for i,j in zip(seen,(q,n,nu)))
        seen = (q,n,nu)
        x,y = 2*a+t,2*b+u
        assert np.array_equal(rank(x+y),saved)
        for z,cap,tag in [(x,n,'O'),(x+y,n+nu,'C')]:
            for key,val in [('rr',1/rank(z)),('h1',rank(z)<=1),('h10',rank(z)<=10),('auc',1-z/(2*cap))]:
                check_record(table,m,s,key+'_'+tag,val)
        yield m,s,tid,n,nu,a,t,b,u,d

def load_wn():
    if (OUT/'wn_units.npz').is_file():
        import units
        yield from units.from_rows(sys.modules[__name__])
    else:
        yield from load_raw_wn()

def run_bounds():
    rows, hashes, pool = [], [], {}
    for m,s,tid,n,nu,a,t,b,u,d in load_wn():
        for path in sorted(d.glob('*.tsv.gz')):
            hashes.append(dict(file=path.relative_to(ROOT).as_posix(),sha256=sha(path)))
        x,y = 2*a+t,2*b+u
        for metric,k in METRICS.items():
            r = bounds(x,y,nu,k)
            pool[m,s,metric] = r
            if k is None:
                # Feasible even when global rearrangement is not optimal under rounded ties.
                # A diagnostic added after the first replay to check sign attainability.
                groups = list(blocks(x,y,[nu]))
                lower = sum(value(i+j[::-1]).sum() for i,j in groups)/len(x)
                upper = sum(value(i+j).sum() for i,j in groups)/len(x)
                pool[m,s,'witness'] = min(lower, r["parity"][0]), max(upper, r["parity"][1])
            for level,(lo,hi) in r.items():
                rows.append(dict(model=m,seed=s,metric=metric,level=level,low=lo,high=hi,width=hi-lo))
    if hashes: dump('wn_inputs.tsv',hashes)
    dump('wn_fit_bounds.tsv',rows)
    pairs, summary = [],[]
    for metric in METRICS:
        for level in pool['conve',0,metric]:
            for i,j in combinations(WN_MODELS,2):
                def get(m,which,seed):
                    values = [pool[m,s,'witness'] if which=='witness' else pool[m,s,metric][which]
                              for s in range(1 if m=='popularity' else 5)]
                    return np.mean(values,axis=0) if seed=='mean' else np.asarray(values[seed%len(values)])
                for s in ['mean',0,1,2,3,4]:
                    def pair(what):
                        return get(i,what,s)-get(j,what,s)[::-1]
                    lo,hi = pair(level)
                    actual = pair('joined')[0]
                    identified = int(lo>1e-12 or hi< -1e-12)
                    assert lo-1e-12<=actual<=hi+1e-12
                    # Every parity-preserving alignment is a feasible unlinked alignment.
                    lower,upper = pair('witness' if level=='hist' and metric=='MRR' else level)
                    assert lo-1e-12 <= lower and upper <= hi+1e-12
                    both = int(lower < -1e-12 and upper > 1e-12) if level!='means' else -1
                    pairs.append(dict(metric=metric,level=level,pair=i+'-'+j,seed=s,
                                      learned=int(j!='popularity'),low=lo,high=hi,width=hi-lo,
                                      actual=actual,identified=identified,both_signs=both,
                                      feasible_low=lower if level!='means' else 'NA',
                                      feasible_high=upper if level!='means' else 'NA'))
            for group in ('all','learned'):
                z=[p for p in pairs if p['metric']==metric and p['level']==level and (p['learned'] or group=='all')]
                means=[p for p in z if p['seed']=='mean']
                summary.append(dict(metric=metric,level=level,group=group,pairs=len(means),
                                    resolved=sum(p['identified'] for p in means),
                                    witnessed_both=sum(p['both_signs'] for p in means) if level!='means' else 'NA',
                                    seed_pairs=5*len(means),resolved_seed=sum(p['identified'] for p in z if p['seed']!='mean'),
                                    median_width=np.median([p['width'] for p in means])))
    dump('wn_pairs.tsv',pairs)
    dump('wn_release.tsv',summary)
    for r in summary:
        if r['group']=='all':
            print(r['metric'],r['level'],r['resolved'],r['witnessed_both'],round(r['median_width'],6))

if __name__=='__main__':
    run_bounds()
