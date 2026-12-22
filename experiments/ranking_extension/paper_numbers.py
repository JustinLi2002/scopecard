"""Collect tagged quantities in the local manuscript draft from archived result tables."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent / 'results'


def rows(name, **keys):
    with (ROOT / (name + '.tsv')).open(encoding='utf-8', newline='') as f:
        return [row for row in csv.DictReader(f, delimiter='\t')
                if all(row[k] == str(v) for k, v in keys.items())]


def row(name, **keys):
    result, = rows(name, **keys)
    return result


def results():
    d = {}
    for b in (0, 2, 8, 16):
        w = rows('wn_minimal_pairs', B=b, release='bucket', learned=1)
        for avg, suffix in [(True, 'avg'), (False, 'seed')]:
            sub = [r for r in w if (r['seed'] == 'mean') == avg]
            assert len(sub) == (10 if avg else 50)
            assert all(float(r['low'])-1e-12 <= float(r['actual']) <= float(r['high'])+1e-12 for r in sub)
            d[f'wn{b}{suffix}'] = sum(int(r['identified']) for r in sub)
        c = rows('coco_identification', B=b)
        assert len(c) == 6
        for r in c:
            lo, value, hi = map(float, (r['lower'], r['observed'], r['upper']))
            assert lo-1e-12 <= value <= hi+1e-12
            assert int(r['resolved']) == int(lo > 1e-12 or hi < -1e-12)
        d[f'coco{b}'] = sum(int(r['resolved']) for r in c)
        d[f'width{b}'] = median(float(r['width']) for r in c)
    witness = rows('wn_pairs', metric='MRR', level='hist', seed='mean', learned=1)
    assert len(witness) == 10 and all(int(r['both_signs']) == 1 for r in witness)
    assert [(r['pair'], r['seed']) for r in rows('wn_minimal_pairs', B=8,
            release='bucket', learned=1, identified=0)] == [('conve-distmult', '3')]
    example = row('coco_identification', B=8, pair='openclip-siglip2')
    for k in ['observed','lower','upper']:
        d['close'+k] = float(example[k])
    for m in ['R1','MRR']:
        fixed = rows('coco_all', metric=m, quantity='fixed')
        assert len(fixed) == 6
        d[m+'preserved'] = sum(float(row('coco_all', metric=m, pair=r['pair'], quantity='full')['mean'])
                              *float(r['mean']) > 0 for r in fixed)
    family = rows('coco_joint', family='primary6')
    assert len(family) == 6
    changed = row('coco_joint', family='primary6', pair='clip-siglip2')
    d['changes'] = sum(int(r['resolved']) for r in family)
    for k, label in zip(('estimate','low','high'), ('shift','lo','hi')):
        d[label] = 100*float(changed[k])
    for k in ('fixed','full','composition','size','uniform'):
        r = row('coco_all', pair=changed['pair'], metric='R1', quantity=k)
        d[k] = (-100 if k in ('fixed','full','uniform') else 100)*float(r['mean'])
    assert abs(d['full'] - d['fixed'] - d['shift']) < 1e-10
    for m in ('clip','openclip','siglip2','qwen'):
        for k in ('fixed','full'):
            d[m+k] = 100*float(row('coco_scores', model=m, metric='R1')[k])
    for r in family:
        key = r['pair'].replace('-','')
        # A-B fixed minus full equals the increase in B's lead over A.
        for k in ('estimate','low','high'):
            d[key+k] = 100*float(r[k])
        for b in (0,8):
            bounds = row('coco_identification', B=b, pair=r['pair'])
            for k in ('lower','upper','observed'):
                d[key+str(b)+k] = float(bounds[k])
    joint = rows('coco_joint',family='joint18')
    assert len(joint)==18
    d['jointchanges'] = sum(int(r['resolved']) for r in joint if r['quantity']=='total')
    d['jointparts'] = sum(int(r['resolved']) for r in joint if r['quantity']!='total')
    for dataset, pair in [('GW','lgcn2-lgcn3'),('WN','conve-distmult')]:
        for k in ('fixed','random','full','composition','size'):
            r = row('paired_checks', dataset=dataset,pair=pair,contrast=k)
            d[dataset+k] = float(r['estimate_lo'])
            d[dataset+k+'hi'] = float(r['estimate_hi'])
            for suffix in ('lo','hi'):
                d[dataset+k+'ci'+suffix] = float(r['bootstrap_'+suffix])
    runs = rows('coco_fits')
    assert len(runs) == 4
    assert all(int(r['fp64_diff_rows']) == 0 for r in runs)
    d['text_time']=float(row('coco_fits', model='siglip2')['text_only_seconds'])
    original=row('case_sensitivity',run='original',pair='clip-siglip2')
    for key,suffix in zip(('estimate','low','high','sig_fixed','sig_full'),('shift','lo','hi','fixed','full')):
        d['old'+suffix]=100*float(original[key])
    d['elapsed'] = sum(float(r['seconds']) for r in runs)
    d['checked'] = sum(int(r['verified']) for r in runs)
    # Post hoc. Recompute the two different comparisons before collecting their totals.
    for name,n in [('wn',10),('coco',6)]:
        for b in [0,2,4,8,16,32,64]:
            group=rows('margin_pairs',dataset=name,B=b,seed='mean')
            assert len(group)==n and len({v['pair'] for v in group})==n
            for v in group:
                lo,hi,g,w,z,o=[float(v[k]) for k in ('low','high','retained','witness_lo','witness_hi','observed')]
                assert g>0 and lo-1e-12<=o<=hi+1e-12 and lo-1e-12<=w<=z<=hi+1e-12
                assert int(v['preserved'])==int(lo>1e-12)
                assert int(v['direction'])==int(lo>1e-12 and (hi<g-1e-12 or g<lo-1e-12))
                assert int(v['both'])==int(1e-12<w<g-1e-12 and g<z-1e-12)
            prefix=name+str(b)
            for col in ('preserved','direction','both'):
                d[prefix+col]=sum(int(v[col]) for v in group)
            d[prefix+'matched']=sum(int(r['preserved']) for r in rows('margin_pairs',dataset=name,B=b)
                                    if r['seed']!='mean')
            d[prefix+'singlechange']=sum(int(r['direction']) for r in rows('margin_pairs',dataset=name,B=b)
                                         if r['seed']!='mean')
            d[prefix+'width']=median(float(v['high'])-float(v['low']) for v in group)
    for mode in ('capacities','relation_side_caps'):
        group=rows('margin_strata',variant=mode,seed='mean')
        assert len(group)==10 and all(int(r['preserved']) for r in group)
        for key in ['direction','both']:
            d[mode.replace('_','')+key]=sum(int(r[key]) for r in group)
    for name,pair in [('wn','conve-distmult'),('coco','siglip2-qwen')]:
        v=row('margin_pairs',dataset=name,B=8,pair=pair,seed='mean')
        for key in ('low','high','witness_lo','witness_hi','observed','retained'):
            d[name+'example'+key.replace('_','')]=float(v[key])
    return d


if __name__ == '__main__':
    out = ROOT / 'paper_numbers.json'
    data = results()
    if '--write' in sys.argv:
        out.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    if data != json.loads(out.read_text(encoding='utf-8')):
        raise SystemExit('paper_numbers.json does not match result tables')
    print(len(data), 'derived quantities checked')
