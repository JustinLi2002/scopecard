"""Rebuild the post hoc resolution study from archived counts, then check against old analyses."""
from collections import Counter,defaultdict
import gzip
import json
import csv
import numpy as np
from archive import OUT, ROOT, load_wn, sha, dump
from margin_check import check_strata, analyse, fit, NAMES, LEVELS, records, report, EPS


def table(filename):
    with (OUT/filename).open(encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def hist(x,y,r,k):
    keys = k//r
    return {str(h):[[[v,n] for v,n in sorted(Counter(z[keys==h].tolist()).items())]
                    for z in (x,y)] for h in sorted({k//v for v in range(1,k+2)})}


def stratified(x,y,r,keys,outputs):
    groups=defaultdict(lambda:([],[]))
    for i,key in enumerate(keys):
        a,b=groups[(8//int(r[i]),*key)]
        a.append(int(x[i]))
        b.append(int(y[i]))
    outputs.append([[list(key),*[[[v,n] for v,n in sorted(Counter(z).items())] for z in lists]]
                    for key,lists in sorted(groups.items())])
    return fit([(sorted(a),sorted(b)) for a,b in groups.values()],True)


def rebuild():
    from units import strata
    side,relation=strata(OUT/'wn_units.npz')
    original={k:json.loads((OUT/(k+'_five_bands.json')).read_bytes()) for k in NAMES}
    fine={'wn':defaultdict(list),'coco':{}}
    actual=defaultdict(list)
    strata={key:defaultdict(list) for key in ('capacities','relation_side_caps')}
    blocks={key:defaultdict(list) for key in strata}
    for m,s,tid,n,nu,a,t,b,u,d in load_wn():
        if m=='popularity':
            continue
        x,y=2*a+t,2*b+u
        r=1+(x+1)//2
        assert len(fine['wn'][m])==s
        assert hist(x,y,r,8)==original['wn'][m][s]
        fine['wn'][m].append(hist(x,y,r,64))
        actual['wn',m].append((np.mean(1/r),np.mean(1/(1+(x+y+1)//2))))
        strata['capacities'][m].append(stratified(x,y,r,zip(n.tolist(),nu.tolist()),blocks['capacities'][m]))
        strata['relation_side_caps'][m].append(stratified(x,y,r,zip(n.tolist(),nu.tolist(),side,relation),blocks['relation_side_caps'][m]))
    hashes={z['file']:z['sha256'] for z in table('coco_manifest.tsv')}
    for m in NAMES['coco']:
        p=OUT/'coco_counts'/(m+'_ranks.npz')
        assert sha(p)==hashes[p.name]
        with np.load(p,allow_pickle=False) as f:
            x,y=(f[key].astype(int) for key in ('kept','excluded'))
        assert x.shape==y.shape==(25000,)
        r=x+1
        assert hist(x,y,r,8)==original['coco'][m]
        fine['coco'][m]=hist(x,y,r,64)
        actual['coco',m].append((np.mean(1/r),np.mean(1/(r+y))))
    return original,fine,actual,strata,blocks


def audit():
    original,fine,actual,strata,blocks=rebuild()
    ref={}
    for r in table('wn_minimal_pairs.tsv'):
        if r['release']=='bucket' and r['learned']=='1':
            ref['wn',int(r['B']),r['seed'],r['pair']]=tuple(float(r[k]) for k in ('low','high','actual'))
    for r in table('coco_identification.tsv'):
        ref['coco',int(r['B']),'mean',r['pair']]=tuple(float(r[k]) for k in ('lower','upper','observed'))
    assert len(ref)==len(LEVELS)*(60+6)
    def joined(row):
        name=row['dataset']
        i,j=row['pair'].split('-')
        def get(m):
            vals=actual[name,m]
            return np.mean(vals,axis=0) if row['seed']=='mean' else np.array(vals[int(row['seed'])])
        d,g=(get(i)-get(j))*row['sign']
        assert abs(d-row['retained'])<EPS and row['low']-EPS<=g<=row['high']+EPS
        if row['direction']:
            assert (g>d)==(row['change']=='above') and g>0
        return float(g)
    output=[]
    for name in NAMES:
        for b in LEVELS:
            check=analyse(fine[name],name,64,b)
            if b==8:
                assert check==analyse(original[name],name,8,8)
            report(check)
            for row in check:
                g=joined(row)
                low,high,exact=ref.pop((name,b,row['seed'],row['pair']))
                if row['sign']==-1:
                    low,high,exact=-high,-low,-exact
                assert max(abs(row['low']-low),abs(row['high']-high),abs(g-exact))<EPS
                output.append(dict(**row,observed=g,bands=len({b//r for r in range(1,b+2)})))
    assert not ref
    extras=[]
    for key,z in strata.items():
        r=list(records(z,'wn',8))
        assert check_strata(blocks[key],original['wn'],key)==r
        print(key,end='  ')
        report(r)
        for row in r:
            g=joined(row)
            v=next(o for o in output if o['dataset']=='wn' and o['B']==8 and o['seed']==row['seed'] and o['pair']==row['pair'])
            assert row['low']>=v['low']-EPS and row['high']<=v['high']+EPS
            extras.append(dict(**row,variant=key,observed=g))
    for name in NAMES:
        (OUT/(name+'_sixteen_bands.json')).write_text(json.dumps(fine[name],separators=(',',':')),encoding='utf8')
    for key in blocks:
        (OUT/('wn_'+key+'.json')).write_text(json.dumps(blocks[key],separators=(',',':')),encoding='utf8')
    dump('margin_pairs.tsv',output)
    dump('margin_strata.tsv',extras)
    print('Checked',len(output),'archived comparisons,',len(extras),'additional sensitivity rows.')


if __name__=='__main__':
    audit()
