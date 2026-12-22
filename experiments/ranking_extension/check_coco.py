"""Independent ranking checks and local preparation of the count-only replay."""
import hashlib, importlib.metadata as meta
from pathlib import Path
from itertools import combinations
import numpy as np
from archive import OUT, dump
from coco import ROOT, MODELS, save, load, sha
from coco_replay import attest, read

def main():
    root=ROOT
    summary=[]
    rows=load(root/'index.json')
    assert sha(root/'index.json')=='cde7b4f87671864b87f0172a32def013f938a9aae2d5ab1b11f03ebe35d8f294'
    assert sha(Path(__file__).with_name('COCO_LOCK.md'))=='61a2ac7bf8435c9340b039b5093fa8d95bec04311f74ba26f741d89efa9c8f24'
    ids=np.array([r['id'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    dest=OUT/'coco_counts'
    dest.mkdir(exist_ok=True)
    for m in MODELS:
        info=load(root/(m+'_run.json'))
        with np.load(root/(m+'.npz'),allow_pickle=False) as f:
            x,y=f['images'],f['texts']
        assert x.shape[0]==5000 and y.shape==(25000,x.shape[1])
        assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-6,rtol=0)
        assert np.allclose(np.linalg.norm(y,axis=1),1,atol=1e-6,rtol=0)
        filename=m+'_ranks.npz'
        with np.load(root/filename,allow_pickle=False) as f:
            a,b=f['kept'],f['excluded']
        # Reference uses lexicographic sorting rather than counting indicators.
        # Eight whole query images per fold, five captions per image.
        checked=changed=hit_changes=0
        test=[q for i in range(5) for q in range(i*5000,i*5000+40)]
        double=y[test].astype(np.float64)@x.astype(np.float64).T
        for k,q in enumerate(test):
            start=q//128*128
            if k==0 or start!=previous:
                single=y[start:start+128]@x.T
            previous=start
            def ranks(scores):
                order=np.lexsort((ids,-scores))
                pos=q//5
                t=int(np.flatnonzero(order==pos)[0])
                o=np.count_nonzero(folds[order[:t]]==folds[pos])
                return o,t
            expected=(a[q],a[q]+b[q])
            assert ranks(single[q-start])==expected
            alt=ranks(double[k])
            checked+=1
            changed+=int(alt!=expected)
            hit_changes+=int(any((i==0)!=(j==0) for i,j in zip(expected,alt)))
        (dest/filename).write_bytes((root/filename).read_bytes())
        print(m,'verified',checked,'FP64 rank differences',changed,'hit differences',hit_changes)
        summary.append(dict(model=m,dim=x.shape[1],image_batch=info['batch'],text_batch=info['text_batch'],
                    text_only_seconds=info.get('text_correction',{}).get('text_only_seconds',0),
                    seconds=info['seconds'],peak_mib=round(info['peak_gpu_bytes']/1024**2,2),verified=checked,
                    fp64_diff_rows=changed,fp64_hit_diff_rows=hit_changes,model_rev=MODELS[m][1]))
    dump('coco_fits.tsv',summary)
    libs=['torch','torchvision','transformers','sentence-transformers','Pillow','tokenizers',
          'numpy','scipy','pyarrow','huggingface_hub','sentencepiece','safetensors','scikit-learn']
    save(OUT/'coco_versions.json',{n:meta.version(n) for n in libs})
    for r in read('coco_all.tsv'):
        assert float(r['low'])<=float(r['high']) and np.isfinite(float(r['mean']))
    for r in read('coco_joint.tsv'):
        assert float(r['low'])<=float(r['estimate'])<=float(r['high'])
    attest(dest)
if __name__=='__main__':main()
