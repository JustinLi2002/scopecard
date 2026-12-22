"""Re-encode only SigLIP 2 captions from a verified original run, into a separate directory."""
import os,sys,time,importlib.metadata as meta
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                  TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import numpy as np
import torch
import coco


def main(old, dest):
    assert old.resolve()!=dest.resolve()
    name='siglip2'
    start=time.monotonic()
    assert torch.cuda.is_available()
    info=coco.load(old/'siglip2_run.json')
    assert info['device']=='cuda' and info['text_batch']==128
    for k,v in info['versions'].items():
        assert meta.version(k)==v,(k,v,meta.version(k))
    assert coco.sha(dest/'index.json')==info['index']==coco.sha(old/'index.json')
    assert coco.sha(dest/'siglip2.json')==info['model_manifest']
    assert coco.sha(old/'siglip2.npz')==info['embeddings']
    assert not (dest/'siglip2.npz').exists()
    coco.verify(dest,name)
    rows=coco.load(dest/'index.json')
    texts=[t for row in rows for t in row['captions']]
    assert len(texts)==25000
    same=np.array([t==t.lower() for t in texts])
    assert same.sum()==3699
    with np.load(old/'siglip2.npz',allow_pickle=False) as src:
        images=src['images']
        original=src['texts']
    assert images.shape==(5000,768) and original.shape==(25000,768)
    encode=coco.encoder(dest,name,'cuda')
    batch=info['text_batch']
    with torch.inference_mode():
        first=coco.unit(encode(texts[:batch],False,legacy_case=True))
        diff=np.max(np.abs(first-original[:batch]))
        print('Original pipeline, 128-caption check, max absolute drift',diff,flush=True)
        assert diff<=2e-6
        decoded=[]
        for i in range(0,len(texts),batch):
            decoded.append(coco.unit(encode(texts[i:i+batch],False)))
            if i%3200==0:print('Captions',i+len(decoded[-1]),flush=True)
    result=np.vstack(decoded)
    assert result.shape==original.shape
    unchanged=float(np.max(np.abs(original[same]-result[same])))
    print('Unchanged controls',same.sum(),'max absolute drift',unchanged)
    assert unchanged<=2e-6
    np.savez(dest/'siglip2.npz', images=images,texts=result)
    with np.load(dest/'siglip2.npz',allow_pickle=False) as f: assert np.array_equal(f['images'],images)
    elapsed=round(time.monotonic()-start,1)
    amended=dict(info,embeddings=coco.sha(dest/'siglip2.npz'),
                 timing_scope='seconds and peak_gpu_bytes describe the initial full encoding',
                 text_correction={'transformation':'str.lower before tokenization','original_embeddings':info['embeddings'],
                    'text_only_seconds':elapsed,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
                    'first_batch_max_abs_error':float(diff),'unchanged_texts':int(same.sum()),
                    'unchanged_max_abs_error':unchanged,'input_case_changes':int((~same).sum())})
    coco.save(dest/'siglip2_run.json',amended)
    print('Verified. Correction elapsed seconds',elapsed)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
