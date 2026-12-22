"""COCO text-to-image pilot. Disabled downloads unless fetch is explicitly invoked.
Run each step separately. All model code is installed locally, never from the model repo.
"""
import argparse
from collections import Counter
import hashlib, json, io, os, tarfile, platform
from pathlib import Path
from itertools import combinations
import numpy as np

from bounds import totals
from controls import rr_no_ties, cdf
from archive import sha

ROOT=Path(__file__).resolve().parent/'coco_work'
DATA={
    'images':('undefined443/coco-karpathy-wds','cfebcb4fcca789339e869dc14edd4a180177a995',
              [f'test/test-{i:05}.tar' for i in range(5)]),
    'text':('yerevann/coco-karpathy','448fdb1bc7b2d09e46881c4541a14d796a3d41e8',
            ['data/test-00000-of-00001.parquet'])
}
MODELS={
    'clip':('openai/clip-vit-base-patch32','3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'),
    'openclip':('laion/CLIP-ViT-L-14-laion2B-s32B-b82K','1627032197142fbe2a7cfec626f4ced3ae60d07a'),
    'siglip2':('google/siglip2-base-patch16-224','75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'),
    'qwen':('Qwen/Qwen3-VL-Embedding-2B','9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda')
}

def require(ok,message):
    if not ok: raise ValueError(message)

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def fetch(root,target):
    from huggingface_hub import HfApi,hf_hub_download
    dataset=target in DATA
    repo,rev=(DATA[target] if dataset else MODELS[target])[:2]
    rt='dataset' if dataset else 'model'
    info=HfApi(token=False).repo_info(repo,repo_type=rt,revision=rev,files_metadata=True)
    require(info.sha==rev,'revision changed')
    pool={s.rfilename:s for s in info.siblings}
    if dataset:
        names=DATA[target][2]
    else:
        names=[s for s in pool if (('/' not in s and s.endswith(('.json','.txt','.model','.jinja'))) or
                                    s=='1_Pooling/config.json')]
        names+=['pytorch_model.bin' if target=='clip' else 'model.safetensors']
    files={}
    for name in sorted(names):
        md=pool[name]
        path=Path(hf_hub_download(repo,name,repo_type=rt,revision=rev,local_dir=root/target,token=False))
        digest=sha(path)
        require(path.stat().st_size==md.size,'download size mismatch')
        if md.lfs: require(md.lfs.sha256==digest,'download hash mismatch')
        else:
            git_bytes=('blob '+str(md.size)+'\0').encode()+path.read_bytes()
            require(hashlib.sha1(git_bytes,usedforsecurity=False).hexdigest()==md.blob_id,'git blob mismatch')
        files[name]=digest
    save(root/(target+'.json'),dict(repo=repo,rev=rev,files=files))

def verify(root,t):
    m=load(root/(t+'.json'))
    repo,rev=(DATA[t] if t in DATA else MODELS[t])[:2]
    require(m['repo']==repo and m['rev']==rev,'source changed')
    for name,sig in m['files'].items():
        require(sha(root/t/name)==sig,'file changed '+name)

def parse_shard(path):
    entries={}
    with tarfile.open(path,'r:') as tar:
        for member in tar:
            if not member.isfile(): continue
            key,ext=os.path.splitext(member.name)
            if ext not in ('.jpg','.json'): continue
            item=entries.setdefault(key,{})
            require(ext not in item and member.size<32_000_000,'duplicate or invalid tar entry')
            if ext=='.jpg':
                item[ext]=(member.offset_data,member.size)
            else:
                item[ext]=json.load(tar.extractfile(member))
    for entry in entries.values():
        meta=entry['.json']
        yield int(meta['cocoid']),meta['captions'],entry['.jpg']

def prepare(root):
    import pyarrow.parquet as pq
    for t in DATA: verify(root,t)
    meta=pq.read_table(root/'text'/DATA['text'][2][0]).to_pylist()
    require(len(meta)==5000 and len({r['imgid'] for r in meta})==5000,'unexpected split')
    photos={}
    for name in DATA['images'][2]:
        for uid,caps,offset in parse_shard(root/'images'/name):
            require(uid not in photos,'duplicate image')
            photos[uid]=(name,caps,offset)
    require(len(photos)==5000 and len({z['cocoid'] for z in meta})==5000,'bad photo count')
    rows=[]
    norm=lambda s:' '.join(s.split())
    for i,r in enumerate(sorted(meta,key=lambda z:z['imgid'])):
        uid=int(r['cocoid'])
        name,caps,offset=photos[uid]
        require(r['split']=='test' and len(r['sentences'])>=5,'split/caption mismatch')
        ref=list(map(norm,r['sentences']))
        require(len(caps)>=5 and not (Counter(map(norm,caps))-Counter(ref)),f'caption conflict {uid}')
        require(all(ref[:5]),'empty caption')
        rows.append(dict(id=uid,imgid=int(r['imgid']),fold=i//1000,tar=name,offset=offset,captions=ref[:5]))
    save(root/'index.json',rows)
    print('Locked order',sha(root/'index.json'))

def jpeg(root,row):
    from PIL import Image
    start,n=row['offset']
    with (root/'images'/row['tar']).open('rb') as fp:
        fp.seek(start)
        image=Image.open(io.BytesIO(fp.read(n)))
        require(image.format=='JPEG','not JPEG')
        return image.convert('RGB')

def caption_inputs(items,model):
    """Only SigLIP 2 needs explicit lowercasing for this tokenizer revision."""
    return [s.lower() for s in items] if model=='siglip2' else items


def encoder(root,m,device):
    import torch
    path=str(root/m)
    if m=='qwen':
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(path,device=device,local_files_only=True,trust_remote_code=False,
               model_kwargs={'dtype':torch.bfloat16 if device=='cuda' else torch.float32})
        def run(items,image):
            return model.encode(items,batch_size=len(items),show_progress_bar=False,
                                convert_to_tensor=True).float().cpu().numpy()
    else:
        from transformers import AutoImageProcessor,AutoTokenizer,AutoModel
        model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                    use_safetensors=m!='clip',weights_only=True).to(device).eval()
        image_proc=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        def run(items,image,*,legacy_case=False):
            if image:
                batch=image_proc(images=items,return_tensors='pt').to(device)
                out=model.get_image_features(pixel_values=batch['pixel_values'])
            else:
                sig=m=='siglip2'
                if not legacy_case:
                    items=caption_inputs(items,m)
                batch=tokenizer(items,return_tensors='pt',padding='max_length' if sig else True,
                                max_length=64 if sig else 77,truncation=True).to(device)
                out=model.get_text_features(**{k:v for k,v in batch.items() if k in ('input_ids','attention_mask') and
                                               not (sig and k=='attention_mask')})
            if hasattr(out,'pooler_output'): out=out.pooler_output
            return out.float().cpu().numpy()
    return run

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    require(x.ndim==2 and np.all(np.isfinite(x)),'invalid embeddings')
    n=np.linalg.norm(x,axis=1,keepdims=True)
    require((n>0).all(),'zero vectors')
    return x/n

def encode(root,model,device,batch,smoke):
    import torch, importlib.metadata as md, time
    start=time.monotonic()
    timer=lambda: round(time.monotonic()-start,1)
    for t in [model,'images','text']: verify(root,t)
    rows=load(root/'index.json')
    if smoke: rows=rows[:4]
    texts=[s for r in rows for s in r['captions']]
    run=encoder(root,model,device)
    def transform(data,image):
        blocks=[]
        with torch.inference_mode():
            size=batch if image else min(128,batch*4)
            last=-1
            for pos in range(0,len(data),size):
                sub=data[pos:pos+size]
                if pos*10//len(data)>last:
                    last=pos*10//len(data)
                    print(model, 'image' if image else 'text', pos,len(data),timer(),flush=True)
                vectors=unit(run([jpeg(root,r) for r in sub] if image else sub,image))
                require(len(sub)==len(vectors),'batch mismatch')
                blocks.append(vectors)
        return np.vstack(blocks)
    x=transform(rows,True)
    y=transform(texts,False)
    require(x.shape[1]==y.shape[1],'incompatible representations')
    if smoke:
        print('input shapes',x.shape,y.shape,'first similarities',y[:2]@x.T)
        return
    f=root/(model+'.npz')
    np.savez(f,images=x,texts=y)
    pkgs=['torch','transformers','numpy','pillow']+(['sentence-transformers'] if model=='qwen' else [])
    save(root/(model+'_run.json'),dict(index=sha(root/'index.json'),embeddings=sha(f),
         model_manifest=sha(root/(model+'.json')),device=device,batch=batch,
         text_batch=min(128,batch*4),seconds=timer(),
         peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
         versions={name:md.version(name) for name in pkgs},python=platform.python_version()))

def scores(images,texts,fold,ids,block=128):
    """Each consecutive group of five captions identifies exactly one positive."""
    size=len(images)
    require(len(texts)==5*size and len(np.unique(ids))==size,'input mismatch')
    sizes=np.unique(fold,return_counts=True)[1]
    require(len(sizes)>1 and sizes.min()==sizes.max() and min(sizes)>1,'unequal or empty folds')
    a,b=[],[]
    for start in range(0,len(texts),block):
        z=texts[start:start+block]@images.T
        pos=(start+np.arange(len(z)))//5
        actual=z[np.arange(len(z)),pos,None]
        beat=(z>actual)|((z==actual)&(ids[None,:]<ids[pos,None]))
        within=fold[None,:]==fold[pos,None]
        a.extend(np.sum(beat&within,axis=1))
        b.extend(np.sum(beat&~within,axis=1))
    a,b=np.array(a),np.array(b)
    N=np.full_like(a,size-1)
    m=np.full_like(a,sizes[0]-1)
    y=a+b
    result={'AUC':(1-a/m,1-y/N,1-y/N),'MRR':(1/(a+1),1/(y+1),rr_no_ties(N,y,m))}
    for k in (1,5,10):
        result[f'R{k}']=((a<k).astype(float),(y<k).astype(float),cdf(N,y,m,k-1))
    return a,b,result

def report(root):
    rows=load(root/'index.json')
    require(len(rows)==5000,'full split required')
    fold=np.array([r['fold'] for r in rows])
    ids=np.array([r['id'] for r in rows])
    values={}; intervals=[]
    for name in MODELS:
        info=load(root/(name+'_run.json'))
        path=root/(name+'.npz')
        require(sha(path)==info['embeddings'] and sha(root/'index.json')==info['index']
                and sha(root/(name+'.json'))==info['model_manifest'],'incompatible outputs')
        with np.load(path,allow_pickle=False) as z:
            a,b,v=scores(z['images'],z['texts'],fold,ids)
        values[name]=v
        np.savez_compressed(root/(name+'_ranks.npz'),kept=a,excluded=b)
        for B in (0,2,4,8,16,32,64):
            lo,hi=totals(2*a,2*b,[B//(1+a)],None)
            require(lo-1e-12<=v['MRR'][1].mean()<=hi+1e-12,'bounds violation')
            intervals.append(dict(model=name,B=B,low=lo,high=hi))
    output=[]
    for i,j in combinations(MODELS,2):
        for key in values[i]:
            o,c,r=[u-v for u,v in zip(values[i][key],values[j][key])]
            effects=np.stack([o,c,r,o-c,o-r,r-c],axis=1).reshape(len(rows),5,6).mean(1)
            # Resample query images, not individual captions. Condition on the fixed gallery.
            rng=np.random.default_rng(20261220)
            rep=np.concatenate([effects[rng.integers(len(rows),size=(50,len(rows)))].mean(1)
                                for _ in range(40)])
            for col,label in enumerate(['fixed','full','uniform','total','composition','size']):
                low,hi=np.quantile(rep[:,col],[.025,.975])
                output.append(dict(pair=i+'-'+j,metric=key,quantity=label,
                             mean=effects[:,col].mean(),low=low,high=hi))
    save(root/'contrasts.json',output)
    save(root/'bounds.json',intervals)

def count_metrics(a,b):
    size=5000
    sizes=[1000]
    N=np.full_like(a,size-1)
    m=np.full_like(a,sizes[0]-1)
    y=a+b
    result={'AUC':(1-a/m,1-y/N,1-y/N),'MRR':(1/(a+1),1/(y+1),rr_no_ties(N,y,m))}
    for k in (1,5,10):
        result[f'R{k}']=((a<k).astype(float),(y<k).astype(float),cdf(N,y,m,k-1))
    return result

def report_counts(root):
    rows=range(5000)
    values={}; intervals=[]
    for name in MODELS:
        with np.load(root/(name+'_ranks.npz'),allow_pickle=False) as z:
            a,b=z['kept'].astype('int64'),z['excluded'].astype('int64')
        v=count_metrics(a,b)
        values[name]=v
        for B in (0,2,4,8,16,32,64):
            lo,hi=totals(2*a,2*b,[B//(1+a)],None)
            require(lo-1e-12<=v['MRR'][1].mean()<=hi+1e-12,'bounds violation')
            intervals.append(dict(model=name,B=B,low=lo,high=hi))
    output=[]
    for i,j in combinations(MODELS,2):
        for key in values[i]:
            o,c,r=[u-v for u,v in zip(values[i][key],values[j][key])]
            effects=np.stack([o,c,r,o-c,o-r,r-c],axis=1).reshape(len(rows),5,6).mean(1)
            # Resample query images, not individual captions. Condition on the fixed gallery.
            rng=np.random.default_rng(20261220)
            rep=np.concatenate([effects[rng.integers(len(rows),size=(50,len(rows)))].mean(1)
                                for _ in range(40)])
            for col,label in enumerate(['fixed','full','uniform','total','composition','size']):
                low,hi=np.quantile(rep[:,col],[.025,.975])
                output.append(dict(pair=i+'-'+j,metric=key,quantity=label,
                             mean=effects[:,col].mean(),low=low,high=hi))
    save(root/'contrasts.json',output)
    save(root/'bounds.json',intervals)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['fetch','prepare','smoke','encode','report'])
    ap.add_argument('--target',choices=[*DATA,*MODELS])
    ap.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--root',type=Path,default=ROOT)
    args=ap.parse_args()
    if args.step=='fetch':
        require(args.target is not None,'pass one --target')
        args.root.mkdir(exist_ok=True,parents=True)
        fetch(args.root,args.target)
        return
    os.environ['HF_HUB_OFFLINE']='1'
    if args.step=='prepare': prepare(args.root)
    elif args.step=='report': report(args.root)
    else:
        require(args.target in MODELS and args.batch>=1,'pass a model and positive batch size')
        encode(args.root,args.target,args.device,args.batch,args.step=='smoke')

if __name__=='__main__':
    main()
