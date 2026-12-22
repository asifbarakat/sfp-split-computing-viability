"""Windows, run after predict.py. Use --smoke for a first-block validation."""
import sys,time,ctypes as ct,io,contextlib,json,csv,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
out=Path(__file__).resolve().parent
root=out.parents[1]
cache=out/'cache'
smoke='--smoke' in sys.argv
names=['base','sfp','ae']
worker=next((n for n in names if n in sys.argv),None)
parallel='--parallel' in sys.argv
dest=cache if smoke else out
N=100 if smoke else 5000
B=30 if smoke else 2000
seed=20261221
paths=[cache/f'block{i:04}.npz' for i in range(0,N,100)]
gt=COCO(str(root/'datasets/coco/annotations/instances_val2017.json'))
ids=sorted(gt.getImgIds())[:N]
cats=sorted(gt.getCatIds())
index={iid:i for i,iid in enumerate(ids)}
def load(key):
    chunks=[]
    for p in paths:
        with np.load(p) as file: chunks.append(file[key])
    return np.concatenate(chunks)
counts=load('counts')
assert np.array_equal(counts[:,0],ids)
rng=np.random.default_rng(seed)
weights=np.ones((B+1,N),np.uint8)
for i in range(1,B+1):
    w=np.bincount(rng.integers(N,size=N),minlength=N)
    assert w.max()<256
    weights[i]=w
score=ct.CDLL(str(out/'weighted.dll')).score
score.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
score.restype=None
rec=np.linspace(0,1,101)
def process(rows):
    g=np.zeros(N,np.uint16)
    scores,imgs,valid,hits=[],[],[],[]
    bit=2**np.arange(10)
    for row in rows:
        if row is None:continue
        idx=index[row['image_id']]
        g[idx]=np.sum(row['gtIgnore']==0)
        if len(row['dtScores']):
            scores.extend(row['dtScores'])
            imgs.extend([idx]*len(row['dtScores']))
            valid.append(~row['dtIgnore'])
            hits.append(row['dtMatches']>0)
    if scores:
        v=np.concatenate(valid,axis=1)
        h=np.concatenate(hits,axis=1)&v
        order=np.argsort(-np.array(scores),kind='stable')
        ev=np.empty((len(order),4),dtype=np.uint16)
        ev[:,0]=np.array(imgs)[order]
        ev[:,1]=(bit@h)[order]
        ev[:,2]=(bit@v)[order]
        ev[:,3]=1
        ties=(np.diff(np.array(scores)[order])==0)&(np.diff(ev[:,0])==0)
        for j in np.flatnonzero(ties)[::-1]:ev[j,3]+=ev[j+1,3]
    else:ev=np.empty((0,4),np.uint16)
    res=np.empty((B+1,10))
    score(N,B+1,len(ev),*[arr.ctypes.data for arr in (weights,g,ev,rec,res)])
    return res
def ref(ev,rows,w):
    # Explicitly duplicate each matched image record before official accumulation.
    order=np.repeat(np.arange(N),w)
    ev.evalImgs=[area[i] for area in rows for i in order]
    ev.accumulate()
    return ev.eval['precision'][:,:,0,:,-1].mean(axis=1).T
def evaluate(name):
    arr=load(name)
    result=[]
    t=time.time()
    err=0.
    with ThreadPoolExecutor(2 if worker else 4) as pool:
        for i,cid in enumerate(cats):
            subset=arr[arr[:,6]==cid]
            with contextlib.redirect_stdout(io.StringIO()):
                if len(subset):dt=gt.loadRes(subset)
                else:
                    dt=COCO()
                    dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]}
                    dt.createIndex()
                ev=COCOeval(gt,dt,'bbox')
                ev.params.imgIds=ids
                ev.params.catIds=[cid]
                ev.params.maxDets=[100]
                assert np.array_equal(ev.params.recThrs,rec)
                ev.evaluate()
                rows=[ev.evalImgs[j*N:(j+1)*N] for j in range(4)]
                jobs=[pool.submit(process,r) for r in rows]
                check=[ref(ev,rows,w) for w in weights[:2]]
                val=np.stack([j.result() for j in jobs],axis=1)
                diff=np.max(abs(np.stack(check)-val[:2]))
                assert diff<1e-10,(cid,diff)
                err=max(err,diff)
                result.append(val)
            if (i+1)%10==0:print(name,i+1,round(time.time()-t,1),'max official difference',err)
    cube=np.stack(result,axis=1)
    cube[cube<0]=np.nan
    metrics=np.column_stack([np.nanmean(cube[:,:,0,0],axis=1),*[np.nanmean(cube[:,:,k,:],axis=(1,2)) for k in range(4)]])
    np.save(dest/(name+'_scores.npy'),metrics)
    print(name,metrics[0])
    return metrics,err
metrics=['AP50','AP50_95','AP_small','AP_medium','AP_large']
results={}
quality={}
if worker:
    values,err=evaluate(worker)
    (dest/(worker+'_check.json')).write_text(json.dumps(err))
    sys.exit(0)
if parallel:
    jobs=[subprocess.Popen([sys.executable,'-u',__file__,name]+(['--smoke'] if smoke else [])) for name in names]
    codes=[job.wait() for job in jobs]
    if any(codes):raise RuntimeError(codes)
for name in names:
    if parallel:
        results[name]=np.load(dest/(name+'_scores.npy'))
        quality[name]=json.loads((dest/(name+'_check.json')).read_text())
    else:
        results[name],quality[name]=evaluate(name)
    assert np.isfinite(results[name]).all() and results[name].shape==(B+1,5)
summ=[]
draws={}
def summarize(contrast,metric,data):
    unit='percentage points' if metric!='micro_F1' else 'fraction'
    vals=data*(100 if unit=='percentage points' else 1)
    lo,hi=np.quantile(vals[1:],[.025,.975])
    summ.append(dict(contrast=contrast,metric=metric,unit=unit,observed=vals[0],lower=lo,upper=hi))
    draws[contrast+'_'+metric]=vals
for a,b in [('sfp','base'),('ae','base'),('sfp','ae')]:
    for j,m in enumerate(metrics):summarize(a+'-'+b,m,results[a][:,j]-results[b][:,j])
fs=[]
for key,j in [('sfp',1),('ae',4)]:
    tp,fp,fn=(weights.astype(float)@counts[:,j:j+3]).T
    f=2*tp/(2*tp+fp+fn)
    fs.append(f)
    summarize(key+'_vs_FP32','micro_F1',f)
summarize('sfp-ae','micro_F1',fs[0]-fs[1])
with (dest/'intervals.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summ[0]))
    writer.writeheader()
    writer.writerows(summ)
np.savez_compressed(dest/'paired_draws.npz',**draws)
(dest/'validation.json').write_text(json.dumps(dict(N=N,B=B,seed=seed,maximum_absolute_COCOeval_error=quality,
    metrics=metrics,observed={k:r[0].tolist() for k,r in results.items()},tp_fp_fn=counts[:,1:].sum(0).tolist(),
    weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest()),indent=2))
print('complete')
