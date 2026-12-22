"""Paired 10-class VisDrone bootstrap, adapted from ../paired/bootstrap.py. Run after run.py vd stage."""
import sys,time,ctypes as ct,io,contextlib,json,csv,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
out=Path(__file__).resolve().parent
root=out.parents[1]
cache=out/'cache'
sys.path.insert(0,str(root))
import b3_blind_visdrone as vd
smoke=False
names=['base','s6','s4','ae']
worker=next((n for n in names if n in sys.argv),None)
parallel='--parallel' in sys.argv
dest=out
N=1610
B=2000
seed=20261222
paths=[cache/f'vd{i:04}.npz' for i in range(0,N,100)]
gt,images=vd.build_visdrone_coco_gt(vd.VD_TEST_DIR,shared_only=False)
ids=[im['id'] for im in images]
assert ids==list(range(1,N+1)) and len(gt.dataset['annotations'])==75102
cats=sorted(gt.getCatIds())
assert len(cats)==10
index={iid:i for i,iid in enumerate(ids)}
def load(key):
    chunks=[]
    for p in paths:
        with np.load(p) as file: chunks.append(file[key])
    return np.concatenate(chunks)
records=[]
for path in paths:
    with np.load(path) as data:records.extend(json.loads(str(data['rows'])))
assert [r['image'] for r in records]==[x['file_name'] for x in images]
rng=np.random.default_rng(seed)
weights=np.ones((B+1,N),np.uint8)
for i in range(1,B+1):
    w=np.bincount(rng.integers(N,size=N),minlength=N)
    assert w.max()<256
    weights[i]=w
score=ct.CDLL(str(out.parent/'paired/weighted.dll')).score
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
    np.save(dest/(name+'_categories.npy'),cube[0,:,:,0])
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

validation=dict(B=B,N=N,seed=seed,max_COCOeval_error=quality,metrics=metrics,observed={k:r[0].tolist() for k,r in results.items()})
(dest/'validation.json').write_text(json.dumps(validation,indent=2))
print('complete')
