from pathlib import Path
import sys,json,time,hashlib
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
import eval_multi_arch_e2e as ev
from sfp_autoencoder import load_trained_ae_codecs
import torch,cv2,numpy as np
ec=ev.ec
cache=out/'cache'
cache.mkdir(exist_ok=True)
paths=[root/'yolov8n.pt',ev.COCO_VAL_ANN,root/'eval_core.py',root/'eval_multi_arch_e2e.py',root/'sfp_autoencoder.py',*sorted((root/'weights/ae_v3').glob('ae_task_d1_r05*.pt')),Path(__file__)]
meta={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
meta.update(torch=torch.__version__,device=torch.cuda.get_device_name())
stamp=cache/'sources.json'
if stamp.exists(): assert json.loads(stamp.read_text())==meta
stamp.write_text(json.dumps(meta,indent=2))
gt,imgs,cats=ev._load_coco_index()
assert len(imgs)==5000
cats=np.array(cats)
net=ev.YOLO(str(root/'yolov8n.pt')).model.cuda().eval()
net.fuse()
info=ec.discover_ultralytics_split(net)
ae,stats=load_trained_ae_codecs(root,depth=1,ratio=.5,objective='task',device='cuda')
print(info['split_layers'],list(ae))
start=time.time()
with torch.no_grad():
 for first in range(0,len(imgs),100):
    path=cache/f'block{first:04}.npz'
    if path.exists(): continue
    pred={k:[] for k in ['base','sfp','ae']}
    rows=[]
    for im in imgs[first:first+100]:
        iid=im['id']
        bgr=cv2.imread(str(ev.COCO_VAL_DIR/im['file_name']))
        assert bgr is not None
        lb,m=ec.letterbox_image(bgr,new_shape=640,stride=32,auto=True)
        bb=ec.run_ultralytics_backbone(net,ec.bgr_to_model_tensor(lb,device='cuda'),info)
        assert set(bb)==set(ae)
        sfp={l:ec.compress_sfp_tensor(v,tau=.05,bits=6,per_channel=True)['deq'] for l,v in bb.items()}
        rec={}
        for l,v in bb.items():
            mu,sd=stats[l]
            z=ae[l].encode((v-mu)/sd)
            rec[l]=ae[l].decode(ec.compress_sfp_tensor(z,tau=0.,bits=8,per_channel=False)['deq'])*sd+mu
        row=[iid]
        for name,tensors in [('base',bb),('sfp',sfp),('ae',rec)]:
            boxes,scores,cls=ec.run_ultralytics_neckhead(net,tensors,info,conf=.001,iou=.7,max_det=300,orig_shape=(m['orig_h'],m['orig_w']),lb_shape=(m['lb_h'],m['lb_w']),pad_hw=(m['pad_h'],m['pad_w']))
            cid=cats[cls] if len(cls) else cls
            ev._append_coco_preds(pred[name],iid,boxes,scores,cid)
            op=ev._slice_op(boxes,scores,cid,.25)
            if name=='base': base=op
            else:
                match=ec.compute_detection_metrics(base,op,iou_thr=.5,mode='hungarian')
                row.extend(match[k] for k in ['tp','fp','fn'])
        rows.append(row)
    tmp=cache/'pending.npz'
    np.savez(tmp,counts=np.array(rows),**{k:ev._stack_chunks(v) for k,v in pred.items()})
    tmp.replace(path)
    print(first+100,round(time.time()-start,1))
