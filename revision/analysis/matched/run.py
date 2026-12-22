"""Matched YOLOv8n payload and transfer evaluation. No paper or original log writes."""
import sys, time, json, hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
import numpy as np, cv2, torch
import eval_multi_arch_e2e as ev
import b3_blind_visdrone as vd
from sfp_autoencoder import load_trained_ae_codecs
from importlib.metadata import version
ec=ev.ec
cache=out/'cache'
cache.mkdir(exist_ok=True)
paths=[root/'yolov8n.pt',root/'weights/visdrone_yolov8n.pt',ev.COCO_VAL_ANN,*[root/(n+'.py') for n in ('eval_core','eval_multi_arch_e2e','sfp_autoencoder','b3_blind_visdrone')],*sorted((root/'weights/ae_v3').glob('ae_task_d1_r05*.pt')),Path(__file__)]
meta={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
meta.update(device=torch.cuda.get_device_name(),versions={k:version(k) for k in ['torch','numpy','opencv-python','pycocotools','scipy','ultralytics','zstandard']})
stamp=cache/'sources.json'
if stamp.exists():assert json.loads(stamp.read_text())==meta
stamp.write_text(json.dumps(meta,indent=2))
ae,stats=load_trained_ae_codecs(root,depth=1,ratio=.5,objective='task',device='cuda')
start=time.time()
@torch.no_grad()
def run(domain):
    aerial=domain=='vd'
    if aerial:
        files=sorted((vd.VD_TEST_DIR/'images').glob('*.jpg'))
        assert len(files)==1610
    else:
        _,imgs,_=ev._load_coco_index()
        files=[ev.COCO_VAL_DIR/x['file_name'] for x in imgs]
        assert len(files)==5000
    net=ev.YOLO(str(paths[int(aerial)])).model.cuda().eval()
    net.fuse()
    info=ec.discover_ultralytics_split(net)
    print(domain,info['split_layers'])
    for first in range(0,len(files),100):
        path=cache/f'{domain}{first:04}.npz'
        if path.exists():continue
        rows=[]
        pred={k:[] for k in ['base','s6','s4','ae']}
        for ix,p in enumerate(files[first:first+100],first):
            im=cv2.imread(str(p))
            assert im is not None
            lb,m=ec.letterbox_image(im,new_shape=640,stride=32,auto=True)
            bb=ec.run_ultralytics_backbone(net,ec.bgr_to_model_tensor(lb,device='cuda'),info)
            assert set(bb)==set(ae)
            row=dict(image=p.name)
            def detect(key,x):
                box,conf,cls=ec.run_ultralytics_neckhead(net,x,info,conf=.001,iou=.7,max_det=500,orig_shape=im.shape[:2],lb_shape=lb.shape[:2],pad_hw=(m['pad_h'],m['pad_w']))
                vd._append_preds(pred[key],ix+1,box,conf,cls+1)
                return ev._slice_op(box,conf,cls+1,.25)
            if aerial:base=detect('base',bb)
            for key,bits in [('s6',6),('s4',4),('ae',8)]:
                pc=key!='ae'
                x=bb if pc else {l:ae[l].encode((v-stats[l][0])/stats[l][1]) for l,v in bb.items()}
                enc={l:ec.compress_sfp_tensor(t,tau=.05 if pc else 0.,bits=bits,per_channel=pc) for l,t in x.items()}
                for codec in ['none','zstd']:
                    pkt,bd=ec.serialize_sfp_packet(enc,m['orig_h'],m['orig_w'],m['pad_h'],m['pad_w'],bits=bits,per_channel=pc,codec=codec,bitpack=pc and codec=='none',zstd_level=3)
                    assert len(pkt)==bd['total_bytes']
                    row[key+('_bytes' if codec=='zstd' else '_uncoded_bytes')]=len(pkt)
                if aerial or ix%100==0:
                    rx=ec.deserialize_sfp_packet(pkt,device='cuda')['tensors']
                    if ix%100==0:
                        for l in rx:torch.testing.assert_close(rx[l],enc[l]['deq'],rtol=0,atol=0)
                if aerial:
                    rec=rx if pc else {l:ae[l].decode(v)*stats[l][1]+stats[l][0] for l,v in rx.items()}
                    r=ec.compute_detection_metrics(base,detect(key,rec),iou_thr=.5,mode='hungarian')
                    for k in ['tp','fp','fn','fidelity_sym','fidelity']:row[key+'_'+k]=float(r[k])
            rows.append(row)
        tmp=cache/'pending.npz'
        np.savez(tmp,rows=json.dumps(rows),**({k:ev._stack_chunks(v) for k,v in pred.items()} if aerial else {}))
        tmp.replace(path)
        print(domain,first+len(rows),round(time.time()-start,1))
for domain in ['vd','coco']:run(domain)
