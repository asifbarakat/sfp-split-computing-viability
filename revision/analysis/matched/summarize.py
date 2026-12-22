"""Tabulate matched sample sizes, paired differences and checks against archived subsets."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
d=Path(__file__).resolve().parent
root=d.parents[1]
cache=d/'cache'
def load(k):return json.loads((root/'pi5_results'/(k+'.json')).read_bytes())
def save(k,rows):
    with (d/(k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
old=load('b3_blind_visdrone')['finetuned_blind_test_dev']
ae=load('b3_streaming_ae')
y=load('e2e_coco_yolov8n')
names={'s6':'sfp_6bpc_zstd','s4':'sfp_4bpc_zstd','ae':'trained_ae'}
check=[]
def compare(k,actual,reference,digits):
    check.append(dict(key=k,current=float(actual),archive=reference,round_match=round(float(actual),digits)==round(float(reference),digits)))
wire=[]
op=[]
intervals=[]
pairs=[]
draws={}
def stat(dom,name,metric,x,unit):
    low,hi=np.percentile(x[1:],[2.5,97.5])
    intervals.append(dict(dataset=dom,path=name,metric=metric,unit=unit,estimate=x[0],low95=low,high95=hi))
    draws[dom+'_'+name+'_'+metric]=x
for dom,n in [('vd',1610),('coco',5000)]:
    records=[]
    for path in sorted(cache.glob(dom+'*.npz')):
        with np.load(path) as f:records.extend(json.loads(str(f['rows'])))
    assert len(records)==n
    files=[r['image'] for r in records]
    assert files==sorted(set(files))
    if dom=='coco':
        ids=sorted(x['file_name'] for x in json.loads((root/'datasets/coco/annotations/instances_val2017.json').read_bytes())['images'])
        assert files==ids
    save(dom+'_images',records)
    def col(k):return np.array([r[k] for r in records])
    rng=np.random.default_rng(20261222)
    weights=np.ones((2001,n),np.float64)
    for j in range(1,2001):weights[j]=np.bincount(rng.integers(n,size=n),minlength=n)
    def scores(key,count):
        tp,fp,fn=(weights[:,:count]@np.stack([col(key+'_'+q)[:count] for q in ['tp','fp','fn']],axis=1)).T
        f1=2*tp/(2*tp+fp+fn)
        fs=col(key+'_fidelity_sym')[:count].mean()
        op.append(dict(path=key,n=count,tp=int(tp[0]),fp=int(fp[0]),fn=int(fn[0]),precision=tp[0]/(tp[0]+fp[0]),recall=tp[0]/(tp[0]+fn[0]),F1=f1[0],Fsym=fs))
        return f1
    size={}
    f1={}
    for key,mode in names.items():
        x=col(key+'_bytes')/1024
        raw=col(key+'_uncoded_bytes')/1024
        assert (x>0).all() and (raw>0).all()
        size[key]=x
        wire.append(dict(dataset=dom,path=key,n=n,mean_KiB=x.mean(),sd_KiB=x.std(ddof=1),median_KiB=np.median(x),
                         p95_KiB=np.percentile(x,95),uncoded_mean_KiB=raw.mean(),mean_rate_Mbps_at_1fps=x.mean()*8192/1e6))
        if dom=='vd':
            sub=scores(key,300)
            f1[key]=scores(key,n)
            stat(dom,key,'micro_F1',f1[key]*100,'percent')
            if key=='ae':
                compare('AE_first300_F1_pct',sub[0]*100,ae['visdrone_domain_shift_no_retrain']['micro_f1_pct'],2)
            else:
                r=old['modes'][mode]
                compare(key+'_vd_F1',f1[key][0],r['operational_conf025']['micro_f1'],12)
                compare(key+'_vd_every5_KiB',x[::5].mean(),r['mean_wire_kib'],1)
        elif key=='ae':
            compare('ae_coco_first200_KiB',x[:200].mean(),ae['headline_full_5000_coco']['zstd3_wire_kib'],2)
        else:compare(key+'_coco_every10_KiB',x[::10].mean(),y['modes'][mode]['mean_wire_kib'],2)
    for key in ('s6','s4'):
        change=size[key]-size['ae']
        label=key+'-ae'
        pairs.append(dict(dataset=dom,path=label,n=n,mean_difference_KiB=change.mean(),relative_pct=100*change.mean()/size['ae'].mean(),
                     smaller=int(sum(change<0)),tied=int(sum(change==0)),larger=int(sum(change>0))))
        stat(dom,label,'payload',weights@change/n,'KiB')
        if dom=='vd':stat(dom,label,'micro_F1',100*(f1[key]-f1['ae']),'pp')
    del weights
    if dom=='vd':
        assert all(np.array_equal(col(k+'_tp')+col(k+'_fn'),col('ae_tp')+col('ae_fn')) for k in ['s4','s6'])
        assert op[-1]['tp']+op[-1]['fn']==44500
        if (d/'validation.json').exists():
            v=json.loads((d/'validation.json').read_text())
            assert v['B']==2000 and v['seed']==20261222 and max(v['max_COCOeval_error'].values())<1e-10
            ap={k:np.load(d/(k+'_scores.npy')) for k in ['base',*names]}
            for k in ['base','s6','s4']:
                ref=old['baseline_fp32'] if k=='base' else old['modes'][names[k]]['gt']
                for j,m in enumerate(['map50','map5095','ap_s','ap_m','ap_l']):compare(k+'_'+m,ap[k][0,j],ref[m],4)
            for a,b in [('s6','base'),('s4','base'),('ae','base'),('s6','ae'),('s4','ae')]:
                for j,m in enumerate(v['metrics']):stat(dom,a+'-'+b,m,100*(ap[a][:,j]-ap[b][:,j]),'pp')
            categories=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
            cat={k:np.load(d/(k+'_categories.npy'))[:,0] for k in ap}
            save('class_AP50',[dict(category=c,**{k:cat[k][i] for k in cat}) for i,c in enumerate(categories)])
save('wire',wire)
save('differences',pairs)
save('agreement',op)
save('intervals',intervals)
save('checks',check)
np.savez_compressed(d/'draws.npz',**draws)
print('checks',len(check),[r for r in check if not r['round_match']])
