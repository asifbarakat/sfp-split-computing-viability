"""Run from revision/. Reads archived measurements only."""
import csv, math, re, hashlib, statistics as st
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent/'generated'/'analysis'
out.mkdir(parents=True,exist_ok=True)
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
import json,glob,pathlib,tarfile
def log(k):return json.load(open('pi5_results/'+k+'.json'))
a=log('audit_v2_results'); y=log('e2e_coco_yolov8n'); c=log('b3_unified_codecs'); s=y['modes']['sfp_6bpc_zstd']

def archive(os,name):
 return json.loads((Path('pi5_results' if os=='ubuntu' else 'pi5_results_from_pi')/(name+'.json')).read_bytes())
wire={row['path']:row['mean_KiB'] for row in log('b3_matched')['wire'] if row['dataset']=='coco'}
b=archive('ubuntu','b5_ubuntu_multicam_fine')
e=json.load(open('pi5_results_from_pi/b4_pi5_energy_stock.json'))
ep=archive('pi','b4_pi5_energy_patch_stock')
ae=log('b3_streaming_ae')['headline_full_5000_coco']
inputs=list(Path('pi5_results').glob('e2e_coco_*.json'))+[Path('pi5_results/'+n+'.json') for n in ('audit_v2_results','b3_unified_codecs','b3_streaming_ae','b5_ubuntu_multicam')]+[Path('pi5_results_from_pi/b4_pi5_energy_stock.json')]+[Path('pi5_results/b5_ubuntu_multicam_fine.json'),Path('pi5_results_from_pi/b4_pi5_energy_patch_stock.json'),Path('pi5_results/b3_matched.json'),Path('hardware/replay_kib.json')]
save('inputs',[dict(path=f.as_posix(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(inputs)])
# Screen using the original audit's frozen univariate coefficients and training-only OLS.
train,test=([r for r in a['backbones'] if r['split']==k] for k in ('train_93','blind_ood_50'))
assert (len(train),len(test))==(93,50)
assert not {r['super_family'] for r in train}&{r['super_family'] for r in test}
def col(k,rows=test):return np.array([r[k] for r in rows])
def X(rows):return np.column_stack((np.ones(len(rows)),np.log10(col('c8',rows)),np.log10(col('gamma_32_8',rows))))
actual=col('payload_kb_640')
assert np.allclose(actual,(6400*col('c8')+1600*col('c16')+400*col('c32'))/1024)
pred={}
for key,k in [('params_M','params_M'),('stride8_c8','c8')]:
    coef=a['orig_93_cv'][key]['insample']
    pred[key]=10**(coef['intercept']+coef['slope']*np.log10(col(k)))
beta=np.linalg.lstsq(X(train),np.log10(col('payload_kb_640',train)),rcond=None)[0]
pred['stride8_c8_plus_gamma']=10**(X(test)@beta)
save('heldout_predictions',[dict(model=r['model'],family=r['super_family'],actual_KiB=actual[i],**{k:v[i] for k,v in pred.items()}) for i,r in enumerate(test)])
def ratio(x,y):return float(x/y) if y else None
screen=[]
for budget in [256,512,768,1024,1536,2048]:
    truth=actual<=budget
    for key,v in pred.items():
        pos=v<=budget
        tp,fp,tn,fn=[int(mask.sum()) for mask in (truth&pos,~truth&pos,~truth&~pos,truth&~pos)]
        acc=(tp+tn)/50
        if budget==1024:
            ref=a['blind_ood_50'][key]
            assert acc==ref['budget_1mb_acc'] and round(2*tp/(2*tp+fp+fn),4)==ref['budget_1mb_f1']
            assert round(1-np.sum(np.log10(actual/v)**2)/np.sum((np.log10(actual)-np.log10(actual).mean())**2),4)==ref['r2_log10']
        def names(mask):return '|'.join(col('model')[mask])
        screen.append(dict(KiB=budget,feature=key,TP=tp,FP=fp,TN=tn,FN=fn,accuracy=acc,
            balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if (tp+fn)*(tn+fp) else None,
            precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),F1=ratio(2*tp,2*tp+fp+fn),
            FPR=ratio(fp,fp+tn),unsafe_share_admitted=ratio(fp,tp+fp),
            false_feasible=names(~truth&pos),false_reject=names(truth&~pos)))
save('screen',screen)
# Queueing
J,S='JPEG75','SFP'
modes={'full_jpeg':J,'sfp_6bpc_zstd':S}
def queue(t,fine):
    w,k,n,d=t['workers'],t['K_cameras'],t['submitted_frames'],t['completed_frames']
    service=t['decode_dequant_mean_ms']+t['dnn_nms_mean_ms']
    budget=w*1000/(k*t['fps_per_cam'])
    rho=service/budget
    misses=t['sla_500ms_drop_pct']
    bad=d*(service-.01)/w/1000>t['wall_s']+.0005
    if fine:
        assert n==d and t['queue_overflow_drops']==0 and t['presoak_s']>=35 and t['duration_s']==30
        assert round(100*round(n*misses/100)/n,2)==misses
    return dict(W=w,mode=modes[t['mode']],K=k,trial=t.get('trial',1),submitted=n,completed=d,
        overflow=t['queue_overflow_drops'],service_ms=service,budget_ms=budget,rho=rho,queue95_ms=t['queue_delay_p95_ms'],
        server95_ms=t['server_total_p95_ms'],miss_pct=misses,late_inferred=round(n*misses/100) if fine else None,
        zero_misses=misses==0,consistent=(rho<=1)==(misses==0),short_timer=bad,
        overcount=d+t['queue_overflow_drops']>n,server_J=t.get('dyn_j_per_frame') if fine and not bad and not misses else None)
old=[queue(t,False) for t in log('b5_ubuntu_multicam')['rows']]
save('legacy_diagnostic',old)
trials=[]
cells=[]
for row in b['rows']:
    group=[queue(t,True) for t in row['trials']]
    trials+=group
    assert len(group)==3 and row['fps_per_cam']==1
    head=group[0]
    def avg(k):return st.mean(t[k] for t in group)
    good=all(t['zero_misses'] and not t['short_timer'] for t in group)
    cells.append(dict(W=head['W'],mode=head['mode'],K=head['K'],passed=good,
        **{k:avg(k) for k in ('budget_ms','service_ms','rho','queue95_ms','server95_ms')},
        late=sum(t['late_inferred'] for t in group),submitted=sum(t['submitted'] for t in group),
        worst_pct=max(t['miss_pct'] for t in group),server_J=avg('server_J') if good else None,
        sd_server_J=st.stdev(t['server_J'] for t in group) if good else None))
save('trials',trials)
save('cells',cells)
assert len(trials)==30 and sum(t['submitted'] for t in trials)==32580
print('legacy exceptions',[(r['W'],r['mode'],r['K'],r['rho'],r['miss_pct']) for r in old if not r['consistent']])

# Detection agreement and category sensitivity
def agreement(op):
    n=op['n_images']
    assert n==5000
    h=op['high_fidelity_sym_ge90_frac']
    assert abs(h*n-round(h*n))<1e-6
    z=1.96
    center=(h+z*z/(2*n))/(1+z*z/n)
    radius=z*math.sqrt(h*(1-h)/n+z*z/(4*n*n))/(1+z*z/n)
    fs=op['fidelity_sym']
    half=z*fs['sd']/math.sqrt(n)
    f1=2*op['total_tp']/(op['total_base_dets']+op['total_comp_dets'])
    assert abs(f1-op['micro_f1'])<1e-6
    return dict(micro_F1=f1,sym_mean=fs['mean'],mean_low=fs['mean']-half,mean_high=fs['mean']+half,
        high_count=round(h*n),high_frac=h,wilson_low=center-radius,wilson_high=center+radius)
scores=[]
classes=[]
for f in sorted(Path('pi5_results').glob('e2e_coco_*.json')):
    det=json.loads(f.read_bytes())
    key=det['detector_key']
    base=det['baseline_all_80_classes']
    assert len(base)==80
    for name,m in det['modes'].items():
        if key=='yolov8n' and name in ('sfp_6bpc_zstd','sfp_4bpc_zstd'):
            m['mean_wire_kib']=wire['s6' if name=='sfp_6bpc_zstd' else 's4']
        sc=dict(detector=key,mode=name,KiB=m['mean_wire_kib'],**agreement(m['operational_conf025']))
        for metric in ['map50','map5095','ap_s','ap_m','ap_l']:
            sc[metric+'_delta_pp']=round(100*m['delta_'+metric],5)
        for metric in ['map50','map5095']:
            ds={cl:round(100*(m['all_80_classes'][cl][metric]-base[cl][metric]),5) for cl in base}
            assert abs(st.mean(ds.values())-sc[metric+'_delta_pp'])<.021
            sc.update({metric+'_'+k:v for k,v in dict(worst=min(ds,key=ds.get),min_pp=min(ds.values()),
                best=max(ds,key=ds.get),max_pp=max(ds.values()),median_pp=st.median(ds.values()),
                down=sum(d<0 for d in ds.values()),up=sum(d>0 for d in ds.values()),
                abs_ge1pp=sum(abs(d)>=1 for d in ds.values()),
                omit_one_min_pp=(sum(ds.values())-max(ds.values()))/79,
                omit_one_max_pp=(sum(ds.values())-min(ds.values()))/79).items()})
            for cl,diff in ds.items():
                classes.append(dict(detector=key,mode=name,metric=metric,category=cl,delta_pp=diff))
        scores.append(sc)
save('accuracy',scores)
save('categories',classes)
main=[r for r in scores if r['mode']=='sfp_6bpc_zstd']
assert len(main)==10
save('accuracy_6bpc',main)
# Decision filters. Replay payloads read from actual console output.
replay={modes[k]:v for k,v in json.loads(Path('hardware/replay_kib.json').read_bytes()).items()}
baseline=y['baseline_fp32']
assert c['baseline_full_gt']==baseline and ae['baseline_gt']['map50']==baseline['map50']
options={}
def option(key,energy,size,gt,op,session):
    options[key]=dict(mode=key,edge_session=session,edge_J=energy['mean_dyn_j'],sd_edge_J=energy['sd_dyn_j'],
        mean_KiB=size,replay_KiB=replay.get(key),map50=gt['map50'],map5095=gt['map5095'],
        AP50_loss_pp=round(100*(baseline['map50']-gt['map50']),4),micro_F1=None if op is None else op['micro_f1'])
option('FullEdge',e['full_yolov8n'],None,baseline,None,'stock')
option(S,e['sfp_6bpc_zstd'],wire['s6'],s['coco_gt'],s['operational_conf025'],'stock')
for key,session in [('jpeg_q75',e),('jpeg_q85',ep)]:
    j=c['full_jpeg_master'][key]
    option('JPEG'+key[-2:],session[key],j['mean_kib'],j['coco_gt'],j['operational_conf025'],'stock' if session==e else 'patch')
option('AE',ep['learned_ae_d1_trained'],wire['ae'],ae['ae_gt'],ae['operational_conf025'],'patch')
save('options',list(options.values()))
save('codec_agreement',[dict(mode=k,**agreement(m['operational_conf025'])) for k,m in [(S,s),('AE',ae),*c['full_jpeg_master'].items()]])
def rate(k,size):return k*size*8192/1e6
grid=[]
points=[]
for r in cells:
    o=options[r['mode']]
    pt=dict(W=r['W'],K=r['K'],mode=r['mode'],passed=r['passed'],min_Mbps_mean=rate(r['K'],o['mean_KiB']),
        min_Mbps_replay=rate(r['K'],o['replay_KiB']),edge_J=o['edge_J'],loss_pp=o['AP50_loss_pp'],
        combined_dynamic_J=r['server_J']+o['edge_J'] if r['passed'] else None)
    points.append(pt)
    for link in [10,25,50,75,100,125,150,200]:
        for edge in [.1,.55,1.0]:
            for loss in [.1,1,1.5]:
                ok=r['passed'] and o['edge_J']<=edge and o['AP50_loss_pp']<=loss
                grid.append(dict(**pt,link_Mbps=link,max_edge_J=edge,max_loss_pp=loss,
                    survives_mean=ok and pt['min_Mbps_mean']<=link,survives_replay=ok and pt['min_Mbps_replay']<=link))
save('thresholds',points)
save('decision_grid',grid)
print(len(scores),len(classes),len(grid))

# Sensitivity to the separate Pi anchor and to individual held-out families.
sensitivity=[]
for r in points:
    if r['passed'] and r['mode']==S:
        for session,energy in [('stock',e['sfp_6bpc_zstd']),('patch',ep['sfp_6bpc_zstd_anchor'])]:
            combined=r['combined_dynamic_J']-r['edge_J']+energy['mean_dyn_j']
            other=next((p for p in points if p['W']==r['W'] and p['K']==r['K'] and p['mode']==J),None)
            sensitivity.append(dict(W=r['W'],K=r['K'],session=session,edge_J=energy['mean_dyn_j'],
                sd_edge_J=energy['sd_dyn_j'],combined_J=combined,
                vs_stock_JPEG_percent=100*(combined/other['combined_dynamic_J']-1) if other else None))
save('energy_sensitivity',sensitivity)
families=col('super_family')
robust=[]
for fam in sorted(set(families)):
    keep=families!=fam
    for key,v in pred.items():
        mismatch=np.array([(actual<=m)!=(v<=m) for m in sorted(set(x['KiB'] for x in screen))])
        robust.append(dict(omitted=fam,feature=key,errors=int(mismatch[:,keep].sum()),decisions=int(keep.sum()*6),
            rate=mismatch[:,keep].mean()))
save('omit_family',robust)
assert len(robust)==66
# Illustrative plots, points only.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,(ax,ax2)=plt.subplots(1,2,figsize=(13,5.7),layout='constrained',width_ratios=[1.15,1])
colors={J:'#ab481f',S:'#006976'}
labels=[]
for i,r in enumerate(cells):
    w,k,m=r['W'],r['K'],r['mode']
    labels.append(f'W{w}   {m}   {k}')
    color=colors[m]
    for j,t in enumerate(trials[3*i:3*i+3]):
        ax.scatter(t['rho'],i+(j-1)*.16,c=color,s=32,marker='o' if r['passed'] else 'x')
    ax2.scatter(r['queue95_ms'],i,color=color,marker='o' if r['passed'] else 'x',s=42)
    ax2.text(r['queue95_ms']*1.21,i,f"{r['queue95_ms']:,.1f}",va='center',color=color)
for x in ax,ax2:
    x.set_yticks(range(len(labels)),labels if x==ax else ['']*len(labels))
    x.set_ylim(len(labels)-.4,-.7)
    x.tick_params(axis='y',length=0)
    x.grid(axis='y',color='#e3e9ef')
    x.set_axisbelow(True)
ax.axvline(1,color='#35445a',ls='--',lw=1)
ax.set_xlabel('Offered worker demand / worker budget')
ax.set_title('Three windows per load',loc='left')
ax2.set_xscale('log')
ax2.set_xlim(.35,18000)
ax2.set_xlabel('Queue delay in ms   •   log scale')
ax2.set_title('Mean of three queue p95 values',loc='left')
ax.legend(handles=[Line2D([],[],marker=mark,color='#35445a',ls='',label=label) for mark,label in [('o','Zero misses'),('x','Missed deadlines')]],loc='upper left',frameon=False)
fig.suptitle('Worker demand and deadline misses   /   Ubuntu replay at 1 fps per camera',fontweight='bold')
fig.savefig(out/'queue.png',dpi=160)
plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
passing=[r for r in points if r['passed']]
ax.set_yticks(range(len(passing)),[f"W{r['W']}   {r['mode']}   K={r['K']}" for r in passing])
for i,r in enumerate(passing):
    lo,hi=r['min_Mbps_mean'],r['min_Mbps_replay']
    color=colors[r['mode']]
    ax.plot([lo,hi],[i,i],color=color,lw=2)
    ax.scatter([lo,hi],[i,i],c=['white',color],edgecolors=color,zorder=3,s=60)
    ax.text(hi+3,i,f'{lo:.1f} / {hi:.1f}',va='center',color=color)
ax.set_xlim(0,178)
ax.set_ylim(len(passing)-.4,-.6)
ax.grid(axis='x',color='#e3e9ef')
ax.set_axisbelow(True)
ax.set_xlabel('Payload only, Mbps at 1 fps per camera   •   open = COCO mean, filled = replay frame')
ax.set_title('Shared link demand at measured zero-miss loads',loc='left',fontweight='bold')
fig.savefig(out/'link.png',dpi=160)
