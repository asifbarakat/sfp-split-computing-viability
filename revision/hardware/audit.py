from pathlib import Path
import json,tarfile,statistics as st,math,hashlib,csv,re
from statistics import mean, stdev
if not __debug__: raise SystemExit('Run without -O so validation assertions are enabled')
root=Path(__file__).resolve().parent
base=root.parent
data={f.stem:json.loads(f.read_bytes()) for f in (root/'checkpoints').glob('*.json')}
for f in [base/'pi5_results'/('b5_ubuntu_'+key+'.json') for key in ['single','multicam_fine']]+[base/'pi5_results_from_pi'/('b4_pi5_'+key+'.json') for key in ['energy_patch_stock','energy_patch_throttled','hil_tls_compare','blackout_netem_blackout']]:
 data[f.stem]=json.loads(f.read_bytes())
def old(name):
 folder=root/'earlier' if name=='b5_ubuntu_single' else base/('pi5_results' if name.startswith('b5') else 'pi5_results_from_pi')
 return json.loads((folder/(name+'.json')).read_bytes())
a=data['b5_ubuntu_single']; b=data['b5_ubuntu_multicam_fine']; A=old('b5_ubuntu_single'); B=old('b5_ubuntu_multicam')
tls=data['b4_pi5_hil_tls_compare']; blk=data['b4_pi5_blackout_netem_blackout']; prior=old('b4_pi5_blackout_synthetic_blackout')
def energy(profile):return old('b4_pi5_energy_'+profile),data['b4_pi5_energy_patch_'+profile]

out=base/"generated"/"hardware"
out.mkdir(exist_ok=True,parents=True)
def export(name,rows):
 with (out/(name+'.csv')).open("w",newline='',encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def eq(x,y,tol=.000011):
 assert abs(x-y)<=tol,(x,y,tol)
def pct(x,y):return (y/x-1)*100
def quant(xs,q=.95):
 return st.quantiles(xs,n=100,method='inclusive')[int(100*q)-1]
def dev(xs):return 100*max(abs(x/mean(xs)-1) for x in xs)
assert len([k for k in data if k.startswith(("b4_", "b5_"))])==6
assert a["topology"]==b["topology"]==A["topology"]==B["topology"]
assert a["os"]==b["os"]==A["os"]==B["os"]
idle=a['idle']['windows_w']; w=b['idle_pkg_w']
assert len(idle)==12 and min(idle)>0 and w==a['idle']['total_mean_pkg_w']
eq(stdev(idle)/mean(idle)*100,a['idle']['win_cv_pct'],.006)
assert a['idle']['win_cv_pct']<5
def check1(v):
 t=v['trials']; assert len(t)==3 and v['presoak']['soak_s']>=35
 js=[x['dyn_j_per_frame'] for x in t]
 for x in t:
  assert 30<=x['duration_s']<=60 and x['frames']>0 and x['dyn_j_per_frame']>0
  eq(x["total_j_per_frame"]-w*x["duration_s"]/x["frames"],x["dyn_j_per_frame"],.00006)
 eq(mean(js),v['mean_dyn_j_per_frame'])
 eq(stdev(js),v['sd_dyn_j_per_frame'])
 eq(dev(js),v['max_trial_dev_pct'],.0051)
 assert (dev(js)<=3)==v['pass_3pct_gate']
 return js
def session(key):
 rows=[]
 for i,energy_marks in enumerate(json.loads((root/(key+'.json')).read_bytes())):
  if i<6:rows.append(energy_marks[-3:])
  else:rows.extend([energy_marks[:3],energy_marks[-3:]])
 assert len(rows)==16
 return rows
one=session("single-20261220-145938"); two=session("single-20261220-162437")
single=[]
for k,v in a.items():
 if not isinstance(v,dict) or "trials" not in v:continue
 assert v==data['single.partial'][k] and v["pass_3pct_gate"]
 js=check1(v)
 if 'initial_attempt' in v:check1(v['initial_attempt'])
 i=len(single);u=A.get(k,{})
 for x,y in zip(js,two[i]):eq(x,y,.00006)
 single.append(dict(workload=k,old_ms=u.get('mean_lat_ms'),final_ms=v['mean_lat_ms'],final_p95_ms=v['p95_lat_ms'],old_J=u.get('mean_dyn_j_per_frame'),earlier_session_J=round(mean(one[i]),5),earlier_session_dev_pct=round(dev(one[i]),2),final_J=mean(js),final_sd=stdev(js),dev_pct=dev(js),soak_s=v["presoak"]["soak_s"],initial_dev_pct=v.get("initial_attempt",{}).get("max_trial_dev_pct"),change_vs_earlier_pct=pct(mean(one[i]),mean(js))))
assert len(single)==16
export("single",single)
rows=[];trials=[]
for r in b["rows"]:
 W=r["workers"]; K=r["K_cameras"]; m=r["mode"]
 ts=r['trials'];assert len(ts)==3 and ts==data[f"{r['profile']}-{m}-{K}.partial"]
 oldr=next((x for x in B['rows'] if (x['workers'],x['mode'],x['K_cameras'])==(W,m,K)),{})
 misses=[]; flags=[]
 for t in ts:
  n=t['submitted_frames']
  assert n==t['completed_frames']==30*K and t['queue_overflow_drops']==0 and t['presoak_s']>=35
  assert 30<=t["wall_s"]<=60 and t['duration_s']==30 and t['fps_per_cam']==1
  late=round(t['sla_500ms_drop_pct']*n/100);misses.append(late)
  eq(late/n*100,t['sla_500ms_drop_pct'],.0051)
  eq(t['pkg_total_j_per_frame']-w*t['wall_s']/n,t['dyn_j_per_frame'],.00006)
  req=n*(t['dnn_nms_mean_ms']+t['decode_dequant_mean_ms'])/1000/W
  flag=req>t["wall_s"]+.01
  if flag:flags.append(t['trial'])
  trials.append(dict(workers=W,mode=m,K=K,trial=t['trial'],submitted=n,completed=t['completed_frames'],overflow=t['queue_overflow_drops'],late_inferred=late,late_pct=t['sla_500ms_drop_pct'],p95_ms=t['server_total_p95_ms'],p99_ms=t['server_total_p99_ms'],queue_p95_ms=t['queue_delay_p95_ms'],service_ms=t['dnn_nms_mean_ms']+t['decode_dequant_mean_ms'],wall_s=t['wall_s'],min_service_wall_s=req,impossible_wall=flag,pkg_w=t['pkg_watts'],raw_dyn_J=t['dyn_j_per_frame'],raw_fps=t['achieved_fps']))
 for key in ["dyn_j_per_frame","server_total_p95_ms","queue_delay_p95_ms","pkg_watts","achieved_fps"]:
  eq(mean(t[key] for t in ts),r[key])
 eq(max(t['sla_500ms_drop_pct'] for t in ts),r["sla_500ms_drop_pct"])
 eq(stdev(t['dyn_j_per_frame'] for t in ts),r['sd_dyn_j_per_frame'])
 total=sum(t['submitted_frames'] for t in ts)
 rows.append(dict(W=W,mode=m,K=K,old_p95_ms=oldr.get("server_total_p95_ms"),old_late_pct=oldr.get("sla_500ms_drop_pct"),new_mean_p95_ms=r["server_total_p95_ms"],new_mean_queue_p95_ms=r["queue_delay_p95_ms"],worst_late_pct=r["sla_500ms_drop_pct"],frames=total,late_inferred=sum(misses),pooled_late_pct=100*sum(misses)/total,all_pass=not any(misses),server_dyn_J_if_pass=r["dyn_j_per_frame"] if not any(misses) else None,sd_J_if_pass=r["sd_dyn_j_per_frame"] if not any(misses) else None,energy_max_dev_pct=dev([x['dyn_j_per_frame'] for x in ts]),invalid_wall_trials=str(flags)))
assert len(trials)==30
export("fleet",rows);export("fleet-trials",trials)
pi=[]
for profile in ['stock','throttled']:
 u,v=energy(profile)
 eq(v["ae_pkt_kib"],a["yolov8n_learned_ae_d1_server"]["pkt_kib"],.02)
 for k,prior_key in [('sfp_6bpc_zstd_anchor','sfp_6bpc_zstd'),('learned_ae_d1_trained','learned_ae_d1'),('jpeg_q85','jpeg_q85')]:
  x=v[k];y=u.get(prior_key,{})
  ts=x["trials"];js=[t["dyn_j_per_frame"] for t in ts]
  assert len(ts)==3 and min(js)>0
  for t in ts:
   assert t['samples']>=100 and t['duration_s']>=30
   eq((t['mean_power_w']-v['idle_power_w'])*t['duration_s']/t['frames'],t['dyn_j_per_frame'],.00044)
  eq(mean(js),x["mean_dyn_j"],.000051)
  eq(stdev(js),x["sd_dyn_j"],.000051)
  pi.append(dict(profile=profile,method=k,old_ms=y.get("mean_ms"),new_ms=x["mean_ms"],old_J=y.get("mean_dyn_j"),new_J=x['mean_dyn_j'],sd_J=x['sd_dyn_j'],samples_min=min(t['samples'] for t in ts),idle_W=v['idle_power_w']))
export("pi",pi)
network=[]
ps=tls["paired_sessions"]; assert len(ps)==4 and [p["tls_first"] for p in ps]==[False,True,False,True]
hs=[p["tls13"]["tls_handshake_ms"] for p in ps]
eq(mean(hs),tls['summary']['tls_handshake_mean_ms'],.0051);eq(stdev(hs),tls['summary']['tls_handshake_sd_ms'],.0051)
for mode,r in tls["summary"]["paths"].items():
 diffs=[]
 for pair in ps:
  x,y=[pair[typ]['paths'][mode] for typ in ('plain','tls13')]
  assert x['bytes']==y['bytes']
  for z in (x,y):
   xs=z['samples_ms'];assert len(xs)==30 and min(xs)>0
   eq(mean(xs),z['e2e_mean_ms'],.0051);eq(quant(xs),z['e2e_p95_ms'],.0051)
  diffs.append(mean(y['samples_ms'])-mean(x['samples_ms']))
 eq(mean(diffs),r["incremental_tls_delta_mean_ms"],.013);eq(stdev(diffs),r["incremental_tls_delta_sd_ms"],.02)
 network.append(dict(method=mode,plain_ms=r['plain_e2e_mean_ms'],tls_ms=r['tls13_e2e_mean_ms'],delta_ms=mean(diffs),sd_delta=stdev(diffs),**{f'pair{i+1}_delta':d for i,d in enumerate(diffs)}))
export("tls",network)
loss=[]
for k in ['fifo_bufferbloat','lifo_fresh']:
 x=blk[k]; ages=x['age_samples_ms']; tx=x['tx_samples_ms']
 assert len(x["events"])==2 and all(e["dropped"]>0 and abs(e["actual_s"]-3)<.3 for e in x['events'])
 assert len(ages)==len(tx)==x['frames_delivered'] and sum(t>2000 for t in tx)>=2
 assert len(ages)+x['frames_dropped_stale']+x['frames_pending_at_end']==192
 eq(quant(ages),x['age_p95_ms'],.051);eq(mean(ages),x['age_mean_ms'],.051)
 eq(max(ages),x['age_max_ms'],.051)
 loss.append(dict(policy=k,prior_pause_p95=prior[k]['age_p95_ms'],delivered=len(ages),discarded=x['frames_dropped_stale'],pending=x['frames_pending_at_end'],p95_ms=quant(ages),mean_age_ms=mean(ages),max_age_ms=max(ages),mean_pre_send_ms=mean(ages)-mean(tx),mean_tx_ack_ms=mean(tx),tx_ack_p95_ms=quant(tx),stall_gt2s=sum(t>2000 for t in tx),delivered_by_500ms=sum(t<=500 for t in ages),last10_ms=mean(ages[-10:])))
export("blackout",loss)

# Check both PMIC series, including the stock JPEG anchor for the combined comparison.
pmic=[]
for profile in ['stock','throttled']:
 for session, measurements in zip(['original','patch'],energy(profile)):
  for key, series in measurements.items():
   if not isinstance(series,dict) or 'trials' not in series: continue
   js=[]
   for t in series['trials']:
    estimate=(t['mean_power_w']-measurements['idle_power_w'])*t['duration_s']/t['frames']
    # Allow rounding of the logged watt and duration fields.
    eq(estimate,t['dyn_j_per_frame'],.00044)
    js.append(t['dyn_j_per_frame'])
   assert len(js)==3
   eq(mean(js),series['mean_dyn_j'],.000051)
   eq(stdev(js),series['sd_dyn_j'],.00011)
   pmic.append(dict(profile=profile,session=session,method=key,J=mean(js),SD=stdev(js)))
assert len(pmic)==18
export('pmic',pmic)
stock,patch=energy('stock')
def delta(x,y):
 return (x/y-1)*100
comparisons=[]
for W,K in sorted({(row['W'],row['K']) for row in rows}):
 group={row['mode']:row for row in rows if row['W']==W and row['K']==K and row['all_pass'] and row['invalid_wall_trials']=='[]'}
 if len(group)!=2:continue
 j=group['full_jpeg']
 s=group['sfp_6bpc_zstd']
 J=j['server_dyn_J_if_pass']
 S=s['server_dyn_J_if_pass']
 jpeg=J+stock['jpeg_q75']['mean_dyn_j']
 sfp=S+stock['sfp_6bpc_zstd']['mean_dyn_j']
 alt=S+patch['sfp_6bpc_zstd_anchor']['mean_dyn_j']
 comparisons.append(dict(workers=W,cameras=K,p95_pct=delta(s['new_mean_p95_ms'],j['new_mean_p95_ms']),
     server_J_pct=delta(S,J),combined_JPEG=jpeg,combined_SFP=sfp,combined_pct=delta(sfp,jpeg),
     combined_SFP_patch=alt,combined_patch_pct=delta(alt,jpeg)))
export('matched_energy',comparisons)
print('Verified',len(trials),'fleet trials,',len(single),'single-stream workloads,',3*len(pmic),'PMIC trials,',len(network),'TLS paths and',len(loss),'blackout policies.')
for c in comparisons:
 print('W={workers} K={cameras} SFP vs JPEG   p95 {p95_pct:+.1f}%   server J/frame {server_J_pct:+.1f}%   combined {combined_pct:+.1f}%   patch {combined_patch_pct:+.1f}%'.format(**c))
for t in trials:
 if t['impossible_wall']:
  print('Flagged wall time   W={workers} K={K} trial {trial}   exclude energy and throughput'.format(**t))
