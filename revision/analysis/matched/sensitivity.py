"""Descriptive checks on file order, image-level rates and paired differences."""
from pathlib import Path
import csv,numpy as np
d=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((d/name).open()))
def save(name,rows):
    with (d/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def arr(rows,k):return np.array([float(r[k]) for r in rows])
vd=read('vd_images.csv')
prefix=np.array([r['image'].split('_')[0] for r in vd])
def agreement(idx,name):
    result=dict(slice=name,n=int(idx.sum()))
    for k in ['ae','s4','s6']:
        t,p,n=[arr(vd,k+'_'+col)[idx].sum() for col in ('tp','fp','fn')]
        result[k+'_F1_pct']=200*t/(2*t+p+n)
        result[k+'_mean_KiB']=arr(vd,k+'_bytes')[idx].mean()/1024
    for k in ['s4','s6']:
        result[k+'_gain_pp']=result[k+'_F1_pct']-result['ae_F1_pct']
    return result
order=np.arange(len(vd))
rows=[agreement(order<300,'first 300'),agreement(order>=300,'remaining'),agreement(order>=0,'all')]
omit=[agreement(prefix!=p,'omit '+p) for p in sorted(set(prefix))]
save('vd_sensitivity.csv',rows+omit)
print(rows)
for k in ['s4','s6']:
    v=arr(omit,k+'_gain_pp')
    print('omissions',len(v),k,v.min(),v.max())
coco=read('coco_images.csv')
order=np.arange(len(coco))
slices=[]
for label,idx in [('all',order>=0),('first 200',order<200),('systematic 500',order%10==0)]:
    r=dict(slice=label,n=int(idx.sum()))
    for k in ['ae','s4','s6']: r[k+'_mean_KiB']=arr(coco,k+'_bytes')[idx].mean()/1024
    slices.append(r)
save('coco_sensitivity.csv',slices)
print(slices)
