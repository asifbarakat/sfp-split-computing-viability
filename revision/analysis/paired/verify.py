"""Reconcile the new paired sample with archived point estimates and test resampling invariants."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from importlib.metadata import version
out=Path(__file__).resolve().parent
audit=json.loads((out/'audit.json').read_text())
validation=json.loads((out/'validation.json').read_text())
assert validation['N']==5000 and validation['B']==2000
raw=validation['observed']
checks={}
for j,metric in enumerate(['AP50','AP5095']):
    checks[metric]=[round(raw[k][j],4) for k in ['base','sfp','ae']]
    checks[metric+'_matches_archive']=checks[metric]==audit['archived_'+metric]
checks['operational_counts_match']=audit['archived_counts']==validation['tp_fp_fn']
assert max(validation['maximum_absolute_COCOeval_error'].values())<1e-10
draws=np.load(out/'paired_draws.npz')
assert len(draws.files)==18
for k in validation['metrics']:
    assert np.allclose(draws['sfp-base_'+k]-draws['ae-base_'+k],draws['sfp-ae_'+k],atol=1e-12,rtol=0.)
assert np.allclose(draws['sfp_vs_FP32_micro_F1']-draws['ae_vs_FP32_micro_F1'],draws['sfp-ae_micro_F1'])
counts=np.concatenate([np.load(p)['counts'] for p in sorted((out/'cache').glob('block*.npz'))])
assert counts.shape==(5000,7) and len(set(counts[:,0]))==5000
assert np.all(counts[:,1]+counts[:,3]==counts[:,4]+counts[:,6])
np.savetxt(out/'image_counts.csv',counts,fmt='%d',delimiter=',',header='image_id,sfp_tp,sfp_fp,sfp_fn,ae_tp,ae_fp,ae_fn',comments='')
for j,key in [(1,'sfp'),(4,'ae')]:
    tp,fp,fn=counts[:,j:j+3].sum(0)
    assert abs(draws[key+'_vs_FP32_micro_F1'][0]-2*tp/(2*tp+fp+fn))<1e-12
with (out/'sensitivity.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['metric','first1000_low','first1000_high','second1000_low','second1000_high'])
    for key in draws.files:
        x=draws[key]
        assert x.shape==(2001,) and np.isfinite(x).all()
        writer.writerow([key,*np.quantile(x[1:1001],[.025,.975]),*np.quantile(x[1001:],[.025,.975])])
checks['versions']={k:version(k) for k in ['torch','ultralytics','pycocotools','numpy','scipy','opencv-python','matplotlib']}
checks['prediction_blocks_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out/'cache').glob('block*.npz'))}
(out/'checks.json').write_text(json.dumps(checks,indent=2))
print({k:v for k,v in checks.items() if k!='prediction_blocks_sha256'})
