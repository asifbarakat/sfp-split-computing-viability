from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((d/name).open()))
v=json.loads((d/'validation.json').read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','axes.titleweight':'bold'})
fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.5),layout='constrained')
colors=['#536176','#bc582c','#06827a','#225390']
names=['FP32','Trained AE','SFP 4-bit','SFP 6-bit']
p=['base','ae','s4','s6']
for i,k in enumerate(p):
    score=v['observed'][k][0]*100
    a.barh(i,score,color=colors[i],height=.53)
    a.text(score+.38,i,f'{score:.2f}',va='center',fontsize=10)
a.set_yticks(range(4),names)
a.set_xlim(0,27)
a.set_ylim(3.65,-.65)
a.set_xlabel('AP50 against ground truth (points)')
a.set_title('VisDrone test-dev   /   1,610 images')
c=read('coco_images.csv')
for i,k in enumerate(p[1:]):
    x=np.array([int(r[k+'_bytes'])/1024 for r in c])
    col=colors[i+1]
    lo,med,hi=np.percentile(x,[5,50,95])
    b.hlines(i,lo,hi,lw=4,color=col,alpha=.42)
    b.scatter(x.mean(),i,s=62,c=col,zorder=5)
    b.text(x.mean(),i-.17,f'{x.mean():.1f}',ha='center',va='bottom',color=col,fontweight='bold')
b.set_yticks(range(3),names[1:])
b.set_ylim(2.57,-.68)
b.set_title('COCO val2017   /   5,000 images')
b.set_xlabel('Serialized KiB per image   •   mean and 5th–95th percentiles')
for ax in [a,b]:
    ax.grid(axis='x',color='#e0e4e8')
    ax.tick_params(axis='y',length=0)
    ax.set_axisbelow(True)
fig.savefig(d/'matched.png',dpi=160)
