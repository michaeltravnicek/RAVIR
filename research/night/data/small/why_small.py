# Who gives a segment the right class more often: the average of its pixels (voting) or its single most certain pixel (dilation)?
# Validation pictures of folds 1 and 2, networks without spreading. Only a diagnosis.
import sys; sys.path[:0]=['research','.']
import numpy as np, scipy.ndimage as nd, finetune as f
from evaluation import label_segments
masks=np.load('research/cache/base.npz')['gt']
for net in ('local','unet'):
    rows=[]
    for seed in range(3):
        try: d=np.load(f'research/cache/small_{net}_{seed}.npz')
        except FileNotFoundError: continue
        for i,p in zip(d['index'],d['prob'].astype(np.float32)):
            g=masks[i]; s=label_segments(p.argmax(0)>0); both=(s>0)&(g>0); ids=np.unique(s[both])
            diff=p[1]-p[2]; right=np.where(g==1,1,-1)
            mean=nd.sum(diff,s,ids); hi=nd.maximum(diff,s,ids); lo=nd.minimum(diff,s,ids); one=np.where(hi>-lo,1,-1)
            look=np.zeros(s.max()+1); acc=[]
            for v in (np.sign(mean),one): look[ids]=v; acc.append((look[s][both]==right[both]).mean())
            pixel=(np.sign(diff)==right)[both].mean(); mixed=np.mean((hi>.3)&(lo<-.3))
            rows.append([pixel,*acc,mixed])
    print(net,len(rows),'pictures; right class: single pixels %.3f, average of the segment %.3f, most certain pixel %.3f; segments with certain pixels of both classes %.2f'%tuple(np.mean(rows,0)))
