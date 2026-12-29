# where does the remaining error come from: the choice or the elements?
import sys; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
from ideas import *; import data
E=torch.tensor(data.ELEMENT)>0
def shape(w): return (w-w.max()>-.25)  # contrast of shapes and background
for task,v in (('mixed','statistics'),('mixed','smooth_statistics'),('mixed','temperature_gumbel_statistics'),('both','pixel'),('both','smooth_pixel')):
  for s in range(5):
    f=RESULTS/f'{task}_{v}_{s}.pt'
    if not f.exists(): continue
    d=torch.load(f); n=make(v); n.load_state_dict(d['network']); n.eval(); n.progress(1.)
    x,y=batch(task,64,np.random.default_rng(10000)); w=white_side(task,64,np.random.default_rng(10000)).float()
    z=torch.zeros_like(w); ideal=(torch.cat([w,1-w,z],1),torch.cat([1-w,w,z],1))
    with torch.no_grad():
      e0=error(n(x),y).sqrt(); e1=error(n.run(x,ideal)[1],y).sqrt()
    # opening: first.erosion, second.dilation; closing: first.dilation, second.erosion
    miss=[int((shape(p)!=E).sum()) for p in (n.first.erosion,n.second.dilation,n.first.dilation,n.second.erosion)]
    print(task,v,s,f'error {e0:.4f}, with the ideal choice {e1:.4f}, wrong pixels of elements: opening {miss[:2]} closing {miss[2:]}')
