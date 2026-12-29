import sys; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
import importlib.util,numpy as np,torch,cv2
import data; from ideas import *
sp=importlib.util.spec_from_file_location('old','/tmp/claude-1000/s/907821225147/scratchpad/mi/ideas/data_before.py'); old=importlib.util.module_from_spec(sp); sp.loader.exec_module(old)
for t in ('opening','closing','cnn','mixed'):
    a=batch(t,40,np.random.default_rng(3)); b=old.batch(t,40,np.random.default_rng(3)); print(t,'same data',all(torch.equal(p,q) for p,q in zip(a,b)))
# representability
E=torch.where(torch.tensor(data.ELEMENT)>0,0.,-9.)
for smooth in (None,(5.,100.)):
  n=ChoiceNetwork(smooth=smooth); n.progress(1.)
  for l in (n.first,n.second):
    l.erosion.data=E.clone(); l.dilation.data=E.clone()
  for t in ('mixed','both'):
    x,y=batch(t,64,np.random.default_rng(10000)); w=white_side(t,64,np.random.default_rng(10000)).float()
    one=torch.zeros_like(w); ideal=(torch.cat([w,1-w,one],1),torch.cat([1-w,w,one],1))
    with torch.no_grad():
      o=n.run(x,ideal)[1]; f=lambda a:float(error(a,y).sqrt())
      print('smooth',smooth,t,'ideal',round(f(o),5),[round(v,5) for v in by_side(o,y,w.bool())],'unchanged',round(f(x),4))
      z=[torch.eye(3)[i].view(1,3,1,1) for i in range(3)]
      if t=='both': 
        op=n.run(x,(z[0],z[1]))[1]; cl=n.run(x,(z[1],z[0]))[1]
        print('  open everywhere',f(op),'close everywhere',f(cl),'better of the two per picture',float((torch.minimum(((op-y)**2).nanmean((1,2,3)),((cl-y)**2).nanmean((1,2,3)))).mean().sqrt()), 'open for all->black then',by_side(op,y,w.bool()), 'white share',float(w.mean()))
a=torch.rand(2,1,20,20);w=-torch.rand(5,5); print('smooth at 1e4 = max',float((smooth_dilate(a,w,1e4)-dilate(a,w)).abs().max()))
for v in [*VARIANTS,*PLAIN]: print(v,sum(p.numel() for p in make(v).parameters()),end='; ')
