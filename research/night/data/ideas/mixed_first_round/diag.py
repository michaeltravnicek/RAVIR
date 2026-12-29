import sys; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
import torch,numpy as np,torch.nn.functional as F
from network import *; from data import *
torch.set_num_threads(2); D='cuda'
X,Y=[p.to(D) for p in batch('mixed',256,np.random.default_rng(1))]; T,U=[p.to(D) for p in batch('mixed',64,np.random.default_rng(10000))]
lab=(torch.arange(256)%2).float().to(D); lt=(torch.arange(64)%2).to(D)
def probe(f,g,name):
    m,s=f.mean(0),f.std(0)+1e-6; f,g=(f-m)/s,(g-m)/s
    l=torch.nn.Linear(f.shape[1],1).to(D); o=torch.optim.Adam(l.parameters(),.05)
    for _ in range(600): loss=F.binary_cross_entropy_with_logits(l(f)[:,0],lab); o.zero_grad(); loss.backward(); o.step()
    print('noise type from',name,'accuracy',float(((l(g)[:,0]>0)==lt).float().mean()))
torch.manual_seed(0); n=MorphInception().to(D)
def gap(l,x): return torch.cat([erode(x,l.erosion),dilate(x,l.dilation),l.convolution(x)],1).mean((2,3))
with torch.no_grad(): a,b=gap(n.first,X),gap(n.first,T)
probe(a,b,'untrained layer 1 averages')
for s in (0,3,1):
    n.load_state_dict(torch.load(f'{O}/base/mixed_{s}.pt')['network'] if False else torch.load(sys.argv[1]+f'/base/mixed_{s}.pt')['network'])
    if True:
        probe(gap(n.first,X).detach(),gap(n.first,T).detach(),f"trained {s} layer 1 averages")
    d=[gap(n.second,F.relu(n.first(z)[0])).detach() for z in (X,T)]; 
    with torch.enable_grad(): probe(*d,f'trained {s} layer 2 averages')
    e=[n.first.erosion,n.first.dilation,n.second.erosion,n.second.dilation]
    print('\n'.join(' | '.join(' '.join(f'{v:5.1f}' for v in q[k].tolist()) for q in e) for k in range(5)),' (ero1 dil1 ero2 dil2)')
# ideal elements given, only SE (and conv) has to learn
torch.manual_seed(0); n=MorphInception().to(D); w=torch.where(torch.tensor(ELEMENT)>0,0.,-1.).to(D)
with torch.no_grad():
    for l in (n.first,n.second): l.erosion.copy_(w); l.dilation.copy_(w)
X,Y=[p.to(D) for p in batch('mixed',2048,np.random.default_rng(0))]
o=torch.optim.Adam(n.parameters(),.01); sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,4000)
for _ in range(4000):
    i=torch.randint(0,2048,(8,),device=D); loss=F.mse_loss(n(X[i]),Y[i]); o.zero_grad(); loss.backward(); o.step(); sch.step()
with torch.no_grad():
    m,_,w1=n.first(T); out,_,w2=n.second(F.relu(m)); print('ideal elements at start: error',float(F.mse_loss(out,U).sqrt()),'white',w1[::2].mean(0).tolist(),w2[::2].mean(0).tolist(),'black',w1[1::2].mean(0).tolist(),w2[1::2].mean(0).tolist())
