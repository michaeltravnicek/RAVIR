import sys; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
import torch,numpy as np,torch.nn.functional as F
from network import *; from data import *
from train import constant_weights
torch.set_num_threads(2); D='cuda'; T,U=[p.to(D) for p in batch('mixed',64,np.random.default_rng(10000))]; s=int(sys.argv[2])
torch.manual_seed(s); n=MorphInception(sys.argv[1]).to(D); w=torch.where(torch.tensor(ELEMENT)>0,0.,-1.).to(D)
with torch.no_grad():
    for l in (n.first,n.second): l.erosion.copy_(w); l.dilation.copy_(w)
X,Y=[p.to(D) for p in batch('mixed',2048,np.random.default_rng(s))]
o=torch.optim.Adam(n.parameters(),.01); sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,4000)
for _ in range(4000):
    i=torch.randint(0,2048,(8,),device=D); loss=F.mse_loss(n(X[i]),Y[i]); o.zero_grad(); loss.backward(); o.step(); sch.step()
n.eval()
with torch.no_grad():
    m,_,w1=n.first(T); out,_,w2=n.second(F.relu(m)); R=lambda t:[round(v,2) for v in t.mean(0).tolist()]
    print('ideal start',sys.argv[1:],'error',round(float(F.mse_loss(out,U).sqrt()),4),'const',round(constant_weights(n,T,U)[0],4),'white',R(w1[::2]),R(w2[::2]),'black',R(w1[1::2]),R(w2[1::2]))
