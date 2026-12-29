# Known solution: two crossing lines with ideal directions, does the class stay in its vessel? Seeds 100+ for tuning only.
import sys, time; sys.path.insert(0,'morph_inception')
import torch, spreading as s
from torch import nn
class Fixed(nn.Module):
    def __init__(self,out): super().__init__(); self.out=out
    def forward(self,x): return self.out
def scene(k):
    v=torch.zeros(64,64,dtype=torch.bool); a,b=v.clone(),v.clone()
    a[31:34,:]=True
    i=torch.arange(64); 
    for d in(-1,0,1): b[(i+d).clamp(0,63),i]=True
    ev=torch.zeros(64,64); ev[a]=0; 
    out=torch.full((1,3+k,64,64),-6.)
    out[0,0]=torch.where(a|b,-6.,6.)
    out[0,1:3]=0; out[0,1,31:34,:6]=6; out[0,2][(b)&(i[None]<6)]=6
    y=torch.zeros(1,64,64,dtype=torch.long); y[0][a]=1; y[0][b]=2; 
    return out,a,b,y
for name in('lift_morph','lift_conv'):
    n=s.make(name); out,a,b,y=scene(12)
    n.cnn=Fixed(out)
    for ideal in(False,True):
        out[0,3:]=6. if not ideal else -8.
        if ideal: out[0,3][a]=6; out[0,3+3][b]=6
        r=n(None); ok=~(a&b)
        print(name,'ideal directions' if ideal else 'all directions',{k:round(v,3) for k,v in s.scores(r,torch.where((a&b)[None],r.argmax(1),y)).items()})
    n=s.make(name).cuda(); t=time.time(); x,y=s.batch(8,100)
    for _ in range(3): l=n(x.cuda()); l.sum().backward(); 
    print(name,sum(p.numel() for p in n.parameters()),'params',round((time.time()-t)/3,2),'s/step', [k for k,p in n.named_parameters() if p.grad is None or p.grad.abs().sum()==0])
