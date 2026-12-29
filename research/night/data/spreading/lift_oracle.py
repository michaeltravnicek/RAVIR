# Without training: vessels, beginnings and directions are taken from the right answer. How much still leaks at crossings?
import sys; sys.path.insert(0,'morph_inception')
import cv2, numpy as np, torch, spreading as s
from torch import nn
class Fixed(nn.Module):
    def __init__(self,out): super().__init__(); self.out=out
    def forward(self,x): return self.out
K=12
def line(k,L):
    a=k*np.pi/K; c=L//2; e=np.zeros((L,L),np.uint8); dx,dy=np.cos(a)*c,np.sin(a)*c
    cv2.line(e,(round(c-dx),round(c-dy)),(round(c+dx),round(c+dy)),1); return e
def directions(mask,L,grow):
    m=(mask>0).astype(np.uint8); g=cv2.dilate(m,np.ones((3,3),np.uint8)) if grow else m
    g=cv2.copyMakeBorder(g,L,L,L,L,cv2.BORDER_REPLICATE)
    return np.stack([cv2.morphologyEx(g,cv2.MORPH_OPEN,line(k,L))[L:-L,L:-L]*m for k in range(K)])
if __name__=="__main__":
    x,y=s.batch(64,20_000)
    base=torch.full((64,3+K,64,64),-6.); v=y>0
    base[:,0]=torch.where(v,-6.,6.); base[:,1:3]=0
    start=torch.zeros_like(v); start[...,:6]=True
    for c in(1,2): base[:,c][(y==c)&start]=6
    def run(name,paths,**p):
        out=base.clone(); out[:,3:]=torch.where(paths,6.,-8.); n=s.make('lift_morph'); n.cnn=Fixed(out)
        with torch.no_grad():
            for k,q in p.items(): getattr(n,k).fill_(q)
            r=s.scores(n(None),y)
        print(name.ljust(34),p,'swapped',round(r['swapped'],3),'open',round(paths.float().sum(1)[v].mean().item(),2),flush=True)
    run('no directions',torch.ones(64,K,64,64,dtype=torch.bool)&v[:,None])
    for L in(9,13,17):
        for grow in(0,1):
            d=torch.from_numpy(np.stack([directions(m,L,grow) for m in y.numpy()])).bool()
            run(f'line {L} grow {grow}',d); run(f'line {L} grow {grow}',d,turn=.2)
