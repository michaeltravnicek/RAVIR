import sys; sys.path[:0]=['morph_inception','research/night/data/spreading']
import cv2,numpy as np,torch,spreading as s
from lift_oracle import *
x,y=s.batch(64,20_000); v=y>0
base=torch.full((64,3+K,64,64),-6.); base[:,0]=torch.where(v,-6.,6.); base[:,1:3]=0
st=torch.zeros_like(v); st[...,:6]=True
for c in(1,2): base[:,c][(y==c)&st]=6
def go(paths):
    out=base.clone(); out[:,3:]=torch.where(paths,6.,-8.); n=s.make('lift_morph'); n.cnn=Fixed(out)
    with torch.no_grad(): return n(None).argmax(1).numpy()
a=go(torch.ones(64,K,64,64,dtype=torch.bool)&v[:,None]); b=go(torch.from_numpy(np.stack([directions(m,17,0) for m in y.numpy()])).bool())
y=y.numpy(); e=lambda r,i:((r[i]!=y[i])&(y[i]>0)).sum()/(y[i]>0).sum()
errs=[e(a,i) for i in range(64)]; print('pictures with no error',np.mean(np.array(errs)<.01),'share of all errors in the worst 25 %',sum(sorted(errs)[-16:])/sum(errs))
C=np.array([[24,24,24],[60,70,230],[235,130,60]],np.uint8); idx=np.argsort(errs)[::-1][:8]
rows=[np.hstack([np.pad(cv2.resize(C[r[i]],None,fx=2,fy=2,interpolation=0),((2,2),(2,2),(0,0)),constant_values=128) for i in idx]) for r in(y,a,b)]
cv2.imwrite('research/night/data/spreading/lift_look.png',np.vstack(rows))
