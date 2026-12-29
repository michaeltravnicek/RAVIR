import sys,importlib.util,numpy as np,torch,cv2
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O=load(sys.argv[1]+'/orig/data.py','o'); N=load('/home/michael/RAVIR/morph_inception/data.py','n')
for t in N.TASKS: a=O.batch(t,100,np.random.default_rng(3)); b=N.batch(t,100,np.random.default_rng(3)); assert all(torch.equal(p,q) for p,q in zip(a,b))
print('old tasks identical')
x,y=N.batch('mixed',64,np.random.default_rng(10000)); E=N.ELEMENT
for i in range(64):
    im=x[i,0].numpy(); w=i%2==0
    assert (im==1).any()==w and (im==0).any()!=w
    r=cv2.dilate(cv2.erode(im,E),E) if w else cv2.erode(cv2.dilate(im,E),E)
    assert np.array_equal(r,y[i,0].numpy())
print('targets ok, 32/32; noise share white',float((x[::2]==1).float().mean()),'black',float((x[1::2]==0).float().mean()))
m=x.mean((1,2,3)); print('mean gray white',m[::2].min(),m[::2].max(),'black',m[1::2].min(),m[1::2].max())
print('unchanged err white/black',((x-y)[::2]**2).mean().sqrt(),((x-y)[1::2]**2).mean().sqrt())
