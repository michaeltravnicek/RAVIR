# Why does the spreading not help on RAVIR? Only a diagnosis, nothing is chosen by it. Runs on the processor.
import sys; sys.path[:0]=['research','.']
import numpy as np, torch, finetune as f
from sklearn.model_selection import KFold
torch.set_num_threads(4)
d=np.load('research/cache/base.npz'); p,gt=d['slo'],d['gt']
val=sorted(i for k in (0,1) for i in list(KFold(5,shuffle=True,random_state=42).split(range(18)))[k][1])
# 1) certainty of the network where the class is right and where it is swapped, validation pictures of folds 1 and 2
P,G=p[val],gt[val]; lab=P.argmax(1); found=(lab>0)&(G>0); sw=found&(lab!=G)
cert=np.abs(P[:,1]-P[:,2])
print('certainty |artery-vein|: right',round(float(np.median(cert[found&~sw])),3),'swapped',round(float(np.median(cert[sw])),3),
      'share of swapped above 0.8:',round(float((cert[sw]>.8).mean()),2),flush=True)
# 2) the spreading added by force
head=f.MarkerHead('morph',own=False).requires_grad_(False)
for w in (0,.02,.05,.1,.2,.5):
    head.weight.fill_(w); out=[]
    for q in P: out.append(head(torch.from_numpy(q)[None].clamp(min=1e-6).log(),None).softmax(1)[0].numpy())
    print('forced weight',w,f.summary(out,G),flush=True)
# 3) how many mistakes remain on the pictures it is trained on: the starting network of fold 1
split=list(KFold(5,shuffle=True,random_state=42).split(range(18)))[0]
net=f.AdaptedSLO('none'); net.slo.load_state_dict(torch.load(f.START/'fold1.pt',map_location='cpu')); net.eval()
config=f.TrainingConfig(encoder='sloctolyzer',image_size=768,batch_size=1,accumulation_steps=2)
s=f.SampleDataset(f.DATA,768,f.val_transform(config))
for name,ids in (('training',split[0][:5]),('validation',split[1])):
    with torch.no_grad(): out=[net(s[i][0][None]).float().softmax(1)[0].numpy() for i in ids]
    print('start of fold 1,',name,'pictures',f.summary(out,[s.masks[i] for i in ids]),flush=True)
