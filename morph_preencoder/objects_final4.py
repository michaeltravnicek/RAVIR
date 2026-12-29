import sys; sys.path.insert(0,'/home/michael/RAVIR/morph_preencoder')
import json,numpy as np,torch
from deep import *
from objects import count
x,y=data(256,30_000,False); out=[]
for f in sorted((HERE/"results/final4").glob("*.json")):
    i=json.loads(f.read_text())
    if not f.with_suffix(".pt").exists(): continue
    n=DeepNetwork(i["arm"],0).cuda().eval(); n.load_state_dict(torch.load(f.with_suffix(".pt")))
    with torch.no_grad(): p=torch.cat([n(a).argmax(1) for a in x.split(16)]).cpu().numpy()
    h,t,w=np.sum([count(a,b) for a,b in zip(p,y.cpu().numpy())],axis=0)
    out.append({"arm":i["arm"],"seed":i["seed"],"found":h/t,"false":w/256,"objects":int(t)})
json.dump(out,open(HERE/"results/objects_final4.json","w"))
for a in ("none0","conv4","morph4","none0+paste","conv4+paste","morph4+paste"):
    r=[o for o in out if o["arm"]==a]; print(a,len(r),np.mean([o["found"] for o in r]).round(4),np.mean([o["false"] for o in r]).round(2),r[0]["objects"])
