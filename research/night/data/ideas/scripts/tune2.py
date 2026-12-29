# settings chosen on other training seeds and other pictures (seed 20000)
import sys,time; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
from ideas import *
T={'smooth5_100':(5.,100.),'smooth10_50':(10.,50.),'smooth10_100':(10.,100.),'smooth20':(20.,20.),'smooth20_100':(20.,100.),'smooth20_50':(20.,50.)}
S={'S+stat '+k:dict(smooth=v,statistics=True) for k,v in T.items()}
S|={k:dict(smooth=v) for k,v in T.items() if k in('smooth20_100','smooth20_50','smooth10_100')}
S|={'124':dict(temperature=5.,gumbel=True,statistics=True),'24':dict(gumbel=True,statistics=True),'234':dict(gumbel=True,statistics=True,smooth=(20.,50.))}
i=int(sys.argv[1]); torch.set_num_threads(2)
jobs=[(n,s) for s in (100,101,102) for n in S][i::5]
for n,s in jobs:
    torch.manual_seed(s); net=ChoiceNetwork(**S[n]).to(DEVICE); train(net,'mixed',s,4000); r=evaluate(net,'mixed',20000)
    print(n,s,f"{r['error']:.4f} {r['sides'][0]:.4f} {r['sides'][1]:.4f} const {r['constant']:.4f}",r['weights'].numpy().round(2).reshape(2,-1).tolist(),flush=True)
