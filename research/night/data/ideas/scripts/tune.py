# settings chosen on other training seeds and other pictures (seed 20000)
import sys,time; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
from ideas import *
S={'softmax':{},
 't30_w50':dict(temperature=30.),'t30_w25':dict(temperature=30.,warmup=.25),'t10_w50':dict(temperature=10.),'t5_w50':dict(temperature=5.),
 'gumbel':dict(gumbel=True),'gumbel_t':dict(gumbel=True,temperature=3.),
 'smooth5_100':dict(smooth=(5.,100.)),'smooth20':dict(smooth=(20.,20.)),'smooth10_50':dict(smooth=(10.,50.)),
 'gumbel_bal':dict(gumbel=True,balance=.1),'stat':dict(statistics=True)}
i=int(sys.argv[1]); torch.set_num_threads(2)
jobs=[(n,s) for s in (100,101,102) for n in S][i::5]
for n,s in jobs:
    torch.manual_seed(s); net=ChoiceNetwork(**S[n]).to(DEVICE); train(net,'mixed',s,4000); r=evaluate(net,'mixed',20000)
    print(n,s,f"{r['error']:.4f} {r['sides'][0]:.4f} {r['sides'][1]:.4f} const {r['constant']:.4f}",r['weights'].numpy().round(2).reshape(2,-1).tolist(),flush=True)
