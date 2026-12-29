# all numbers of the final runs without the networks and pictures -> final_runs.json, and how often the choice switches
import json,sys,collections,torch; sys.path.insert(0,'/home/michael/RAVIR/morph_inception')
from ideas import RESULTS
rows=[]; count=collections.OrderedDict()
for f in sorted(RESULTS.glob('*.pt')):
    d=torch.load(f); r={k:d[k] for k in ('task','variant','seed','parameters','error','sides')}
    if 'weights' in d:
        w=d['weights']; r|={'constant':d['constant'],'weights_noise_layer_branch':w.tolist()}
        # full switch: white = erosion then dilation, black = dilation then erosion, every weight above 0.8
        r['full_switch']=bool(min(w[0,0,0],w[0,1,1],w[1,0,1],w[1,1,0])>.8)
        count.setdefault((d['task'],d['variant']),[]).append(r['full_switch'])
    rows.append(r)
json.dump(rows,open('/home/michael/RAVIR/research/night/data/ideas/final_runs.json','w'),indent=1)
for k,v in count.items(): print(*k,sum(v),'of',len(v))
