# Tuning seed 100 and other pictures than the test ones: are the directions learned, and is it better than geo_limited?
import sys, time; sys.path.insert(0,'morph_inception')
import torch, spreading as s
x,y=s.batch(128,20_000)
for name in sys.argv[1:]:
    t=time.time(); n=s.train(name,2048,100,1000); outs=[];open_=[]
    with torch.no_grad():
        for part in x.split(16):
            outs.append(n(part.cuda()).cpu())
            if hasattr(n,'paths'): open_.append((n.paths>0.5).sum(1).cpu())
    print(name,{k:round(v,3) for k,v in s.scores(torch.cat(outs),y).items()},round(time.time()-t),'s',flush=True)
    if open_: print('   open directions in vessel pixels, mean of 12:',round(torch.cat(open_)[y>0].float().mean().item(),2),'turn',round(n.turn.item(),3),'price along',round(n.price.abs()[0,1,2].item(),3),'gain',round(n.gain.item(),2))
