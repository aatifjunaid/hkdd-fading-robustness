import numpy as np, yaml, json
import data as D
cfg=yaml.safe_load(open('config.yaml'))
dc=cfg['data']; L,sps,span,pad=dc['L'],dc['sps'],dc['rrc_span'],dc['pad']; Lt=L+2*pad
N=3000
def c42n(r):
    m21=np.mean(abs(r)**2,1); m20=np.mean(r**2,1); m42=np.mean(abs(r)**4,1)
    return (m42-abs(m20)**2-2*m21**2)/m21**2
out={}
for mod in ['QPSK','16QAM']:
    s=D.make_clean(mod,N,Lt,sps,span,dc['beta_range'],dc['fsk_h'],np.random.default_rng(1))
    d={}
    seen=[None]+[v for v in cfg['channels'].values() if v]
    mix=[]
    for i,ch in enumerate(seen):
        mix.append(c42n(D.apply_channel(s[i::5],ch,np.random.default_rng(10+i))[:,pad:pad+L]))
    d['mixed (train)']=np.concatenate(mix)
    d['randomised (train)']=c42n(D.apply_random_channel(s,cfg['random_channel'],np.random.default_rng(3))[:,pad:pad+L])
    tests={**cfg['unseen_channels'],**cfg['harsh_channels']}
    for n,ch in tests.items():
        d[n]=c42n(D.apply_channel(s,ch,np.random.default_rng(2))[:,pad:pad+L])
    out[mod]={k:v.tolist() for k,v in d.items()}
    print(mod)
    for k,v in d.items():
        q=np.percentile(v,[5,50,95]); print(f"  {k:24s} median {q[1]:6.3f}  5-95% [{q[0]:6.3f},{q[2]:6.3f}]")
json.dump(out,open('coverage.json','w'))
