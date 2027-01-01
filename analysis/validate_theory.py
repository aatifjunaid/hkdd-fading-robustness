import numpy as np, yaml, json
import data as D
cfg=yaml.safe_load(open('config.yaml'))
dc=cfg['data']; L,sps,span,pad=dc['L'],dc['sps'],dc['rrc_span'],dc['pad']; Lt=L+2*pad
N=3000
def c42n(r):           # signed normalised C42 from frame averages (r: (n,L))
    m21=np.mean(abs(r)**2,1); m20=np.mean(r**2,1); m42=np.mean(abs(r)**4,1)
    return (m42-abs(m20)**2-2*m21**2)/m21**2
def mu(r):
    m21=np.mean(abs(r)**2,1); return np.mean(abs(r)**4,1)/m21**2
chs={'ideal':None}
chs.update({k:v for k,v in cfg['channels'].items() if v})
chs.update(cfg['unseen_channels']); chs.update(cfg['harsh_channels'])
chs['rayleigh_flat_doppler_1e-3']={'delays':[0],'powers_db':[0],'K':None,'fd':0.001}
chs['rayleigh_flat_doppler_2e-3']={'delays':[0],'powers_db':[0],'K':None,'fd':0.002}
chs['rayleigh_flat_doppler_6e-4']={'delays':[0],'powers_db':[0],'K':None,'fd':0.0006}
rng0=np.random.default_rng(7)
def kappa_mc(ch,n=200000):
    p=10**(np.array(ch['powers_db'])/10); p/=p.sum(); P=len(p)
    g=(rng0.normal(size=(n,P))+1j*rng0.normal(size=(n,P)))/np.sqrt(2)
    if ch.get('K'):
        K=ch['K']; g[:,0]=np.sqrt(K/(K+1))*np.exp(1j*rng0.uniform(0,2*np.pi,n))+np.sqrt(1/(K+1))*g[:,0]
    a=np.sqrt(p)*g; a2=abs(a)**2
    return float(np.mean((a2**2).sum(1)/a2.sum(1)**2))
res={}
for mod in ['QPSK','16QAM']:
    rng=np.random.default_rng(1)
    s=D.make_clean(mod,N,Lt,sps,span,dc['beta_range'],dc['fsk_h'],rng)
    base=None
    for name,ch in chs.items():
        r=D.apply_channel(s,ch,np.random.default_rng(2))[:,pad:pad+L]
        v=c42n(r)
        if name=='ideal': base=v.mean(); mux=mu(r).mean()
        res.setdefault(mod,{})[name]=(float(v.mean()),float(v.std()),float(np.mean(abs(v))))
    res[mod]['_mu_x']=float(mux)
kap={n:kappa_mc(c) for n,c in chs.items() if c and c['fd']==0}
json.dump({'res':res,'kappa':kap},open('theory_validation.json','w'),indent=1)
rho=dict(zip([6e-4,1e-3,2e-3],[1.280,1.373,1.515]))   # from Monte Carlo of Clarke model (L=512)
for mod in res:
    b=res[mod]['ideal'][0]; mx=res[mod]['_mu_x']
    print(f"\n{mod}: ideal C42n={b:.3f}  mu_x={mx:.3f}")
    for n,val in res[mod].items():
        if n.startswith('_'): continue
        m,sd,ab=val
        pred=''
        if n in kap: pred=f"kappa-pred {kap[n]*b:.3f} (E[kappa]={kap[n]:.3f})"
        if 'flat_doppler' in n:
            f={'1e-3':1e-3,'2e-3':2e-3,'6e-4':6e-4}[n.split('_')[-1]]
            pred=f"Prop3-pred {rho[f]*mx-2:.3f}"
        print(f"  {n:28s} {m:7.3f} +- {sd:.3f}   ratio {m/b:6.3f}   {pred}")
