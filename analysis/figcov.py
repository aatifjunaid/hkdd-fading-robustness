import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.linewidth':0.6})
d=json.load(open('coverage.json'))
order=[('mixed (train)','Mixed\n(train)'),('randomised (train)','Random.\n(train)'),('rician_K1','Rician\n$K$=1'),('rician_K10','Rician\n$K$=10'),
       ('rayleigh_long','Long\ndelays'),('rayleigh_doppler','Ray.+\nDopp.'),('rician_doppler','Ric.+\nDopp.'),('rayleigh_doppler_fast','Fast\nDopp.'),
       ('rayleigh_delay30','Delays\nto 30'),('rayleigh_long_doppler','Long+\nDopp.')]
cols=['#8C99A6','#C0632B']+['#1D6F72']*2+['#1D6F72']+['#1D6F72']*2+['#1F2A44']*3
fig,ax=plt.subplots(2,1,figsize=(7.16,4.2),sharex=True)
for a,mod in zip(ax,['QPSK','16QAM']):
    data=[np.array(d[mod][k]) for k,_ in order]
    bp=a.boxplot(data,whis=(5,95),showfliers=False,patch_artist=True,widths=0.6,medianprops=dict(color='k',lw=0.9))
    for p,c in zip(bp['boxes'],cols): p.set_facecolor(c); p.set_alpha(0.55); p.set_linewidth(0.6)
    r=np.array(d[mod]['randomised (train)']); m=np.array(d[mod]['mixed (train)'])
    a.axhspan(*np.percentile(r,[1,99]),color='#C0632B',alpha=0.07,lw=0)
    for y in np.percentile(m,[1,99]): a.axhline(y,color='#8C99A6',lw=0.7,ls='--')
    a.axvline(2.5,color='0.6',lw=0.6); a.set_ylabel(r'$\tilde C_{42}$ ('+mod+')'); a.grid(axis='y',alpha=0.25,lw=0.4)
    a.tick_params(labelsize=7.5)
ax[1].set_xticks(range(1,len(order)+1)); ax[1].set_xticklabels([l for _,l in order],fontsize=7.2)
ax[0].set_title('Normalised fourth-order cumulant under training and test channels (boxes: 25–75%, whiskers: 5–95%)',fontsize=8.5)
plt.tight_layout(); plt.savefig('fig_feature_coverage.png',dpi=300)
