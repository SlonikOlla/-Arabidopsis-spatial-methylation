from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; E=R/'results/L12E1_spatial_specificity'; O=R/'reproduced'; O.mkdir(exist_ok=True)
s=pd.read_csv(E/'summary.tsv',sep='\t'); b=pd.read_csv(E/'bootstrap.tsv',sep='\t'); b=b[b.block_bp==500000]
fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained'); models=['P1','Pavg','Pside','P2']; colors=['#216A57','#397BB5']; names=['average_vs_baseline','side_vs_average','distance_vs_side','distance_vs_average']
for i,(t,c) in enumerate(zip(['ML','YS'],colors)):
 q=s[s.tissue==t].set_index('model').loc[models]; ax[0].bar(np.arange(4)+(i-.5)*.35,q.mean_chromosome_R2,.35,label=t,color=c)
 q=b[b.tissue==t].set_index('comparison').loc[names]; v=q.delta_R2.to_numpy(); ax[1].errorbar(v,np.arange(4)+(i-.5)*.18,xerr=[v-q.CI95_low,q.CI95_high-v],fmt='o',color=c,capsize=3,label=t)
ax[0].set_xticks(range(4),models);ax[0].set_ylabel('Mean chromosome R²');ax[0].legend(frameon=False);ax[1].set_yticks(range(4),['Average vs baseline','Sides vs average','Distance vs sides','Distance vs average']);ax[1].axvline(0,color='gray',ls='--');ax[1].set_xlabel('Incremental mean chromosome R²');ax[1].invert_yaxis();ax[1].legend(frameon=False)
for a,l in zip(ax,'AB'):a.spines[['top','right']].set_visible(False);a.text(-.12,1.03,l,transform=a.transAxes,fontweight='bold')
for ext in ['pdf','png','svg']:fig.savefig(O/f'spatial_specificity.{ext}',dpi=600)
