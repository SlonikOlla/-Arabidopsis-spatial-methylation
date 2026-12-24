from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import shutil,zipfile,json
ROOT=Path(__file__).resolve().parent; D=ROOT/'source_data'; E=ROOT/'results/L11I5_coverage_QC'; O=ROOT/'publication'; O.mkdir(exist_ok=True)
for d in ['figures/main','figures/supplementary','tables','scripts']: (O/d).mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
C={'CG':'#7A5195','CHG':'#258D8D','CHH':'#D97941','WT':'#397BB5','met1':'#C78C3D','ddcc':'#29947C','ML':'#216A57','YS':'#397BB5'}
def read(p): return pd.read_csv(D/p,sep='\t')
def ext(p): return pd.read_csv(E/p,sep='\t')
def panel(ax,label,title): ax.set_title(title,loc='left',fontweight='medium',pad=12); ax.text(-.12,1.08,label,transform=ax.transAxes,fontweight='bold',fontsize=13,va='bottom')
def fig(nr=1,nc=1,h=3.3): return plt.subplots(nr,nc,figsize=(180/25.4,h),layout='constrained',squeeze=False)
def save(f,name,main=True):
 p=O/'figures'/('main' if main else 'supplementary')/name
 f.savefig(p.with_suffix('.pdf')); f.savefig(p.with_suffix('.svg')); f.savefig(p.with_suffix('.png'),dpi=180); f.savefig(p.with_suffix('.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'}); plt.close(f)
def forest(ax,df,labels,vc='delta_R2',lc='lo',hc='hi',color='#216A57',xlabel='Mean chromosome ΔR²'):
 y=np.arange(len(df)); v=df[vc].to_numpy(); lo=df[lc].to_numpy(); hi=df[hc].to_numpy(); ax.axvline(0,color='0.5',ls='--',lw=.9); ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',color=color,capsize=3,lw=1.4,ms=5); ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.grid(axis='x',alpha=.15)
S=read('01_primary_chromatin/summary.tsv'); F=read('01_primary_chromatin/folds.tsv'); B=read('02_primary_chromatin_statistics/bootstrap.tsv'); P=read('chromatin_recomputed_performance.tsv'); R=read('11_transcription_prediction/summary.tsv'); RB=read('12_transcription_statistics/spatial_bootstrap.tsv'); M=read('14_methylome_QC/L11G5A_three_way_callable/global_summary.tsv'); A=read('TE_basal_spatial_profiles.tsv'); K=read('04_chromatin_robustness_bootstrap/bootstrap.tsv'); E2=read('12_transcription_statistics/error_decomposition.tsv');
J=S.merge(F.groupby(['tissue','target','model']).R2.mean().rename('verified_mean_fold_R2'),on=['tissue','target','model']); assert np.allclose(J.R2,J.verified_mean_fold_R2,rtol=0,atol=1e-12); J=J.rename(columns={'R2':'mean_chromosome_R2','RMSE':'mean_chromosome_RMSE','rho':'mean_chromosome_Spearman'}).merge(P.rename(columns={'R2':'pooled_R2','RMSE':'pooled_RMSE'}),on=['tissue','target','model']); J.to_csv(O/'tables/Table_1_chromatin_performance.tsv',sep='\t',index=False)
# exact point estimate agreement for every comparison
pairs={'body_methylation':('P1','P0'),'spatial_methylation':('P2','P1'),'unique_spatial_CG':('P2','P2_noCG'),'unique_spatial_CHG':('P2','P2_noCHG'),'unique_spatial_CHH':('P2','P2_noCHH')}
for row in B.itertuples():
 a,b=pairs[row.comparison]; q=S[(S.tissue==row.tissue)&(S.target==row.target)].set_index('model').R2; assert abs(q[a]-q[b]-row.delta_R2)<1e-12
B.to_csv(O/'tables/Table_2_chromatin_bootstrap.tsv',sep='\t',index=False); RB.to_csv(O/'tables/Table_3_transcription_bootstrap.tsv',sep='\t',index=False)
# Figure 1: schematic, no implied causal proof
f,aa=fig(h=4.9); ax=aa[0,0]; ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
def box(x,y,w,h,text,fc='#EDF3F4',ec='#56727B',fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.015',facecolor=fc,edgecolor=ec,lw=1)); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(x,y,X,Y): ax.annotate('',(X,Y),(x,y),arrowprops={'arrowstyle':'-|>','color':'#65727A','lw':1.2})
ax.text(.015,.98,'A  Molecular data and outcome',fontsize=12,fontweight='bold',va='top')
box(.03,.75,.28,.15,'WT mature leaves\nWGBS, ChIP-seq, RNA-seq', '#E8F0F7'); box(.36,.75,.28,.15,'ML met1-3 / ddcc\nWGBS, ChIP-seq, RNA-seq','#FAF1E2'); box(.69,.75,.28,.15,'Young shoots\nWT and mutant ChIP-seq','#EDF3F4');
arrow(.17,.75,.17,.67); arrow(.5,.75,.59,.67); arrow(.83,.75,.75,.67)
box(.03,.51,.39,.15,'Basal predictors\nWT only'); box(.48,.51,.49,.15,'Targets\nH3K27me3 met1 minus ddcc;\nindividual responses and RNA LFC',fs=9.5)
ax.text(.015,.45,'B  Spatial feature hierarchy and validation',fontsize=12,fontweight='bold')
# schematic left/right TE flank regions
for i in range(5):
 for x in [.17-i*.031,.28+i*.031]: ax.add_patch(Rectangle((x,.31),.029,.07,facecolor='#258D8D',alpha=.9-i*.13,edgecolor='white'))
ax.add_patch(Rectangle((.20,.31),.08,.07,facecolor='#7A5195')); ax.text(.24,.345,'TE',ha='center',va='center',color='white',fontweight='bold'); ax.text(.24,.275,'Five bands per side (0–5 kb)',ha='center',fontsize=9)
box(.47,.26,.50,.13,'P0: genomic, histone, neighborhood controls\nP1: + body methylation\nP2: + 30 spatial methylation features',fs=9)
arrow(.25,.51,.25,.39); arrow(.42,.32,.47,.32); arrow(.72,.26,.72,.19)
box(.03,.035,.39,.14,'31,189 TEs / 15,761 nuclear genes\nSeparate analysis populations',fs=9.5); box(.48,.035,.49,.14,'Fixed Ridge (α = 100)\nHold out one chromosome at a time\nPaired genomic-block bootstrap',fs=9.5); save(f,'Figure_1_design')
# Fig 2
f,aa=fig(1,2,3.45); ax,bx=aa[0]; q=M[M.min_depth==5].set_index('context').loc[['CG','CHG','CHH']]; X=np.arange(3)
for i,(g,k) in enumerate([('WT','wt'),('met1','met1'),('ddcc','ddcc')]): ax.bar(X+(i-1)*.23,q[k+'_weighted']*100,.22,label=g,color=C[g]);
ax.set_xticks(X,q.index); ax.set_ylabel('Weighted methylation (%)'); ax.legend(frameon=False,loc='upper right'); panel(ax,'A','Common callable cytosines')
for i,(g,k) in enumerate([('met1','met1'),('ddcc','ddcc')]): bx.bar(X+(i-.5)*.32,q[k+'_relative_loss']*100,.31,label=g,color=C[g]); bx.axhline(0,color='0.5',lw=.8)
bx.set_xticks(X,q.index); bx.set_ylabel('Relative loss from WT (%)'); bx.legend(frameon=False); panel(bx,'B','Perturbation selectivity'); save(f,'Figure_2_methylome')
# Fig 3
order=['left_2000_5000','left_1000_2000','left_500_1000','left_250_500','left_0_250','body','right_0_250','right_250_500','right_500_1000','right_1000_2000','right_2000_5000']; labels=['2–5','1–2','0.5–1','0.25–0.5','0–0.25','Body','0–0.25','0.25–0.5','0.5–1','1–2','2–5']
f,aa=fig(3,1,7.4)
for i,c in enumerate(['CG','CHG','CHH']):
 ax=aa[i,0]; q=A[A.context==c].set_index('region').loc[order]; z=np.arange(11); ax.axvspan(4.5,5.5,color='0.94'); ax.fill_between(z,q.q25.to_numpy()*100,q.q75.to_numpy()*100,color=C[c],alpha=.19,label='Interquartile range'); ax.plot(z,q['median']*100,'o-',color=C[c],lw=1.8,label='Median'); ax.plot(z,q['mean']*100,':',color=C[c],lw=1.4,label='Mean'); ax.set_ylabel('Methylation (%)'); panel(ax,'ABC'[i],c); ax.set_xticks(z,labels if i==2 else []); ax.set_xlim(-.2,10.2)
 if i==0: ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=8)
 if i==2: ax.set_xlabel('Left flank distance (kb)     |     TE body     |     Right flank distance (kb)')
save(f,'Figure_3_basal_architecture')
# Fig 4 central
f,aa=fig(2,2,6.7); ax,bx,cx,dx=aa.ravel(); models=['P0','P1','P2','P2_noCG','P2_noCHG','P2_noCHH']; lab=['P0','P1','P2','−CG','−CHG','−CHH']; q=S[(S.tissue=='ML')&(S.target=='difference')].set_index('model').loc[models]; z=np.arange(6); ax.bar(z,q.R2,color=['#AAB9C1','#7B9FAF','#216A57','#7A5195','#258D8D','#D97941']); ax.set_xticks(z,lab); ax.set_ylabel('Mean chromosome R²'); ax.set_ylim(0,.40); panel(ax,'A','Mature-leaf model performance')
q=B[(B.tissue=='ML')&(B.target=='difference')&(B.block_bp==500000)].set_index('comparison').loc[list(pairs)].reset_index(); forest(bx,q,['Body','Spatial','Unique CG','Unique CHG','Unique CHH']); panel(bx,'B','Incremental value (95% CI)')
q=F[(F.tissue=='ML')&(F.target=='difference')].pivot(index='chrom',columns='model',values='R2'); cx.bar(np.arange(1,6)-.16,q.P2-q.P1,.32,color='#216A57',label='Spatial'); cx.bar(np.arange(1,6)+.16,q.P2-q.P2_noCG,.32,color=C['CG'],label='Unique CG'); cx.set_xticks(range(1,6)); cx.set_xlabel('Held-out chromosome'); cx.set_ylabel('ΔR²'); cx.axhline(0,color='0.5',lw=.8); cx.legend(frameon=False); panel(cx,'C','Chromosome contributions')
h=read('chromatin_density.tsv.gz'); edges=read('chromatin_density_edges.tsv'); q=h[(h.tissue=='ML')&(h.target=='difference')&(h.model=='P2')]; e=edges[(edges.tissue=='ML')&(edges.target=='difference')].sort_values('bin'); ed=np.r_[e.lower,e.upper.iloc[-1]]; mat=np.zeros((80,80)); mat[q.observed_bin,q.predicted_bin]=q['count']; assert mat.sum()==31189; im=dx.pcolormesh(ed,ed,np.ma.masked_equal(mat.T,0),norm=LogNorm(vmin=1,vmax=mat.max()),cmap='viridis',shading='flat'); dx.plot([ed[0],ed[-1]],[ed[0],ed[-1]],'--',color='0.5',lw=.8); dx.set_xlabel('Observed differential enrichment'); dx.set_ylabel('Predicted differential enrichment'); f.colorbar(im,ax=dx,label='TE count',shrink=.8); panel(dx,'D','All held-out TEs (pooled)'); save(f,'Figure_4_primary_prediction')
# Fig5 robustness
f,aa=fig(2,1,5.7)
for i,(comp,title) in enumerate([('spatial_methylation','Spatial methylation'),('unique_spatial_CG','Unique spatial CG')]):
 ax=aa[i,0]; q=K[(K.tissue=='ML')&(K.block_bp==500000)&(K.comparison==comp)].set_index('configuration').loc[['original','cross_A','cross_B','no_K27']].reset_index(); u=B[(B.tissue=='ML')&(B.target=='difference')&(B.block_bp==500000)&(B.comparison==comp)]; q=pd.concat([u,q],ignore_index=True); forest(ax,q,['Full population (31,189)','Original (31,133)','Cross A (31,133)','Cross B (31,133)','No basal K27 (31,133)'],color='#216A57' if i==0 else C['CG']); panel(ax,'AB'[i],title)
save(f,'Figure_5_robustness')
# Fig 6 distinct metrics
f,aa=fig(2,2,6.5); ax,bx,cx,dx=aa.ravel(); q=B[(B.target=='difference')&(B.comparison=='spatial_methylation')&(B.block_bp==500000)].set_index('tissue').loc[['ML','YS']].reset_index(); forest(ax,q,['Mature leaves','Young shoots']); panel(ax,'A','Differential chromatin response'); q=RB[(RB.target=='met1_vs_ddcc_LFC')&(RB.block_bp==500000)].set_index('comparison').loc[['spatial_methylation','unique_spatial_CG','unique_spatial_CHG','unique_spatial_CHH']].reset_index(); forest(bx,q,['Spatial','Unique CG','Unique CHG','Unique CHH'],lc='CI95_low',hc='CI95_high',color='#586B7A',xlabel='Pooled ΔR²'); panel(bx,'B','Differential RNA response')
pca=read('08_RNAseq_differential_expression/PCA_coordinates.tsv'); var=read('08_RNAseq_differential_expression/PCA_variance.tsv');
for g,a in pca.groupby('genotype'): cx.scatter(a.PC1,a.PC2,s=32,label=g,color=C[g],edgecolor='white',linewidth=.5)
cx.set_xlabel(f'PC1 ({var.variance_percent.iloc[0]:.1f}%)'); cx.set_ylabel(f'PC2 ({var.variance_percent.iloc[1]:.1f}%)'); cx.legend(frameon=False,loc='best'); panel(cx,'C','RNA-seq sample PCA'); de=read('08_RNAseq_differential_expression/DE_summary.tsv'); z=np.arange(len(de)); dx.bar(z-.17,de.up,.34,color='#C78C3D',label='Up'); dx.bar(z+.17,de.down,.34,color='#397BB5',label='Down'); dx.set_xticks(z,['met1–WT','ddcc–WT','met1–ddcc'],rotation=15); dx.set_ylabel('DE genes (FDR < 0.05)'); dx.legend(frameon=False); panel(dx,'D','Differential gene expression'); save(f,'Figure_6_generalization')
# Supplementary figures
f,aa=fig(1,2,3.6); ax,bx=aa[0]; extrep=ext('replicate_QC.tsv'); q=extrep[(extrep.normalization=='CPM')&(extrep.chrom.astype(str)=='all')]; ax.bar(q.genotype,q.spearman,color=[C.get(g,'#657786') for g in q.genotype]); ax.axhline(.85,ls='--',color='0.4',label='Gate 0.85'); ax.set_ylim(0,1.05); ax.set_ylabel('Spearman correlation'); ax.legend(frameon=False); panel(ax,'A','Reconstructed ChIP replicates'); ex=ext('contrast_QC.tsv'); q=ex[(ex.normalization=='CPM')&(ex.chrom.astype(str)=='all')];
for g,a in q.groupby('pairing'): bx.plot(a.pseudocount,a.spearman,'o-',label=g)
bx.axhline(.75,ls='--',color='0.4',label='Gate 0.75'); bx.set_xscale('log'); bx.set_ylim(0,1); bx.set_xlabel('Pseudocount'); bx.set_ylabel('Spearman correlation'); bx.legend(frameon=False); panel(bx,'B','met1–drm2 contrast'); save(f,'Figure_S1_external_QC',False)
f,aa=fig(1,1,3.4); q=read('07_mechanistic_methylation_loss/bootstrap.tsv'); q=q[q.block_bp==500000]; forest(aa[0,0],q,q.model.tolist(),vc='delta',xlabel='ΔR² relative to C1'); panel(aa[0,0],'A','Observed methylation loss'); save(f,'Figure_S2_methylation_loss',False)
f,aa=fig(1,2,3.5); ax,bx=aa[0]; q=E2[E2.model=='T0'];
for g,a in q.groupby('target'): ax.plot(a.chromosome,a.top1percent_SSE_fraction*100,'o-',label=g.replace('_vs_','–').replace('_LFC','')); bx.plot(a.chromosome,a.maximum_absolute_error,'o-',label=g.replace('_vs_','–').replace('_LFC',''))
for a in [ax,bx]: a.set_xticks(range(1,6)); a.set_xlabel('Held-out chromosome'); a.legend(frameon=False,fontsize=8)
ax.set_ylabel('SSE in worst 1% of genes (%)'); bx.set_ylabel('Maximum absolute LFC error'); panel(ax,'A','Error concentration'); panel(bx,'B','Extreme prediction errors'); save(f,'Figure_S3_transcription_errors',False)
# All supporting tables with explicit labels; no fabricated values
for name,path in {'S1_chromatin_folds':'01_primary_chromatin/folds.tsv','S2_population_sensitivity':'02_primary_chromatin_statistics/population_sensitivity.tsv','S3_shared_reference_bootstrap':'04_chromatin_robustness_bootstrap/bootstrap.tsv','S4_loss_models':'07_mechanistic_methylation_loss/summary.tsv','S5_loss_bootstrap':'07_mechanistic_methylation_loss/bootstrap.tsv','S6_methylome_global':'14_methylome_QC/L11G5A_three_way_callable/global_summary.tsv','S7_regional_methylation':'14_methylome_QC/L11G5B_regional_loss/regional_summary.tsv','S8_TE_profiles':'TE_basal_spatial_profiles.tsv','S9_DE_summary':'08_RNAseq_differential_expression/DE_summary.tsv','S10_RNA_response_QC':'09_RNAseq_response_reproducibility/reproducibility_summary.tsv','S11_transcription_performance':'11_transcription_prediction/summary.tsv','S12_transcription_errors':'12_transcription_statistics/error_decomposition.tsv','S13_transcription_baseline':'12_transcription_statistics/training_mean_baseline.tsv','S14_gene_methylation_QC':'10_gene_methylation_architecture/region_QC.tsv'}.items(): shutil.copy2(D/path,O/'tables'/f'Table_{name}.tsv')
for n,p in [('S15_external_replicates','replicate_QC.tsv'),('S16_external_contrasts','contrast_QC.tsv'),('S17_external_libraries','library_QC.tsv')]: shutil.copy2(E/p,O/'tables'/f'Table_{n}.tsv')
shutil.copy2(__file__,O/'scripts'/Path(__file__).name)
print('DONE',len(list((O/'figures').rglob('*.pdf'))))
