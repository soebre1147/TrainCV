"""Visualize frozen cab features, with no labels passed to either embedding."""
from pathlib import Path
import sys,os,json
root=Path(__file__).resolve().parents[1]
work=root.parent/'work'
sys.path.insert(0,str(work/'final/lib'))
import numpy as np
from sklearn.manifold import TSNE,trustworthiness
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import umap
x=np.load(work/'focus/val_eff.npy')[:,1]
rows=[json.loads(l) for l in (root/'cache/val.jsonl').read_bytes().splitlines()]
y=np.array([r['y'] for r in rows])
assert len(y)==len(x)==711
x=PCA(n_components=50,random_state=137).fit_transform(StandardScaler().fit_transform(x))
labels=['РА1','РА2','РА3','ДТ1','ЭД2Т / ЭД9Т','Сем. ЭД4М','ЭТ2 / ЭТ2М','ЭП2Д / ЭП3Д','ЭП2ДМ','ЭГ2Тв','Ласточка','ЭС104','ЭВС1','ЭП1','ЭП1М','ЭП2К','ЭП20','2ЭС4К','Ермак','2ЭС6','2ЭС10','2ТЭ25КМ','ТЭП70БС','ТЭМ18ДМ']
fig,axs=plt.subplots(1,2,figsize=(11,6.6))
summary={}
for ax,name,model in zip(axs,['t-SNE','UMAP'],[TSNE(perplexity=30,random_state=137,init='pca'),umap.UMAP(n_neighbors=15,min_dist=.15,random_state=137,n_jobs=1)]):
    z=model.fit_transform(x)
    summary[name]=dict(trustworthiness=float(trustworthiness(x,z,n_neighbors=10)),silhouette=float(silhouette_score(z,y)))
    np.savetxt(root/'results'/(name+'.csv'),np.column_stack([[r['id'] for r in rows],y,z]),fmt=['%d','%d','%.6f','%.6f'],delimiter=',',header='id,group,x,y',comments='')
    for i,k in enumerate(labels):
        a=z[y==i]
        col=plt.get_cmap('tab20')(i%20) if i<20 else ['#781c77','#38aa8c','#9e5214','#102c60'][i-20]
        ax.scatter(*a.T,s=21,color=col,label=str(i+1)+'  '+k,alpha=.86)
        ax.text(*np.median(a,axis=0),str(i+1),fontsize=8,ha='center',va='center',bbox=dict(boxstyle='circle,pad=.15',fc='white',ec=col,lw=1))
    ax.set_xticks([]);ax.set_yticks([]);ax.set_title(name,fontsize=15)
    for s in ax.spines.values():s.set_color('#aec5ce')
axs[0].legend(loc='upper left',bbox_to_anchor=(-.05,-.03),ncol=5,fontsize=10,frameon=False,handletextpad=.1,columnspacing=1.05)
fig.subplots_adjust(left=.01,right=.99,top=.93,bottom=.30,wspace=.04)
fig.savefig(root/'docs/images/projection.png',dpi=180,bbox_inches='tight',pad_inches=.05)
print(summary)
(root/'results/projection.json').write_text(json.dumps(summary,indent=2))
