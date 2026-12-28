"""Figures for main.tex, including paired camera-distance diagnostics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import csv, json
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parents[1]
dest=root/'docs/images'
dest.mkdir(exist_ok=True,parents=True)
ink='#142e42'; teal='#006957'; pale='#e6f4f1'; brick='#984525'
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink})
fig,ax=plt.subplots(figsize=(10.7,7.7))
ax.set(xlim=(0,12),ylim=(0,10))
ax.axis('off')
def box(x,y,w,h,t,focus=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.015,rounding_size=0.09',
        fc=pale if focus else '#f2f5f8',ec=teal if focus else ink,lw=1.35))
    ax.text(x,y,t,ha='center',va='center',fontsize=12.4,color=teal if focus else ink,linespacing=1.4)
def arrow(x,y,a,b):
    ax.add_patch(FancyArrowPatch((x,y),(a,b),arrowstyle='-|>',mutation_scale=14,color=ink,lw=1.35))
box(6,9.37,7.3,1.08,'Входное фото  →  YOLO11n-seg, 448 × 320\nРамка и маска одного поезда',True)
box(2.1,7.52,3.98,1.05,'Область состава\nс подавлением фона')
box(8.15,7.52,7.2,1.05,'ResNet18   •   оценка центра и размера кабины\nпо фрагменту исходного снимка')
arrow(4,8.82,2.1,8.05);arrow(8.15,8.82,8.15,8.05)
box(2.1,5.62,3.98,1.20,'Состав, 224 × 224\nEfficientNet-B0\nи линейный слой')
box(6.23,5.62,3.73,1.20,'Кабина, 224 × 224\nEfficientNet-B0\nи линейный слой')
box(10.13,5.62,3.57,1.20,'Кабина в исходном\nразрешении\nPP-OCR и словарь')
for x in [2.1,6.23,10.13]:arrow(x,6.98,x,6.24)
box(4.1,3.64,6.93,1.04,'Визуальная оценка 24 групп\nСреднее калиброванных логитов',True)
arrow(2.1,5,2.1,4.18);arrow(6.23,5,6.23,4.18)
box(10.13,3.64,3.57,1.04,'Фильтр маркировки\nи порог 0,60')
arrow(10.13,5,10.13,4.18)
box(2.04,1.42,3.77,1.42,'Grad-CAM для\nвизуального ответа\nдо поправки OCR')
box(8.1,1.42,7.44,1.42,'Объединение оценок и проверка согласия\nТри гипотезы и статус решения\nПринять или передать на проверку',True)
arrow(2.04,3.1,2.04,2.15);arrow(6,3.1,6,2.15);arrow(10.13,3.1,10.13,2.15)
fig.savefig(dest/'scheme.png',dpi=205,bbox_inches='tight',pad_inches=.03)
fig,ax=plt.subplots(figsize=(10,4))
for j,(key,label,col) in enumerate([('test','740 фото',ink),('extra','500 фото',teal),('fresh','200 фото',brick)]):
    with (root/f'results/{key}.csv').open(encoding='utf-8-sig') as file:
        rows=list(csv.DictReader(file,delimiter=';'))
    result=[]
    for a,b in [(0,.05),(.05,1.01)]:
        r=[x for x in rows if a<=float(x['area'])<b]
        result.append((len(r),sum(x['true']!=x['prediction'] for x in r)))
    x=np.arange(2)+(j-1)*.255
    bar=ax.bar(x,[100*m/n for n,m in result],.224,label=label,color=col)
    ax.bar_label(bar,[f'{m} из {n}' for n,m in result],padding=4,fontsize=12)
ax.set_xticks([0,1],['Менее 5 % кадра или нет маски','От 5 % кадра'])
ax.set_ylabel('Доля ошибок, %')
ax.set_ylim(0,59)
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,loc='upper right',ncol=3,fontsize=11)
fig.savefig(dest/'size.png',dpi=185,bbox_inches='tight',pad_inches=.05)
fig,ax=plt.subplots(figsize=(10,4.2))
xl=['Обучение','Валидация','Тест']
labels=['РА1','РА2','РА3','ДТ1','ЭД2Т*','ЭД4М*','ЭТ2*','ЭП2Д*','ЭП2ДМ','ЭГ2Тв','Ласточка','ЭС104','ЭВС1','ЭП1','ЭП1М','ЭП2К','ЭП20','2ЭС4К','Ермак','2ЭС6','2ЭС10','2ТЭ25КМ','ТЭП70БС','ТЭМ18ДМ']
s=json.loads((root/'research/TrainCV_7000/clean.json').read_bytes())
start=np.zeros(24)
for k,name,col in zip(['train','val','test'],xl,[ink,'#64b5a2','#bf6836']):
    c=Counter(row['series'] for row in s['parts'][k])
    a=np.array([c[v] for v in s['classes']])
    ax.bar(np.arange(24),a,bottom=start,color=col,width=.75,label=name)
    start+=a
ax.set_xticks(np.arange(24),labels,rotation=59,ha='right',fontsize=11)
ax.set_ylabel('Количество фотографий')
ax.set_xlim(-.7,23.7)
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,loc='upper right',ncol=3,fontsize=11)
fig.savefig(dest/'balance.png',dpi=185,bbox_inches='tight',pad_inches=.04)
