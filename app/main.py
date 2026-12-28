"""TrainCV desktop and batch interface. All processing is local."""
import argparse, csv, json, queue, threading
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageTk
from inference import Final, read, ASSETS, CLASSES, open_rgb
from display_focus import outlined, backmap, heatmap

LABEL = dict(accept='Принято', unknown='Низкая уверенность', review='Проверить вручную',
             no_detection='Поезд не найден')
VIDEO = {'.mp4','.avi','.mov','.mkv','.webm','.m4v'}
RULE = read(ASSETS/'rule.json')

def classify(model, rgb, rule):
    row, base, p, status = model.predict(rgb, rule)
    visual = int(base['scores'].argmax())
    hit = row['hit']
    used = bool(hit and rule['bonus'] and hit['score'] >= rule['min_score'])
    result = dict(status=status, prediction=CLASSES[p.argmax()], visual=CLASSES[visual],
                  top3=[dict(group=CLASSES[i], score=float(p[i])) for i in np.argsort(-p)[:3]],
                  mask=row['valid'], ocr=hit, used=used)
    return result, base, p

def panels(rgb, base):
    im = Image.fromarray(rgb)
    im.thumbnail((1400,950))
    h = backmap(base['meta'],base['planes'],int(base['scores'].argmax()),out=192)
    return [outlined(im,base['meta'],base['mask']), heatmap(im,h),
            Image.fromarray(np.concatenate(base['pics'],axis=1)), im]

def movie(model, path, rule, interval=1., progress=lambda n: None):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not (0 < fps < 10000 and interval > 0):
            raise ValueError('Не удалось прочитать видео или частоту кадров.')
        n, samples, votes = 0, [], []
        while cap.grab():
            if n == round(len(samples)*max(1,fps*interval)):
                ok, bgr = cap.retrieve()
                if not ok: raise ValueError('Кадр повреждён')
                r, _, p = classify(model,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),rule)
                samples.append(dict(second=round(n/fps,3),status=r['status'],group=r['prediction'],
                                    score=r['top3'][0]['score'],visual=r['visual'],ocr_used=r['used']))
                if r['status']=='accept': votes.append(p)
                progress(len(samples))
            n += 1
        if not samples: raise ValueError('Нет декодированных кадров')
        avg = np.mean(votes,axis=0) if votes else None
        return dict(prediction=CLASSES[avg.argmax()] if votes else None, accepted=len(votes),
                    frames=len(samples), samples=samples)
    finally:
        cap.release()

def write_frames(result, dest):
    with open(dest,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result['samples'][0],delimiter=';')
        writer.writeheader()
        writer.writerows(result['samples'])

def desktop():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    win=tk.Tk()
    win.title('TrainCV   •   24 группы подвижного состава')
    win.geometry('1090x735')
    win.minsize(890,570)
    BG, FG, GREEN, MUTED = '#102533','#f3f8fa','#64e3c3','#b7cdd5'
    win.configure(bg=BG)
    def label(parent, text='', size=11, color=FG, bold=False):
        return tk.Label(parent,text=text,bg=BG,fg=color,font=('Segoe UI',size,'bold' if bold else 'normal'),
                        anchor='w',justify='left')
    def button(parent, text, cmd):
        return tk.Button(parent,text=text,font=('Segoe UI',11,'bold'),relief='flat',bd=0,padx=12,pady=6,
                         bg=GREEN,fg=BG,activebackground='white',command=cmd,cursor='hand2')
    top=tk.Frame(win,bg=BG)
    top.pack(fill='x',padx=20,pady=(15,10))
    label(top,'TrainCV',21,GREEN,True).pack(side='left',padx=(0,22))
    ocr=tk.BooleanVar(value=True)
    enabled=tk.Checkbutton(top,text='Читать маркировку',variable=ocr,bg=BG,fg=FG,selectcolor=BG,
                           activebackground=BG,activeforeground=GREEN,font=('Segoe UI',11))
    enabled.pack(side='right')
    headline=label(win,'Откройте фото или видео с одним составом',17,FG,True)
    headline.pack(fill='x',padx=20)
    details=label(win,'Все вычисления выполняются на этом компьютере.',11,MUTED)
    details.pack(fill='x',padx=20,pady=(4,9))
    bar=tk.Frame(win,bg=BG)
    bar.pack(fill='x',padx=20)
    view=tk.IntVar(value=0)
    state=dict(images=[],path=None,busy=False,video=None)
    def draw(event=None):
        canvas.delete('all')
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if not state['images'] or min(w,h)<3: return
        im=state['images'][view.get()]
        s=min(w/im.width,h/im.height)
        canvas.picture=ImageTk.PhotoImage(im.resize((max(1,int(s*im.width)),max(1,int(s*im.height))),Image.Resampling.LANCZOS))
        canvas.create_image(w//2,h//2,image=canvas.picture)
    for i,title in enumerate(['Маска и кабина','Grad-CAM','Входы модели','Оригинал']):
        tk.Radiobutton(bar,text=title,value=i,variable=view,command=draw,indicatoron=0,
                       bg='#264454',fg=FG,selectcolor='#067466',activebackground='#345b6c',
                       activeforeground=FG,font=('Segoe UI',10),relief='flat',bd=0,padx=11,pady=5).pack(side='left',padx=(0,3))
    def save():
        v=state['video']
        if not v and not state['images']:return
        path=filedialog.asksaveasfilename(defaultextension='.csv' if v else '.png',filetypes=[('CSV','*.csv')] if v else [('PNG','*.png')])
        if path:
            if v:write_frames(v,path)
            else:state['images'][view.get()].save(path)
    export=button(bar,'Сохранить',save)
    export.pack(side='right')
    info=label(win,'Grad-CAM показывает визуальный ответ до OCR. Для незнакомых серий возможны уверенные ошибки.',10,MUTED)
    info.pack(side='bottom',fill='x',padx=20,pady=(5,12))
    ranking=label(win,'',11,GREEN,True)
    ranking.pack(side='bottom',fill='x',padx=20,pady=(6,0))
    canvas=tk.Canvas(win,bg='#091924',highlightthickness=0)
    canvas.pack(fill='both',expand=True,padx=20,pady=(10,0))
    canvas.bind('<Configure>',draw)
    messages=queue.Queue()
    def worker(path, use):
        try:
            if 'model' not in state:state['model']=Final()
            m=state['model']
            rule=dict(RULE,bonus=RULE['bonus'] if use else 0)
            if path.suffix.lower() in VIDEO:
                messages.put(('video',movie(m,path,rule,progress=lambda n:messages.put(('step',n)))))
            else:
                rgb=open_rgb(path)
                result,base,_=classify(m,rgb,rule)
                messages.put(('photo',(result,panels(rgb,base))))
        except Exception as e:messages.put(('error',str(e)))
    def start(path=None):
        if state['busy'] or not path:return
        state.update(path=Path(path),busy=True,images=[],video=None)
        draw()
        for b in (pick,enabled,export):b.configure(state='disabled')
        headline.configure(text='Анализируем…')
        details.configure(text=Path(path).name)
        ranking.configure(text='')
        threading.Thread(target=worker,args=(Path(path),ocr.get()),daemon=True).start()
    def finish():
        while not messages.empty():
            kind,data=messages.get()
            if kind=='step':
                headline.configure(text=f'Видео   •   обработано кадров {data}')
                continue
            state['busy']=False
            for b in (pick,enabled,export):b.configure(state='normal')
            if kind=='error':
                headline.configure(text='Не удалось обработать файл')
                messagebox.showerror('TrainCV',data)
            elif kind=='video':
                state['video']=data
                headline.configure(text=data['prediction'] or 'Нет принятых кадров')
                details.configure(text=f"Принято {data['accepted']} из {data['frames']} кадров. Шаг 1 с. Сохраните таблицу CSV.")
                canvas.create_text(canvas.winfo_width()//2,canvas.winfo_height()//2,fill=GREEN,
                                   font=('Segoe UI',17),text='Видео   •   средняя оценка по принятым кадрам')
            else:
                r,state['images']=data
                guess=r['prediction'] if r['status']=='accept' else 'Гипотеза   '+r['prediction']
                headline.configure(text=LABEL[r['status']]+'    /    '+guess)
                hit=r['ocr']
                line='OCR выключен' if not ocr.get() else 'Маркировка не распознана'
                if hit:
                    line=f"OCR   {hit['raw']} → {hit['series']}"+('   •   учтено' if r['used'] else '   •   ниже порога')
                details.configure(text='Визуально   '+r['visual']+'    /    '+line+('' if r['mask'] else '   •   без маски'))
                ranking.configure(text='      '.join(f"{i}. {item['group']}   {item['score']:.1%}" for i,item in enumerate(r['top3'],1)),wraplength=win.winfo_width()-44)
                draw()
        win.after(60,finish)
    pick=button(top,'Открыть файл',lambda:start(filedialog.askopenfilename(filetypes=[
        ('Фото и видео','*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv *.webm *.m4v'),('Все файлы','*.*')])))
    pick.pack(side='left')
    enabled.configure(command=lambda:start(state['path']))
    finish()
    win.mainloop()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file',nargs='?',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--no-ocr',action='store_true')
    parser.add_argument('--interval',type=float,default=1.)
    parser.add_argument('--cam',type=Path)
    args=parser.parse_args()
    if not args.file:desktop()
    else:
        model=Final()
        rule=dict(RULE,bonus=0 if args.no_ocr else RULE['bonus'])
        if args.file.suffix.lower() in VIDEO:
            result=movie(model,args.file,rule,args.interval)
        else:
            rgb=open_rgb(args.file)
            result,base,_=classify(model,rgb,rule)
            if args.cam:panels(rgb,base)[1].save(args.cam)
        text=json.dumps(result,ensure_ascii=False,indent=2)
        if args.output:args.output.write_text(text,encoding='utf-8')
        else:print(text)
