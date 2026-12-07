"""Frame-range annotation UI, with independent tracks and optional proposals."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
import csv, sys
import cv2
from PIL import Image,ImageTk
from core import *
from capture import overlay

class Annotator:
    def __init__(self,root,path=None):
        self.root=root; root.title('Gesture Studio | Annotator'); root.geometry('1120x820'); root.minsize(800,650)
        self.cap=None; self.path=None; self.n=0; self.frame=0; self.play=False; self.undo=[]; self.redo=[]; self.dirty=False; self.job=None; self.proposals=None; self.loading=False; self.img=None; self.runs={}
        ttk.Style().theme_use('clam'); ttk.Style().configure('TButton',padding=4)
        self.overlay=tk.BooleanVar(value=True); self.status=tk.StringVar(value='セッションを開いてください'); self.current=tk.StringVar(); self.suggest=tk.StringVar(); self.progress=tk.StringVar()
        top=ttk.Frame(root,padding=6); top.pack(fill='x')
        for name,fn in [('セッションを開く',self.open),('保存 Ctrl+S',self.save),('CSV出力',self.export),('元に戻す',self.revert),('やり直す',self.forward),('AI候補読込',self.load_suggestions)]: ttk.Button(top,text=name,command=fn).pack(side='left',padx=2)
        ttk.Checkbutton(top,text='骨格表示',variable=self.overlay,command=self.render).pack(side='right')
        self.view=ttk.Label(root,anchor='center'); self.view.pack(fill='both',expand=True); self.view.bind('<Configure>',lambda e:self.render())
        ttk.Label(root,textvariable=self.status).pack(); self.slider=tk.Scale(root,from_=0,to=0,orient='horizontal',showvalue=False,command=self.slider_seek); self.slider.pack(fill='x',padx=10)
        self.timeline=tk.Canvas(root,height=84,bg='#f4f4f4',highlightthickness=0); self.timeline.pack(fill='x',padx=10); self.timeline.bind('<Configure>',lambda e:self.draw()); self.timeline.bind('<Button-1>',self.click_timeline)
        bar=ttk.Frame(root,padding=3); bar.pack()
        for name,fn in [('−10',lambda:self.seek(self.frame-10)),('−1',lambda:self.seek(self.frame-1)),('再生 / 停止',self.toggle),('+1',lambda:self.seek(self.frame+1)),('+10',lambda:self.seek(self.frame+10)),('未ラベルへ',self.next_unlabeled),('AI低信頼へ',self.next_uncertain)]: ttk.Button(bar,text=name,command=fn).pack(side='left',padx=2)
        self.start=tk.StringVar(value='0'); self.end=tk.StringVar(value='0'); bar=ttk.Frame(root,padding=3); bar.pack()
        for title,var in [('開始 [',self.start),('終了 ]',self.end)]:
            ttk.Label(bar,text=title).pack(side='left'); ttk.Entry(bar,textvariable=var,width=9).pack(side='left'); ttk.Button(bar,text='現在位置',command=lambda v=var:v.set(str(self.frame))).pack(side='left',padx=(2,12))
        ttk.Button(bar,text='現在の1フレーム',command=self.set_current_range).pack(side='left')
        bar=ttk.Frame(root,padding=4); bar.pack(); self.vars=[]; self.enabled=[]; self.combos=[]
        for t in TRACKS:
            v=tk.StringVar(value='Other'); en=tk.BooleanVar(value=True); self.vars.append(v); self.enabled.append(en); ttk.Checkbutton(bar,text={'left':'左','right':'右','both':'両手'}[t],variable=en).pack(side='left'); cb=ttk.Combobox(bar,textvariable=v,values=['Unlabeled','Ignore','Not detected']+DEFAULTS[t],width=14); cb.pack(side='left',padx=(0,8)); self.combos.append(cb)
        ttk.Button(bar,text='範囲適用',command=self.apply).pack(side='left'); ttk.Button(bar,text='候補を範囲承認',command=self.accept).pack(side='left',padx=3)
        for v in (self.current,self.suggest,self.progress): ttk.Label(root,textvariable=v).pack(pady=1)
        root.bind('<Control-s>',lambda e:self.save()); root.bind('<Control-z>',lambda e:self.revert()); root.bind('<Control-y>',lambda e:self.forward()); root.bind('<Left>',lambda e:self.key_seek(e,-1)); root.bind('<Right>',lambda e:self.key_seek(e,1)); root.bind('<space>',self.key_play); root.bind('<bracketleft>',lambda e:self.mark(e,self.start)); root.bind('<bracketright>',lambda e:self.mark(e,self.end)); root.protocol('WM_DELETE_WINDOW',self.close)
        if path: self.open(path)
    def editing(self,e): return isinstance(e.widget,(tk.Entry,ttk.Entry,ttk.Combobox,tk.Text))
    def key_seek(self,e,delta):
        if not self.editing(e): self.seek(self.frame+delta); return 'break'
    def key_play(self,e):
        if not self.editing(e) and not isinstance(e.widget,ttk.Button): self.toggle(); return 'break'
    def mark(self,e,v):
        if not self.editing(e): v.set(str(self.frame)); return 'break'
    def set_current_range(self): self.start.set(str(self.frame)); self.end.set(str(self.frame))
    def guard(self):
        if not self.dirty:return True
        ans=messagebox.askyesnocancel('未保存','変更を保存しますか？',parent=self.root)
        return False if ans is None else (self.save() if ans else True)
    def open(self,path=None):
        if not self.guard():return
        path=path or filedialog.askdirectory(title='metadata.json があるセッションフォルダ');
        if not path:return
        cap=None
        try:
            p=Path(path); m,a=load_session(p); labels=validate_labels(read_json(p/'annotations.json'),m) if (p/'annotations.json').exists() else empty_labels(m['frame_count']); cap=cv2.VideoCapture(str(p/'raw.mp4'))
            if not cap.isOpened():raise ValueError('Cannot open video')
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=m['frame_count']:raise ValueError('Video frame count mismatch')
        except Exception as ex:
            if cap:cap.release()
            messagebox.showerror('Open failed',str(ex));return
        self.stop();
        if self.cap:self.cap.release()
        self.cap=cap; self.path=p; self.meta=m; self.data=a; self.n=m['frame_count']; self.labels=labels; self.undo=[]; self.redo=[]; self.proposals=None; self.dirty=False; self.img=None; self.slider.config(to=self.n-1); self.start.set('0'); self.end.set('0'); self.rebuild(); self.seek(0); self.refresh_options()
    def slider_seek(self,value):
        if not self.loading and int(float(value))!=self.frame:self.seek(value)
    def seek(self,value):
        if not self.cap:return
        i=max(0,min(self.n-1,int(float(value))))
        if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))!=i and not self.cap.set(cv2.CAP_PROP_POS_FRAMES,i): self.stop(); self.status.set('Seek failed');return
        ok,img=self.cap.read()
        if not ok or abs(self.cap.get(cv2.CAP_PROP_POS_FRAMES)-(i+1))>.5:self.stop();self.status.set(f'Cannot verify frame {i}');return
        self.frame=i; self.img=img; self.loading=True; self.slider.set(i); self.loading=False; self.render(); self.refresh()
    def render(self):
        if self.img is None:return
        img=self.img
        if self.overlay.get():img=overlay(img,self.data['points'][self.frame],self.data['present'][self.frame])
        h,w=img.shape[:2]; scale=min(max(100,self.view.winfo_width()-8)/w,max(100,self.view.winfo_height()-8)/h,3.0); img=cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale)))); self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))); self.view.config(image=self.photo)
    def refresh_options(self):
        for t,cb in zip(TRACKS,self.combos):cb['values']=list(dict.fromkeys(['Unlabeled','Ignore','Not detected']+DEFAULTS[t]+sorted(set(self.labels[t]))))
    def rebuild(self):
        self.runs={}; counts=[]
        for t in TRACKS:
            arr=self.labels[t]; a=0; runs=[]
            for b in range(1,len(arr)+1):
                if b==len(arr) or arr[b]!=arr[a]:runs.append((a,b,arr[a]));a=b
            self.runs[t]=runs; counts.append(f'{t} {sum(v!="Unlabeled" for v in arr)}/{self.n}')
        self.progress.set('ラベル済み: '+' | '.join(counts)); self.draw()
    def refresh(self):
        self.status.set(f'{self.path.name} | Frame {self.frame}/{self.n-1} | {self.data["timestamp_ms"][self.frame]/1000:.3f}s'+(' | 未保存' if self.dirty else '')); self.current.set('現在: '+' | '.join(f'{t}: {self.labels[t][self.frame]}' for t in TRACKS)+' | 検出: '+str(self.data['present'][self.frame].tolist())); self.suggest.set('AI候補: '+' | '.join(f'{t}: {self.proposals["labels"][t][self.frame]} ({self.proposals["confidence"][t][self.frame]:.2f})' for t in TRACKS) if self.proposals else 'AI候補なし'); self.draw_cursor()
    def draw(self):
        c=self.timeline;c.delete('all');w=max(1,c.winfo_width()-75)
        if not self.n:return
        for j,t in enumerate(TRACKS):
            y=5+j*26;c.create_text(5,y+10,text=t,anchor='w'); c.create_rectangle(65,y,65+w,y+20,fill='#ddd',outline='')
            for a,b,label in self.runs[t]:
                if label=='Unlabeled':continue
                palette=['#4b79b7','#278879','#875cb2','#b36c32','#4967a0','#a65373','#667d48','#755ba2']; color='#b9bec5' if label in EXCLUDED or label=='Other' else palette[int(hashlib.sha256(label.encode()).hexdigest()[:8],16)%len(palette)]; x1=65+w*a/self.n;x2=65+w*b/self.n;c.create_rectangle(x1,y,x2,y+20,fill=color,outline='')
                if x2-x1>len(label)*7+8:c.create_text((x1+x2)/2,y+10,text=label,fill='white' if sum(bytes.fromhex(color[1:].ljust(6,'a')))<400 else 'black')
        self.draw_cursor()
    def draw_cursor(self):
        c=self.timeline;c.delete('cursor');w=max(1,c.winfo_width()-75)
        if self.n:
            x=65+w*self.frame/max(1,self.n-1);c.create_line(x,0,x,84,fill='#e22',width=2,tags='cursor')
    def click_timeline(self,e): self.seek(round(max(0,min(1,(e.x-65)/max(1,self.timeline.winfo_width()-75)))*max(0,self.n-1)))
    def stop(self):
        self.play=False
        if self.job is not None:self.root.after_cancel(self.job);self.job=None
    def toggle(self):
        if not self.cap:return
        if self.play:self.stop()
        else:self.play=True;self.tick()
    def tick(self):
        self.job=None
        if not self.play or self.frame>=self.n-1:self.stop();return
        self.seek(self.frame+1)
        if self.play:self.job=self.root.after(max(1,round(1000/self.meta['fps'])),self.tick)
    def next_unlabeled(self):
        if not self.n:return
        for i in range(self.frame+1,self.n):
            if any(en.get() and self.labels[t][i]=='Unlabeled' for t,en in zip(TRACKS,self.enabled)):self.seek(i);return
        messagebox.showinfo('Info','以降に未ラベル区間はありません')
    def next_uncertain(self):
        if not self.proposals:return messagebox.showinfo('Info','先にAI候補を読み込んでください')
        for i in range(self.frame+1,self.n):
            if any(en.get() and self.labels[t][i]=='Unlabeled' and self.proposals['labels'][t][i]=='Unlabeled' and self.proposals['confidence'][t][i]>0 for t,en in zip(TRACKS,self.enabled)):self.seek(i);return
        messagebox.showinfo('Info','以降に低信頼の未ラベル候補はありません')
    def range(self):
        if not self.n:return None
        try:
            a,b=int(self.start.get()),int(self.end.get())
            if not 0<=a<=b<self.n:raise ValueError
            return a,b
        except ValueError:messagebox.showerror('Error','フレーム範囲が不正です');return None
    def commit(self,changes):
        if not changes:return
        for t,a,b,old,new in changes:self.labels[t][a:b+1]=new
        self.undo.append(changes); self.redo.clear(); self.dirty=True; self.rebuild(); self.refresh();self.refresh_options()
    def apply(self):
        r=self.range()
        if r is None:return
        a,b=r; changes=[]
        for t,v,en in zip(TRACKS,self.vars,self.enabled):
            if en.get():
                label=v.get().strip()
                if not label:messagebox.showerror('Error','ラベルが空です');return
                changes.append((t,a,b,self.labels[t][a:b+1],[label]*(b-a+1)))
        self.commit(changes)
    def revert(self):
        if self.undo:
            c=self.undo.pop();self.redo.append(c)
            for t,a,b,old,new in c:self.labels[t][a:b+1]=old
            self.dirty=True;self.rebuild();self.refresh()
    def forward(self):
        if self.redo:
            c=self.redo.pop();self.undo.append(c)
            for t,a,b,old,new in c:self.labels[t][a:b+1]=new
            self.dirty=True;self.rebuild();self.refresh()
    def load_suggestions(self):
        if not self.n:return
        try:
            d=read_json(self.path/'suggestions.json');validate_labels(d,self.meta)
            if any(len(d['confidence'][t])!=self.n for t in TRACKS):raise ValueError('Invalid confidence data')
            self.proposals=d;self.refresh()
        except Exception as ex:messagebox.showerror('Error',str(ex))
    def accept(self):
        r=self.range()
        if r is None or self.proposals is None:return
        a,b=r
        if not messagebox.askyesno('確認','選択範囲の未ラベル部分にAI候補を適用しますか？候補を動画で確認してください。'):return
        changes=[]
        for t,en in zip(TRACKS,self.enabled):
            if en.get():
                old=self.labels[t][a:b+1]; new=[p if o=='Unlabeled' and usable(p) else o for o,p in zip(old,self.proposals['labels'][t][a:b+1])];changes.append((t,a,b,old,new))
        self.commit(changes)
    def save(self):
        if not self.n:return False
        try:write_json(self.path/'annotations.json',label_doc(self.meta,self.labels));self.dirty=False;self.refresh();return True
        except Exception as ex:messagebox.showerror('Save failed',str(ex));return False
    def export(self):
        if not self.n:return
        p=filedialog.asksaveasfilename(defaultextension='.csv',initialfile='labels.csv');
        if not p:return
        with open(p,'w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['frame_id','timestamp_ms','left_label','right_label','both_label','left_present','right_present']);w.writerows((i,self.data['timestamp_ms'][i],*(self.labels[t][i] for t in TRACKS),*self.data['present'][i]) for i in range(self.n))
    def close(self):
        if self.guard():
            self.stop()
            if self.cap:self.cap.release()
            self.root.destroy()
if __name__=='__main__':
    root=tk.Tk();Annotator(root,sys.argv[1] if len(sys.argv)>1 else None);root.mainloop()
