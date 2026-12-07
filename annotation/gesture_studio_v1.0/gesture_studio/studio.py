"""Japanese desktop launcher; computation runs in separate processes."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import subprocess,sys,threading,queue,time,os
from pathlib import Path
from core import read_json

BASE=Path(__file__).resolve().parent
class Studio:
    def __init__(self,r):
        self.r=r;r.title('Gesture Studio 1.0 | MediaPipe Controller');r.geometry('1080x790');r.minsize(850,680);self.proc=None;self.annotator=None;self.events=queue.Queue();self.v={};self.check={}
        ttk.Style().theme_use('clam'); ttk.Style().configure('TButton',padding=5); top=ttk.Frame(r,padding=12);top.pack(fill='x');ttk.Label(top,text='Gesture Studio',font=('TkDefaultFont',22,'bold')).pack(side='left');ttk.Label(top,text='  録画 → ラベル → 学習 → 推論',font=('TkDefaultFont',11)).pack(side='left'); self.status=tk.StringVar(value='準備完了');ttk.Label(top,textvariable=self.status).pack(side='right')
        self.nb=ttk.Notebook(r);self.nb.pack(fill='both',expand=True,padx=12)
        rec=self.tab('1. 録画 / 取込','カメラ映像とランドマークをフレーム単位で同期保存します。録画窓で Q / Esc を押して保存終了。'); self.field(rec,'root','セッション保存先',str(BASE/'datasets'/'recordings'),'dir');self.field(rec,'model','Hand Landmarker モデル',str(BASE/'models'/'hand_landmarker.task'),'file');self.field(rec,'camera','カメラ番号','0');self.field(rec,'person','被験者 ID','self');self.field(rec,'group','撮影グループ ID（空欄なら自動）',''); self.flag(rec,'mirror','画像を左右反転');self.flag(rec,'swap','MediaPipeの左右判定を交換');self.action(rec,'公式モデルを取得',self.download);self.action(rec,'カメラ録画を開始',lambda:self.record(None));self.action(rec,'既存動画を取り込む（画面録画にも対応）',self.import_video);self.hint(rec,'開始前に片手ずつ映し、骨格の L / R が実際の手と一致するか確認してください。分割した同じ動画・同じ撮影は同じグループ ID にします。')
        ann=self.tab('2. ラベリング','動画と骨格を表示し、左手・右手・両手を個別に範囲指定して保存します。');self.field(ann,'session','対象セッション','','dir');self.action(ann,'ラベリング画面を開く',self.annotate);self.hint(ann,'Unlabeled＝未確認、Ignore＝除外、Not detected＝検出なし、Other＝対象ポーズ以外。入力欄で独自ラベルも追加できます。')
        ds=self.tab('3. データセット','ラベル済みセッションを結合し、片手63次元・両手126次元のデータを生成します。');self.field(ds,'dataset','新規データセット出力先',str(BASE/'datasets'/'processed'),'newdir');self.field(ds,'stride','フレーム間引き間隔','3');self.action(ds,'データセット生成',self.build);self.action(ds,'データセット集計を表示',lambda:self.show_json(Path(self.get('dataset'))/'dataset.json'))
        tr=self.tab('4. 学習 / 評価','CPUでMLPを学習し、グループ別の評価・混同行列・学習曲線を保存します。各クラス3グループ以上必要。');self.field(tr,'trainroot','学習結果の親フォルダ',str(BASE/'models'/'trained'),'newdir');self.field(tr,'epochs','最大エポック','100');self.flag(tr,'augment','軽い回転・ノイズ拡張（方向に意味がある場合はOFF）');self.action(tr,'片手モデルを学習',lambda:self.train('single'));self.action(tr,'両手モデルを学習',lambda:self.train('double'));self.action(tr,'評価 JSON を表示',self.eval_report);self.action(tr,'評価画像を開く',self.eval_plot)
        ai=self.tab('5. AI候補','学習済みモデルから候補を作成します。既存ラベルは上書きせず、人間が承認してから学習に使用します。');self.field(ai,'single','片手モデルフォルダ','','dir');self.field(ai,'double','両手モデルフォルダ','','dir');self.field(ai,'threshold','信頼度しきい値','0.85');self.action(ai,'対象セッションのAI候補を生成',self.suggest);self.hint(ai,'タブ2で候補を読み込み、各フレームを確認してから範囲承認してください。')
        li=self.tab('6. リアルタイム推論','カメラで左右・両手の認識結果を表示します。ハードウェアには接続しません。');self.field(li,'stable','連続認識フレーム数','5');self.field(li,'jsonl','推論ログ出力（任意、新規ファイル）','','save');self.action(li,'リアルタイムテスト開始',self.live);self.hint(li,'モデル・信頼度はタブ5、カメラ番号・反転設定はタブ1を参照します。画面内で Q / Esc を押して終了してください。')
        bar=ttk.Frame(r,padding=(12,8));bar.pack(fill='x');ttk.Label(bar,text='実行ログ').pack(side='left');ttk.Button(bar,text='ログ消去',command=lambda:self.log.delete('1.0','end')).pack(side='right');ttk.Button(bar,text='処理を強制停止',command=self.stop).pack(side='right',padx=5)
        self.log=tk.Text(r,height=12,wrap='word',font=('Consolas',10));self.log.pack(fill='both',padx=12,pady=(0,12));self.r.after(100,self.poll);r.protocol('WM_DELETE_WINDOW',self.close)
    def tab(self,title,desc):
        f=ttk.Frame(self.nb,padding=12);self.nb.add(f,text=title);ttk.Label(f,text=desc,wraplength=900).pack(anchor='w',pady=(0,12));return f
    def field(self,f,key,label,default,mode=None):
        row=ttk.Frame(f);row.pack(fill='x',pady=3);ttk.Label(row,text=label,width=37).pack(side='left');v=tk.StringVar(value=default);self.v[key]=v;ttk.Entry(row,textvariable=v).pack(side='left',fill='x',expand=True)
        if mode:ttk.Button(row,text='参照',command=lambda:self.browse(key,mode)).pack(side='left',padx=4)
    def browse(self,key,mode):
        if mode=='dir':p=filedialog.askdirectory()
        elif mode in ('save','newdir'):p=filedialog.asksaveasfilename(title='新規ファイル名 / フォルダ名',confirmoverwrite=False)
        else:p=filedialog.askopenfilename()
        if p:self.v[key].set(p)
    def flag(self,f,key,label):
        v=tk.BooleanVar(value=False);self.check[key]=v;ttk.Checkbutton(f,text=label,variable=v).pack(anchor='w')
    def hint(self,f,s):ttk.Label(f,text=s,wraplength=850,foreground='#555').pack(anchor='w',pady=6)
    def action(self,f,label,fn):ttk.Button(f,text=label,command=lambda:self.safe(fn)).pack(anchor='w',pady=3)
    def safe(self,fn):
        try:fn()
        except Exception as ex:messagebox.showerror('エラー',str(ex))
    def get(self,k):return self.v[k].get().strip()
    def need(self,k):
        v=self.get(k)
        if not v:raise ValueError(k+' を入力してください')
        return v
    def launch(self,*args):
        if self.proc is not None:raise RuntimeError('別の処理が実行中です')
        cmd=[sys.executable,'-u',str(BASE/'cli.py'),*map(str,args)];env=dict(os.environ,PYTHONIOENCODING='utf-8');self.log.insert('end','\n> '+subprocess.list2cmdline(cmd)+'\n');self.status.set('処理中');self.proc=subprocess.Popen(cmd,cwd=BASE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env);proc=self.proc
        def reader():
            for line in proc.stdout:self.events.put(('log',line))
            self.events.put(('exit',proc.wait()))
        threading.Thread(target=reader,daemon=True).start()
    def poll(self):
        while True:
            try:kind,data=self.events.get_nowait()
            except queue.Empty:break
            if kind=='log':self.log.insert('end',data)
            else:self.proc=None;self.status.set('完了' if data==0 else f'終了コード {data}');self.log.insert('end',f'\n[Exit {data}]\n')
            self.log.see('end')
        self.r.after(100,self.poll)
    def download(self):self.launch('download','--model',self.need('model'))
    def flags(self):return [f'--{k}' for k in ('swap','mirror') if self.check[k].get()]
    def record(self,source):
        args=['record','--root',self.need('root'),'--model',self.need('model'),'--camera',self.need('camera'),'--person',self.need('person'),*self.flags()]
        if self.get('group'):args+=['--group',self.get('group')]
        if source:args+=['--source',source,'--no-preview']
        self.launch(*args)
    def import_video(self):
        p=filedialog.askopenfilename(filetypes=[('Video','*.mp4 *.avi *.mov *.mkv *.webm'),('All','*')]);
        if p:self.record(p)
    def annotate(self):
        p=self.get('session') or filedialog.askdirectory(initialdir=self.get('root'))
        if not p:return
        if self.annotator and self.annotator.poll() is None:raise RuntimeError('ラベリング画面がすでに開いています')
        self.v['session'].set(p);self.annotator=subprocess.Popen([sys.executable,str(BASE/'annotate.py'),p],cwd=BASE)
    def build(self):self.launch('build','--root',self.need('root'),'--output',self.need('dataset'),'--stride',self.need('stride'))
    def train(self,kind):
        dest=Path(self.need('trainroot'))/(kind+'_'+time.strftime('%Y%m%d_%H%M%S'));self.launch('train','--dataset',self.need('dataset'),'--output',str(dest),'--kind',kind,'--epochs',self.need('epochs'),*(['--augmentation'] if self.check['augment'].get() else []));self.v['single' if kind=='single' else 'double'].set(str(dest))
    def models(self):
        a=[]
        for k in ('single','double'):
            if self.get(k):a.extend([f'--{k}-model',self.get(k)])
        if not a:raise ValueError('少なくとも1つの学習済みモデルを指定してください')
        return a
    def suggest(self):self.launch('suggest','--session',self.need('session'),*self.models(),'--threshold',self.need('threshold'))
    def live(self):self.launch('live','--model',self.need('model'),*self.models(),'--camera',self.need('camera'),'--threshold',self.need('threshold'),'--stable-frames',self.need('stable'),*self.flags(),*(['--output',self.get('jsonl')] if self.get('jsonl') else []))
    def show_json(self,p):
        import json
        self.log.insert('end',json.dumps(read_json(p),ensure_ascii=False,indent=2)+'\n');self.log.see('end')
    def eval_report(self):
        p=filedialog.askopenfilename(initialdir=self.get('trainroot'),filetypes=[('Evaluation','evaluation.json'),('JSON','*.json')]);
        if p:self.show_json(Path(p))
    def eval_plot(self):
        p=filedialog.askopenfilename(initialdir=self.get('trainroot'),filetypes=[('PNG','*.png')]);
        if p:
            from PIL import Image,ImageTk
            w=tk.Toplevel(self.r);w.title(Path(p).name);img=Image.open(p);img.thumbnail((900,700));w.photo=ImageTk.PhotoImage(img);ttk.Label(w,image=w.photo).pack()
    def stop(self):
        if self.proc and self.proc.poll() is None and messagebox.askyesno('確認','強制停止しますか？録画中はセッション未完成になります。録画は Q / Esc で終了することを推奨します。'):self.proc.terminate()
    def close(self):
        if self.proc and self.proc.poll() is None:messagebox.showwarning('実行中','処理を終了してから閉じてください');return
        if self.annotator and self.annotator.poll() is None:messagebox.showwarning('実行中','先にラベリング画面を閉じてください');return
        self.r.destroy()
if __name__=='__main__':
    root=tk.Tk();Studio(root);root.mainloop()
