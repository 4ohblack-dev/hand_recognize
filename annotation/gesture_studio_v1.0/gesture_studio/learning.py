"""Build grouped datasets, train CPU MLPs, evaluate, and predict."""
from pathlib import Path
from collections import Counter
import numpy as np
from core import *

def build(root,output,stride=3):
    if stride<1: raise ValueError('stride must be positive')
    rows={'single':[], 'double':[]}; seen=set(); sources=set(); hashes=set(); conventions=set(); report=[]
    for p in sorted(Path(root).iterdir()):
        if not p.is_dir() or p.name.startswith('.') or not (p/'annotations.json').exists(): continue
        m,a=load_session(p); labels=validate_labels(read_json(p/'annotations.json'),m)
        if m['video_sha256'] in seen: raise ValueError(f'Duplicate video: {p}')
        seen.add(m['video_sha256']); hashes.add(m['model_sha256']); conventions.add((bool(m.get('mirror')),bool(m.get('swap')))); counts=Counter()
        if m.get('source_sha256'):
            if m['source_sha256'] in sources: raise ValueError(f'Duplicate original source: {p}')
            sources.add(m['source_sha256'])
        for i in range(0,m['frame_count'],stride):
            xs=features(a['points'][i],a['present'][i],m['width'],m['height'])
            for t,x in zip(TRACKS,xs):
                y=labels[t][i].strip(); kind='double' if t=='both' else 'single'
                if usable(y) and x is not None:
                    rows[kind].append((x,y,m['group_id'],m['session_id'],i,t)); counts[kind]+=1
                elif usable(y): counts['missing_detection']+=1
        report.append(dict(session=p.name,counts=dict(counts)))
    if len(conventions)>1: raise ValueError('Use the same mirror/swap settings across recordings')
    if len(hashes)!=1: raise ValueError('Need annotated sessions from exactly one landmark model')
    if not any(rows.values()): raise ValueError('No usable samples')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    summary={}
    for kind,r in rows.items():
        if not r: continue
        x,y,g,s,f,t=zip(*r); save_npz(output/f'{kind}.npz',x=np.stack(x),y=np.array(y),group=np.array(g),session=np.array(s),frame=np.array(f),track=np.array(t))
        summary[kind]={'classes':dict(Counter(y)),'groups':len(set(g)),'samples':len(y)}
    write_json(output/'dataset.json',dict(feature_version=FEATURE_VERSION,model_sha256=hashes.pop(),stride=stride,mirror=next(iter(conventions))[0],swap=next(iter(conventions))[1],summary=summary,sessions=report)); print(summary,flush=True)

def group_split(y,groups,seed=42):
    """Try deterministic group partitions with all classes represented in each split."""
    unique=np.unique(groups); classes=set(y); rng=np.random.default_rng(seed)
    if len(unique)<3 or any(len(set(groups[y==c]))<3 for c in classes): raise ValueError('Each class needs at least 3 independent recording groups (train/validation/test)')
    n=len(unique); nv=max(1,round(n*.15)); nt=max(1,round(n*.15)); best=None; bestscore=float('inf')
    for _ in range(1500):
        u=rng.permutation(unique); idx=[np.flatnonzero(np.isin(groups,g)) for g in (u[nv+nt:],u[:nv],u[nv:nv+nt])]
        if any(set(y[a])!=classes for a in idx): continue
        score=sum(abs(len(a)/len(y)-r) for a,r in zip(idx,(.7,.15,.15)))
        if score<bestscore: best=idx; bestscore=score
        if score<.02: break
    if best is None: raise ValueError('No valid grouped split found; record more groups containing all classes')
    return best

def network(dim,nclass):
    from torch import nn
    h=128 if dim==63 else 256
    return nn.Sequential(nn.Linear(dim,h),nn.ReLU(),nn.Dropout(.2),nn.Linear(h,h//2),nn.ReLU(),nn.Dropout(.2),nn.Linear(h//2,nclass))

def augment(x,rng):
    # Mild image-plane rotation and noise; one rotation shared by both hands.
    p=x.reshape(-1,x.shape[-1]//3,3).copy(); theta=rng.uniform(-.12,.12,len(p)); c=np.cos(theta)[:,None]; s=np.sin(theta)[:,None]; a=p[:,:,0].copy(); b=p[:,:,1].copy(); p[:,:,0]=c*a-s*b; p[:,:,1]=s*a+c*b; p+=rng.normal(0,.005,p.shape).astype(np.float32); return p.reshape(x.shape)

def train(dataset,output,kind,epochs=100,seed=42,augmentation=False):
    import torch
    from sklearn.metrics import classification_report,confusion_matrix
    from torch.utils.data import TensorDataset,DataLoader
    from torch import nn
    if epochs<1: raise ValueError('epochs must be >=1')
    torch.manual_seed(seed); torch.set_num_threads(min(4,os.cpu_count() or 1)); rng=np.random.default_rng(seed)
    dataset=Path(dataset); output=Path(output); manifest=read_json(dataset/'dataset.json')
    if manifest['feature_version']!=FEATURE_VERSION: raise ValueError('Feature version mismatch')
    with np.load(dataset/f'{kind}.npz',allow_pickle=False) as d: x=d['x'].astype(np.float32); raw=d['y']; g=d['group']
    dim=63 if kind=='single' else 126
    if x.ndim!=2 or x.shape!=(len(raw),dim) or len(g)!=len(raw) or not np.isfinite(x).all(): raise ValueError('Invalid dataset')
    classes=sorted(set(raw));
    if len(classes)<2 or 'Other' not in classes: raise ValueError('Need at least two classes including Other')
    y=np.array([classes.index(v) for v in raw]); tr,va,te=group_split(y,g,seed)
    xt=x[tr]; yt=y[tr]
    if augmentation: xt=np.concatenate([xt,augment(xt,rng)]); yt=np.tile(yt,2)
    net=network(dim,len(classes)); opt=torch.optim.Adam(net.parameters(),lr=.001); weights=len(yt)/(len(classes)*np.bincount(yt,minlength=len(classes))); loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32)); loader=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    best=float('inf'); state=None; history=[]; stale=0
    for epoch in range(epochs):
        net.train(); running=0
        for xb,yb in loader:
            opt.zero_grad(); l=loss(net(xb),yb); l.backward(); opt.step(); running+=float(l.item())*len(xb)
        net.eval()
        with torch.no_grad(): vl=float(loss(net(torch.from_numpy(x[va])),torch.from_numpy(y[va])).item())
        history.append({'epoch':epoch+1,'train_loss':running/len(xt),'val_loss':vl}); print(f'{kind} {epoch+1}: train {running/len(xt):.4f} val {vl:.4f}',flush=True)
        if vl<best-1e-5: best=vl; state={k:v.detach().clone() for k,v in net.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=15: break
    if state is None: raise RuntimeError('Training did not produce a finite validation loss')
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): pred=net(torch.from_numpy(x[te])).argmax(1).numpy()
    metrics=classification_report(y[te],pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0); cm=confusion_matrix(y[te],pred,labels=list(range(len(classes))))
    output.mkdir(parents=True,exist_ok=False); save_npz(output/'weights.npz',**{k:v.numpy() for k,v in state.items()}); write_json(output/'model.json',dict(kind=kind,classes=classes,dim=dim,feature_version=FEATURE_VERSION,model_sha256=manifest['model_sha256'],seed=seed,augmentation=augmentation,mirror=manifest.get('mirror',False),swap=manifest.get('swap',False))); write_json(output/'evaluation.json',dict(metrics=metrics,confusion_matrix=cm.tolist(),classes=classes,history=history,split_groups={k:sorted(set(g[idx])) for k,idx in zip(('train','validation','test'),(tr,va,te))},split_samples={k:len(idx) for k,idx in zip(('train','validation','test'),(tr,va,te))}))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax); ax.set_xticks(range(len(classes)),classes,rotation=45,ha='right'); ax.set_yticks(range(len(classes)),classes); ax.set(xlabel='Predicted',ylabel='True',title=f'{kind} test confusion matrix');
    if len(classes)<=20:
        for i in range(len(classes)):
            for j in range(len(classes)): ax.text(j,i,int(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(output/'confusion.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot([r['train_loss'] for r in history],label='train'); ax.plot([r['val_loss'] for r in history],label='validation'); ax.set(xlabel='Epoch (zero-based)',ylabel='Weighted loss'); ax.legend(); fig.tight_layout(); fig.savefig(output/'loss.png',dpi=150); plt.close(fig); print('Test accuracy:',metrics['accuracy'],flush=True)

class Predictor:
    def __init__(self,path,expected_hash=None,kind=None):
        import torch
        self.torch=torch; path=Path(path); self.meta=read_json(path/'model.json'); m=self.meta
        if m['feature_version']!=FEATURE_VERSION or (expected_hash and m['model_sha256']!=expected_hash) or (kind and m['kind']!=kind): raise ValueError('Incompatible model')
        self.net=network(m['dim'],len(m['classes']))
        with np.load(path/'weights.npz',allow_pickle=False) as d: self.net.load_state_dict({k:torch.from_numpy(d[k]) for k in d.files})
        self.net.eval()
    def predict(self,x,threshold=.8):
        if x is None: return 'Not detected',0.
        with self.torch.no_grad(): p=self.net(self.torch.from_numpy(x.astype(np.float32))[None]).softmax(1)[0]; score,i=p.max(0)
        score=float(score); return (self.meta['classes'][int(i)] if score>=threshold else 'Uncertain'),score

def suggestions(session,single_model=None,double_model=None,threshold=.8):
    p=Path(session); m,a=load_session(p); models=[Predictor(single_model,m['model_sha256'],'single') if single_model else None,Predictor(double_model,m['model_sha256'],'double') if double_model else None]; labels=empty_labels(m['frame_count']); confidence={t:[] for t in TRACKS}
    for model in models:
        if model and any(bool(model.meta.get(k))!=bool(m.get(k)) for k in ('mirror','swap')): raise ValueError('Model and session mirror/swap settings differ')
    for i in range(m['frame_count']):
        xs=features(a['points'][i],a['present'][i],m['width'],m['height'])
        for j,(t,x) in enumerate(zip(TRACKS,xs)):
            model=models[int(j==2)]; y,c=model.predict(x,threshold) if model else ('Unlabeled',0.); labels[t][i]=y if y not in ('Uncertain','Not detected') else 'Unlabeled'; confidence[t].append(c)
    doc=label_doc(m,labels); doc['confidence']=confidence; doc['threshold']=threshold; write_json(p/'suggestions.json',doc); print('Saved suggestions.json (human review required)',flush=True)
