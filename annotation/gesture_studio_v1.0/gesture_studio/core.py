"""Shared session format and feature extraction. No MediaPipe dependency."""
from pathlib import Path
import hashlib, json, os, tempfile
import numpy as np

TRACKS = ('left','right','both')
DEFAULTS = {'left':['Open','Fist','Peace','Point','OK','ThumbsUp','Other'], 'right':['Open','Fist','Peace','Point','OK','ThumbsUp','Other'], 'both':['Heart','Triangle','Together','Other']}
EXCLUDED = {'Unlabeled','Not detected','Ignore','Uncertain',''}
FEATURE_VERSION = 'xy-aspect-local-z-v1'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=f.name; json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
    try: os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def save_npz(path,**data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix='.npz',dir=path.parent,delete=False) as f: tmp=f.name
    try:
        np.savez_compressed(tmp,**data); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def load_session(directory,verify=True):
    p=Path(directory); m=read_json(p/'metadata.json'); n=m['frame_count']
    if m['schema']!=1 or n<1 or m['width']<=0 or m['height']<=0 or not 0<m['fps']<=240: raise ValueError('Invalid session metadata')
    if verify and sha(p/'raw.mp4')!=m['video_sha256']: raise ValueError('Video changed since landmark extraction')
    if verify and m.get('landmarks_sha256') and sha(p/'landmarks.npz')!=m['landmarks_sha256']: raise ValueError('Landmark file changed')
    with np.load(p/'landmarks.npz',allow_pickle=False) as data:
        a={k:data[k] for k in ('points','present','scores','timestamp_ms','frame_id')}
    if a['points'].shape!=(n,2,21,3) or a['present'].shape!=(n,2) or a['scores'].shape!=(n,2) or a['timestamp_ms'].shape!=(n,) or not np.array_equal(a['frame_id'],np.arange(n)) or not np.isfinite(a['timestamp_ms']).all() or not np.all(np.diff(a['timestamp_ms'])>0): raise ValueError('Invalid frame alignment')
    if a['present'].dtype!=np.bool_ or not np.isfinite(a['scores']).all() or np.any((a['scores']<0)|(a['scores']>1)): raise ValueError('Invalid presence or confidence values')
    if not np.isfinite(a['points'][a['present'].astype(bool)]).all(): raise ValueError('Nonfinite detected landmarks')
    return m,a

def empty_labels(n): return {t:['Unlabeled']*n for t in TRACKS}

def validate_labels(doc,meta):
    n=meta['frame_count']
    if doc.get('schema')!=1 or doc.get('video_sha256')!=meta['video_sha256'] or doc.get('frame_count')!=n: raise ValueError('Labels do not match video')
    labels=doc['labels']
    if set(labels)!=set(TRACKS) or any(len(labels[t])!=n or not all(isinstance(v,str) and v.strip() for v in labels[t]) for t in TRACKS): raise ValueError('Invalid label arrays')
    return labels

def label_doc(meta,labels): return {'schema':1,'video_sha256':meta['video_sha256'],'frame_count':meta['frame_count'],'labels':labels}

def coords(points,w,h):
    p=np.asarray(points,dtype=np.float32).copy(); p[...,1]*=h/w; return p

def single(points,w,h,side):
    p=coords(points,w,h); p-=p[0].copy(); s=np.linalg.norm(p[9,:2]);
    if s<1e-5 or not np.isfinite(p).all(): return None
    p/=s
    if side==0: p[:,0]*=-1 # canonical right hand; directional labels not supported by this default
    return p.flatten()

def double(points,w,h):
    p=coords(points,w,h); s=np.linalg.norm(p[:,9,:2]-p[:,0,:2],axis=1).mean()
    if s<1e-5 or not np.isfinite(p).all(): return None
    p[:,:,:2]-=p[:,0,:2].mean(axis=0); p[:,:,2]-=p[:,0,2].copy()[:,None]; return (p/s).flatten()

def features(points,present,w,h):
    a=[single(points[i],w,h,i) if present[i] else None for i in range(2)]
    return a+[double(points,w,h) if all(present) else None]

def usable(label): return label not in EXCLUDED
