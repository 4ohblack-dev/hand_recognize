import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from core import *
from capture import writer,count_frames,acquire
from learning import build,train,group_split,Predictor,suggestions
from live import Stable
import cv2

def pose(i=0):
    p=np.zeros((2,21,3),np.float32)
    for side in range(2):
        p[side,:,0]=.25+side*.4+np.linspace(0,.1,21);p[side,:,1]=.7-np.linspace(0,.2,21);p[side,:,2]=np.linspace(0,.02,21)
        if i%2:p[side,4,0]+=.1
    return p

def fixture_session(root,j,n=20):
    p=root/f's{j}';p.mkdir(); out=writer(p/'raw.mp4',20,160,120)
    for i in range(n):out.write(np.full((120,160,3),i*4+j,np.uint8))
    out.release(); assert count_frames(p/'raw.mp4')==n
    a=np.array([pose(i) for i in range(n)]);present=np.ones((n,2),bool); present[0,0]=False;a[0,0]=np.nan
    save_npz(p/'landmarks.npz',points=a,present=present,scores=present.astype(float),timestamp_ms=np.arange(n)*50,frame_id=np.arange(n));m=dict(schema=1,frame_count=n,width=160,height=120,fps=20,video_sha256=sha(p/'raw.mp4'),model_sha256='fake-model',group_id=f'g{j}',session_id=f's{j}',person_id='synthetic');write_json(p/'metadata.json',m);labels={t:[('Other' if i%2==0 else ('Heart' if t=='both' else 'Open')) for i in range(n)] for t in TRACKS};write_json(p/'annotations.json',label_doc(m,labels));return p

def test_features():
    p=pose();x=single(p[0],640,480,0); assert x.shape==(63,); assert np.allclose(x,single(p[0]*.5+.1,640,480,0),atol=1e-5); d=double(p,640,480);assert d.shape==(126,);assert np.allclose(d,double(p*.5+.1,640,480),atol=1e-5);p[1,:,0]+=.1;assert not np.allclose(d,double(p,640,480));assert features(p,[True,False],640,480)[2] is None

def test_split():
    y=np.tile([0,1],6);g=np.repeat(np.arange(6),2);idx=group_split(y,g); assert len(set(np.concatenate(idx)))==len(y);assert not set(g[idx[0]])&set(g[idx[1]]);assert not set(g[idx[0]])&set(g[idx[2]]);assert not set(g[idx[1]])&set(g[idx[2]])
    with pytest.raises(ValueError):group_split(y[:4],g[:4])

def test_session_and_mismatch(tmp_path):
    p=fixture_session(tmp_path,1);m,a=load_session(p);d=read_json(p/'annotations.json');assert len(validate_labels(d,m)['left'])==20; d['video_sha256']='bad'
    with pytest.raises(ValueError):validate_labels(d,m)
    with open(p/'raw.mp4','ab') as f:f.write(b'changed')
    with pytest.raises(ValueError):load_session(p)

def test_training_and_proposals(tmp_path):
    root=tmp_path/'rec';root.mkdir();paths=[fixture_session(root,j) for j in range(4)];ds=tmp_path/'ds';build(root,ds,stride=1)
    with np.load(ds/'single.npz') as d:assert d['x'].shape==(4*39,63)
    with np.load(ds/'double.npz') as d:assert d['x'].shape==(4*19,126)
    for k in ('single','double'):
        dest=tmp_path/k;train(ds,dest,k,epochs=3);ev=read_json(dest/'evaluation.json');assert len(ev['confusion_matrix'])==2;assert (dest/'loss.png').exists(); pred=Predictor(dest,'fake-model',k);assert pred.predict(np.zeros(63 if k=='single' else 126,np.float32),0)[0] in pred.meta['classes']
    original=(paths[0]/'annotations.json').read_bytes();suggestions(paths[0],tmp_path/'single',tmp_path/'double',0);assert (paths[0]/'annotations.json').read_bytes()==original; assert read_json(paths[0]/'suggestions.json')['labels']['left'][0]=='Unlabeled'

def test_stable():
    s=Stable(3);assert [s.update(x) for x in ['Open','Open','Open','Uncertain','Open','Open','Open','Other']]==[None,None,'Open',None,None,None,'Open',None]

def test_record_import_mock(tmp_path,monkeypatch):
    import capture
    p=fixture_session(tmp_path,1); model=tmp_path/'model.task';model.write_bytes(b'fake')
    class Dummy:
        def __init__(self,*args):pass
        def detect(self,frame,ms):return pose(ms),np.ones(2,bool),np.ones(2,np.float32)
        def close(self):pass
    monkeypatch.setattr(capture,'Detector',Dummy)
    result=acquire(tmp_path/'out',model,source=p/'raw.mp4',preview=False);m,a=load_session(result);assert m['frame_count']==20 and len(a['points'])==20;assert np.array_equal(a['frame_id'],np.arange(20));assert m['source_sha256']==sha(p/'raw.mp4')
