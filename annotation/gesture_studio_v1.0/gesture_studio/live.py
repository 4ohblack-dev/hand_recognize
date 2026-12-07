"""Preview only: stable gesture predictions and optional JSONL output."""
import json,time
from pathlib import Path
import cv2
from capture import Detector,overlay
from core import features,sha,TRACKS
from learning import Predictor

class Stable:
    def __init__(self,n=5):
        if n<1:raise ValueError('Stable frames must be positive')
        self.n=n;self.last=None;self.count=0
    def update(self,label):
        if label in ('Other','Uncertain','Not detected','Unlabeled','Ignore'):
            self.last=None;self.count=0;return None
        if label==self.last:self.count+=1
        else:self.last=label;self.count=1
        return label if self.count>=self.n else None

def run(model,single_model=None,double_model=None,camera=0,swap=False,mirror=False,threshold=.85,stable_frames=5,output=None):
    if not 0<=threshold<=1 or not (single_model or double_model):raise ValueError('Choose at least one model and threshold in [0,1]')
    h=sha(model); models=[Predictor(single_model,h,'single') if single_model else None,Predictor(double_model,h,'double') if double_model else None]
    for mod in models:
        if mod and (bool(mod.meta.get('mirror'))!=mirror or bool(mod.meta.get('swap'))!=swap):raise ValueError('Model mirror/swap settings differ from live settings')
    filters=[Stable(stable_frames) for _ in TRACKS]; cap=cv2.VideoCapture(camera);det=None; f=None;start=time.monotonic();last=-1
    try:
        if not cap.isOpened():raise RuntimeError('Camera not available')
        det=Detector(model,swap)
        if output: f=open(output,'x',encoding='utf-8')
        while True:
            ok,frame=cap.read()
            if not ok:raise RuntimeError('Camera read failed')
            if mirror:frame=cv2.flip(frame,1)
            ms=max(last+1,round((time.monotonic()-start)*1000));last=ms; p,m,s=det.detect(frame,ms); height,width=frame.shape[:2]; xs=features(p,m,width,height); result={}; view=overlay(frame,p,m)
            for i,(t,x,flt) in enumerate(zip(TRACKS,xs,filters)):
                mod=models[int(i==2)]; label,confidence=mod.predict(x,threshold) if mod else ('Unlabeled',0.); stable=flt.update(label); result[t]={'label':label,'confidence':confidence,'stable':stable}; cv2.putText(view,f'{t}: {label} {confidence:.2f} '+('*' if stable else ''),(10,27+28*i),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            # If a possible joint command is forming, suppress independent outputs until resolved.
            dual=result['both']; joint_pending=bool(models[1] and all(m) and dual['label'] not in ('Other','Unlabeled','Not detected'))
            # Preview only: no physical controller access, and never emits commands for uncertain hand detection.
            commands={'both':dual['stable'],'left':None if joint_pending else result['left']['stable'],'right':None if joint_pending else result['right']['stable']}
            if f:f.write(json.dumps({'timestamp_ms':ms,'tracks':result,'preview_commands':commands})+'\n');f.flush()
            cv2.imshow('Gesture Studio Live | Q / Esc to stop',view)
            if cv2.waitKey(1)&255 in (ord('q'),27):break
    finally:
        if f:f.close()
        cap.release()
        if det:det.close()
        cv2.destroyAllWindows()
