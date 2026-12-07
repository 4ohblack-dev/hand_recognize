"""Record or import video and derive frame-indexed landmarks."""
import argparse, time, uuid, shutil, urllib.request
from pathlib import Path
import cv2
import numpy as np
from core import sha,write_json,save_npz

URL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

def download_model(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file(): return path
    tmp=path.with_suffix('.download')
    try:
        with urllib.request.urlopen(URL,timeout=60) as r, open(tmp,'wb') as f: shutil.copyfileobj(r,f)
        if tmp.stat().st_size<100000: raise ValueError('Incomplete model download')
        tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return path

class Detector:
    def __init__(self,model,swap=False):
        import mediapipe as mp
        self.mp=mp; self.swap=swap
        self.engine=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5))
    def detect(self,frame,ms):
        img=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        r=self.engine.detect_for_video(img,int(ms)); pts=np.full((2,21,3),np.nan,np.float32); present=np.zeros(2,bool); scores=np.zeros(2,np.float32); candidates=[[],[]]
        for hand,cat in zip(r.hand_landmarks,r.handedness):
            if not cat or cat[0].category_name not in ('Left','Right') or len(hand)!=21: continue
            i=int(cat[0].category_name=='Right') ^ int(self.swap)
            p=np.asarray([(x.x,x.y,x.z) for x in hand],np.float32)
            if np.isfinite(p).all() and float(cat[0].score)>=.5: candidates[i].append((p,float(cat[0].score)))
        # Ambiguous duplicate handedness is rejected, rather than silently assigning hands.
        for i,c in enumerate(candidates):
            if len(c)==1: pts[i],scores[i]=c[0]; present[i]=True
        return pts,present,scores
    def close(self): self.engine.close()

def overlay(frame,pts,present):
    img=frame.copy(); h,w=img.shape[:2]
    for i in range(2):
        if not present[i]: continue
        xy=np.rint(np.clip(pts[i,:,:2],-2,3)*[w,h]).astype(int); color=(80,230,100) if i==0 else (255,170,60)
        for a,b in EDGES: cv2.line(img,tuple(xy[a]),tuple(xy[b]),color,2)
        for x,y in xy: cv2.circle(img,(x,y),3,(0,220,255),-1)
        cv2.putText(img,'L' if i==0 else 'R',tuple(xy[0]),cv2.FONT_HERSHEY_SIMPLEX,.75,color,2)
    return img

def writer(path,fps,w,h):
    out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not out.isOpened(): out.release(); raise RuntimeError('MP4 writer unavailable')
    return out

def count_frames(path):
    cap=cv2.VideoCapture(str(path)); n=0
    try:
        while cap.read()[0]: n+=1
    finally: cap.release()
    return n

def acquire(root,model,source=None,camera=0,swap=False,mirror=False,person='self',group=None,preview=True):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); sid=time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]; work=root/('.'+sid+'.partial'); work.mkdir()
    det=cap=out=None; points=[]; masks=[]; scores=[]; times=[]; last=-1; start=time.monotonic()
    try:
        source_hash=sha(source) if source else None
        det=Detector(model,swap); cap=cv2.VideoCapture(str(source) if source else int(camera));
        if not cap.isOpened(): raise RuntimeError('Cannot open input')
        fps=cap.get(cv2.CAP_PROP_FPS); fps=float(fps) if 1<=fps<=120 else 30.0
        while True:
            ok,frame=cap.read()
            if not ok:
                if source:
                    reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if reported>0 and len(points)<reported: raise RuntimeError('Video decoding ended before reported frame count')
                    break
                raise RuntimeError('Camera disconnected or frame read failed')
            if mirror: frame=cv2.flip(frame,1)
            # Even dimensions for MP4 codecs, use same image for detection and output.
            frame=frame[:frame.shape[0]//2*2,:frame.shape[1]//2*2]; h,w=frame.shape[:2]
            if out is None: out=writer(work/'raw.mp4',fps,w,h); size=(w,h)
            if (w,h)!=size: raise ValueError('Frame dimensions changed')
            if not points: start=time.monotonic()
            ms=max(last+1,round(len(points)*1000/fps) if source else round((time.monotonic()-start)*1000)); last=ms
            p,m,s=det.detect(frame,ms); out.write(frame); points.append(p); masks.append(m); scores.append(s); times.append(ms)
            if preview:
                view=overlay(frame,p,m); cv2.putText(view,f'{len(points)} frames | Q / Esc: finish', (10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2); cv2.imshow('Gesture Studio Recorder',view)
                if cv2.waitKey(1)&255 in (ord('q'),27): break
            if len(points)%100==0: print(f'{len(points)} frames',flush=True)
        if not points: raise ValueError('No frames')
        out.release(); out=None
        if count_frames(work/'raw.mp4')!=len(points): raise ValueError('Encoded frame count mismatch; session rejected')
        save_npz(work/'landmarks.npz',points=np.asarray(points),present=np.asarray(masks),scores=np.asarray(scores),timestamp_ms=np.array(times),frame_id=np.arange(len(points)))
        write_json(work/'metadata.json',dict(schema=1,session_id=sid,person_id=person,group_id=group or source_hash or sid,source_sha256=source_hash,width=w,height=h,fps=fps,frame_count=len(points),video_sha256=sha(work/'raw.mp4'),model_sha256=sha(model),landmarks_sha256=sha(work/'landmarks.npz'),swap=swap,mirror=mirror,source_kind='video' if source else 'camera'))
        final=root/sid; work.rename(final); print('Saved:',final,flush=True); return final
    except BaseException:
        print('Session not finalized; incomplete folder:',work,flush=True); raise
    finally:
        if out: out.release()
        if cap: cap.release()
        if det: det.close()
        if preview: cv2.destroyAllWindows()
