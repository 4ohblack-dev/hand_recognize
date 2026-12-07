"""Run under a desktop display or xvfb-run. Uses synthetic data only."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import tkinter as tk
from test_pipeline import fixture_session
from annotate import Annotator
from studio import Studio
from core import read_json,write_json,label_doc,TRACKS

@pytest.mark.skipif(sys.platform!='win32' and not os.environ.get('DISPLAY'),reason='Display required')
def test_gui(tmp_path,monkeypatch):
    p=fixture_session(tmp_path,1);r=tk.Tk();a=Annotator(r,p);r.update();assert a.n==20; a.seek(10);r.update();assert a.frame==10;a.start.set('4');a.end.set('8');a.vars[0].set('Custom');a.enabled[1].set(False);a.enabled[2].set(False);right=a.labels['right'][:];a.apply();assert a.labels['left'][4:9]==['Custom']*5;assert a.labels['right']==right;a.revert();assert a.labels['left'][4]!='Custom';a.forward();assert a.labels['left'][4]=='Custom';a.labels['left'][5]='Unlabeled'; proposals=label_doc(a.meta,{t:['Proposed']*a.n for t in TRACKS});proposals['confidence']={t:[.9]*a.n for t in TRACKS};write_json(p/'suggestions.json',proposals);a.load_suggestions();monkeypatch.setattr('annotate.messagebox.askyesno',lambda *a,**k:True);a.accept();assert a.labels['left'][4]=='Custom' and a.labels['left'][5]=='Proposed'; assert a.save(); assert read_json(p/'annotations.json')['labels']['left'][4]=='Custom';a.close()
    r=tk.Tk();s=Studio(r);r.update();assert len(s.nb.tabs())==6;r.destroy()
