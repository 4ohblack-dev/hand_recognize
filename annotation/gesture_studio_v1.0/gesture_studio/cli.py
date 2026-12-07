"""CLI backend for desktop launcher. Run python cli.py --help."""
import argparse
from pathlib import Path
from capture import download_model, acquire
from learning import build,train,suggestions
from live import run

BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('download');a.add_argument('--model',default=str(BASE/'models/hand_landmarker.task'))
    a=sub.add_parser('record'); a.add_argument('--root',required=True);a.add_argument('--model',required=True);a.add_argument('--source');a.add_argument('--camera',type=int,default=0);a.add_argument('--person',default='self');a.add_argument('--group');a.add_argument('--swap',action='store_true');a.add_argument('--mirror',action='store_true');a.add_argument('--no-preview',action='store_true')
    a=sub.add_parser('build');a.add_argument('--root',required=True);a.add_argument('--output',required=True);a.add_argument('--stride',type=int,default=3)
    a=sub.add_parser('train');a.add_argument('--dataset',required=True);a.add_argument('--output',required=True);a.add_argument('--kind',choices=['single','double'],required=True);a.add_argument('--epochs',type=int,default=100);a.add_argument('--augmentation',action='store_true')
    a=sub.add_parser('suggest');a.add_argument('--session',required=True);a.add_argument('--single-model');a.add_argument('--double-model');a.add_argument('--threshold',type=float,default=.85)
    a=sub.add_parser('live');a.add_argument('--model',required=True);a.add_argument('--single-model');a.add_argument('--double-model');a.add_argument('--camera',type=int,default=0);a.add_argument('--swap',action='store_true');a.add_argument('--mirror',action='store_true');a.add_argument('--threshold',type=float,default=.85);a.add_argument('--stable-frames',type=int,default=5);a.add_argument('--output')
    a=p.parse_args(); kw=vars(a).copy();cmd=kw.pop('cmd')
    if cmd=='download':print(download_model(kw['model']))
    elif cmd=='record':kw['preview']=not kw.pop('no_preview');acquire(**kw)
    elif cmd=='build':build(**kw)
    elif cmd=='train':train(**kw)
    elif cmd=='suggest':
        if not (a.single_model or a.double_model) or not 0<=a.threshold<=1:p.error('Select model(s) and valid threshold')
        suggestions(**kw)
    elif cmd=='live':run(**kw)
if __name__=='__main__':main()
