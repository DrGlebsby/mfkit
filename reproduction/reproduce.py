"""Reproduce the Ridge35 QSPR workflow in its scientific order."""
from pathlib import Path
import argparse
import logging
import os
import subprocess
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','4')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
logging.getLogger('tensorflow').setLevel(logging.ERROR)
HERE=Path(__file__).resolve().parent
def child(*args):subprocess.run([sys.executable,'-u','-X','utf8',str(__file__),*args],cwd=HERE,check=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','selection','dml','model','models','dmpnn','final','dmpnn-final','shap','validation','design','dmpnn-map','experimental','figures','report','verify','all'],default='all')
    p.add_argument('--model',choices=['Lasso','KNN','SVR','MLP','XGBoost','GPR'],default='GPR')
    p.add_argument('--part',choices=['main','fold1','fold2','fold3','fold4','fold5'],default='main')
    p.add_argument('--chemprop-python',help='Python executable in the Chemprop environment')
    p.add_argument('--no-show',action='store_true');a=p.parse_args()
    if a.chemprop_python:os.environ['CHEMPROP_PYTHON']=str(Path(a.chemprop_python).resolve())
    def graph(script,*args):
        candidate=HERE/'.venv-chemprop'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        python=os.environ.get('CHEMPROP_PYTHON',str(candidate) if candidate.exists() else sys.executable)
        subprocess.run([python,'-u','-X','utf8',str(HERE/'graph_baseline'/script),*args],cwd=HERE,check=True)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        if a.stage=='prepare':
            from pei_qspr.preparation import run;run()
        elif a.stage=='selection':
            from pei_qspr.selection import run;run()
        elif a.stage=='dml':
            from pei_qspr.explanation import run_dml;run_dml()
        elif a.stage=='model':
            from pei_qspr.modelling import run_one;run_one(a.model,a.part)
        elif a.stage=='models':
            from pei_qspr.modelling import MODELS,summarize
            for name in MODELS:
                for part in ['main','fold1','fold2','fold3','fold4','fold5']:child('--stage','model','--model',name,'--part',part)
            summarize()
        elif a.stage=='dmpnn':graph('train.py','--phase','benchmark')
        elif a.stage=='dmpnn-final':graph('train.py','--phase','final','--workers','1','--threads','1')
        elif a.stage=='dmpnn-map':graph('myerson_map.py')
        elif a.stage=='final':
            from pei_qspr.final_model import run;run()
        elif a.stage=='shap':
            from pei_qspr.explanation import run_explanation;run_explanation()
        elif a.stage=='validation':
            from pei_qspr.validation import run;run()
        elif a.stage=='design':
            from pei_qspr.design import run;run()
        elif a.stage=='experimental':
            from pei_qspr.experimental import run;run()
        elif a.stage=='figures':
            from pei_qspr.figures import run;run()
        elif a.stage=='report':
            from pei_qspr.reporting import run;run(not a.no_show)
        elif a.stage=='verify':
            graph('verify.py')
            from pei_qspr.verification import run;run()
        else:
            for stage in ['prepare','selection','dml','models','dmpnn','final','dmpnn-final','shap','validation','design','dmpnn-map','experimental','figures','verify','report']:
                child('--stage',stage,*(['--no-show'] if a.no_show else []))
if __name__=='__main__':main()
