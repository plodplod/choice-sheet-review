"""Retrain beside the frozen runs, without reusing completed weight files."""
from tools import course_train as training
import os, torch
if __name__=='__main__':
    os.environ['YOLO_OFFLINE']='true'
    torch.set_num_threads(4)
    original=training.LAB
    training.freeze()
    training.LAB=original/'rebuild'
    if training.LAB.exists():
        raise SystemExit('Rebuild already exists. Use a new copy for another run.')
    training.freeze()
    base=training.train('K0',training.START,None)
    plan=training.select(base)
    for key in ['F','R','K2']:
        training.train(key,training.START+plan[key],'F' if key=='K2' else 'K0')
