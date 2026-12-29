"""Negative control: can an unrelated form pass our production English layout gate?"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from tools.wild_data import ZIP, ZipFile, verify, records, split, frame, table, OUT
from app.services import sheet

def check(row):
    img=cv2.imdecode(np.frombuffer(frame(archive,row),np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        raise ValueError(row['filename'])
    if max(img.shape[:2])>1440:
        ratio=1440/max(img.shape[:2])
        img=cv2.resize(img,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    crop,_=sheet.process_sheet(img)
    return dict(filename=row['filename'],split=split(row),accepted=int(crop is not None))

if __name__=='__main__':
    cv2.setNumThreads(1)
    with ZipFile(ZIP) as archive,ThreadPoolExecutor(max_workers=4) as pool:
        verify(archive)
        results=list(pool.map(check,records(archive)))
        table(OUT/'英语模板错配检查.csv',results)
        print('frames',len(results),'accepted by English gate',sum(r['accepted'] for r in results))
