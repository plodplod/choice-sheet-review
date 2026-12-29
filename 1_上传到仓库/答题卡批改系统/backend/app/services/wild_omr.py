"""Wild-OMR 40×5 form reader. Image pixels only. No access to answers, filenames or IDs.

Layout adapted from Kutlu, Agca, Emiroglu & Akgul, Wild-OMR (CC BY 4.0).
https://zenodo.org/records/21710005 . Four black squares and a repeated 5-ring row.
"""
import itertools
import cv2
import numpy as np

# Frame dimensions, pitches and first bubble centre in mm, sampled at 4 px/mm.
W,H=744,1092
X,Y=np.meshgrid(np.arange(5)*32,np.arange(40))
X=X+52+(Y//10)*180
Y=140+(Y%10)*80
YY,XX=np.mgrid[-13:14,-13:14]
D=np.hypot(XX,YY)
CORE=D<=6.7
EDGE=(D>=11.5)&(D<13.5)
RING=np.exp(-.5*((D-9.85)/1.14)**2).astype('float32')
BAR=np.zeros((27,155),np.float32)
for i in range(5):
    BAR[:,32*i:32*i+27]=RING
BAR-=BAR.mean()
BAR*=-1

def decode(raw):
    gray=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if gray is None:
        raise ValueError('无法解码图像')
    if max(gray.shape)>1440:
        ratio=1440/max(gray.shape)
        gray=cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    return gray

def markers(gray,rescue=False):
    """Find isolated dark quadrangles relative to local paper, including tilted pages."""
    side=max(gray.shape)
    binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV,2*(side//(40 if rescue else 25))+1,47 if rescue else 28)
    if rescue:
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    cnts=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    found=[]
    for c in cnts:
        x,y,w,h=cv2.boundingRect(c)
        if min(w,h)<side*.007 or max(w,h)>side*.062 or min(w,h)<max(w,h)*.39:
            continue
        a=cv2.contourArea(c)
        if a<.000079*side**2:
            continue
        rect=cv2.minAreaRect(c)
        fill=a/max(1,rect[1][0]*rect[1][1])
        if fill<(.50 if rescue else .69) or len(cv2.approxPolyDP(c,.048*cv2.arcLength(c,True),True))!=4:
            continue
        cx,cy=rect[0]
        centre=gray[y+h//4:y+3*h//4,x+w//4:x+3*w//4]
        bg=gray[max(0,y-h):y+2*h,max(0,x-w):x+2*w]
        contrast=float(np.percentile(bg,70)-np.mean(centre))
        if contrast>=35:
            found.append((contrast*fill,(cx,cy),a))
    return sorted(found,reverse=True)[:16 if rescue else 12]

def frames(gray,rescue=False):
    pts=markers(gray,rescue)
    if len(pts)<4:
        return []
    xy=np.float32([v[1] for v in pts])
    area=np.array([v[2] for v in pts])
    ix=np.array(list(itertools.combinations(range(len(pts)),4)))
    p=xy[ix]
    d=p-p.mean(axis=1,keepdims=True)
    ix=np.take_along_axis(ix,np.argsort(np.arctan2(d[:,:,1],d[:,:,0]),axis=1),axis=1)
    p=xy[ix]
    edges=np.roll(p,-1,axis=1)-p
    after=np.roll(edges,-1,axis=1)
    cross=edges[:,:,0]*after[:,:,1]-edges[:,:,1]*after[:,:,0]
    size=cross.mean(1)
    length=np.linalg.norm(edges,axis=2)
    valid=(cross.min(1)>size*.32)&(size>gray.size*.13)&(length.min(1)>max(gray.shape)*.17)
    # Large, outer, solid markers beat the smaller finder squares inside the QR.
    strength=np.array([v[0] for v in pts])
    cost=-size/gray.size-.24*np.log(area[ix]).mean(1)-.004*strength[ix].mean(1)
    order=np.argsort(np.where(valid,cost,np.inf))
    return [p[j] for j in order[:4] if valid[j]]

def locate(gray,rescue=False):
    candidates=[]
    # Match the printed circular outlines on a small preview. This resolves
    # in-plane rotation without reading QR metadata or an answer key.
    for quad in frames(gray,rescue):
        for rot in range(4):
            q=np.roll(quad,rot,axis=0)
            M=cv2.getPerspectiveTransform(q,np.float32([[0,0],[W,0],[W,H],[0,H]]))
            preview=cv2.warpPerspective(gray,M*np.array([[.5],[.5],[1.]]),(W//2,H//2),borderValue=255)
            dark=cv2.subtract(cv2.blur(preview,(17,17)),preview)
            # Grid concentration around ten horizontal lines, relative to gaps.
            response=cv2.blur(dark.astype('float32'),(31,16))
            on=response[Y//2,X//2]
            off=response[Y//2+20,X//2]
            qr=dark[7:50,-53:-7]
            score=float(.35*np.mean(on-off)+qr.mean())
            candidates.append((score,M))
        if not rescue and max(t[0] for t in candidates)>4.0:
            break
    best=None
    for score,M in sorted(candidates,key=lambda x:-x[0])[:4]:
        page=cv2.warpPerspective(gray,M,(W,H),borderValue=255)
        offsets,quality=row_offsets(page)
        first=offsets[::10,1]
        if abs(np.median(first))>56:
            continue
        signal=float(np.median(quality))
        if signal>.18 and (best is None or signal>best[0]):
            best=(signal,page,offsets,quality)
        if signal>.37:
            break
    if best is None and not rescue:
        return locate(gray,True)
    return best

def row_offsets(page):
    """Fit each row as a whole so that a filled option cannot move its own centre."""
    offsets=[]
    strengths=[]
    # Fit ten distinct horizontal bands per column. A long curved sheet can
    # displace the final line by more than a complete row pitch.
    dark=cv2.subtract(cv2.blur(page,(35,35)),page)
    for col in range(4):
        x=X[col*10,0]
        energy=dark[:,x-6:x+135].mean(axis=1)
        response=np.convolve(energy,np.ones(23)/23,mode="same")
        response[:114]=0
        response[978:]=0
        peaks=[]
        for _ in range(10):
            peak=int(np.argmax(response))
            if peak==0:
                break
            peaks.append(peak)
            response[peak-48:peak+49]=0
        peaks.sort()
        if len(peaks)!=10 or (np.diff(peaks)>120).any():
            peaks=Y[0:10,0]
        for row,cy in enumerate(peaks):
            roi=page[cy-33:cy+34,x-38:x+167]
            score=cv2.matchTemplate(roi.astype('float32'),BAR,cv2.TM_CCOEFF_NORMED)
            score-=.004*np.abs(np.arange(score.shape[1])-25)
            _,peak,_,(dx,dy)=cv2.minMaxLoc(score)
            strengths.append(peak)
            offsets.append((dx-25,cy-Y[row,0]+dy-20))
    offsets=np.array(offsets)
    # Header text or a hand can look like an extra peak in one column.
    dy=offsets[:,1].reshape(4,10)
    centre=np.median(dy,axis=0)
    dy[:]=np.where(np.abs(dy-centre)>42,centre,dy)
    for block in dy:
        if np.max(np.abs(np.diff(block)))>38:
            block[:]=centre
    # A row of identical rings is periodic. Unwrap 32-pixel aliases using
    # continuity across adjacent questions, independently of their ink.
    dx=offsets[:,0].reshape(4,10)
    wrapped=np.exp(2j*np.pi*dx/32)
    phase=np.angle(wrapped.sum(axis=0))
    prior=np.unwrap(phase)*32/(2*np.pi)
    prior-=32*np.round((prior[0]+prior[-1])/64)
    dx[:]=dx+32*np.round((prior-dx)/32)
    for block in dx:
        smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(block,1,mode='edge'),3),axis=1)
        block[:]=np.where(np.abs(block-smooth)>9,smooth,block)
    offsets[:,0]=np.clip(offsets[:,0],-33,32)
    return offsets,np.array(strengths)

def measure(page,offsets,snap=False):
    x=np.clip(X+offsets[:,0,None],13,W-14)
    y=Y+offsets[:,1,None]
    if snap:
        response=cv2.matchTemplate(page.astype('float32'),-RING,cv2.TM_CCOEFF_NORMED)
        response=np.pad(response,13,constant_values=-1)
        # Estimate row slope from neighbouring blocks before refining each ring.
        y=y+np.rint(np.gradient(offsets[:,1].reshape(4,10),axis=0).reshape(40,1)*
                    np.arange(-2,3)*32/180).astype(int)
        v,u=np.mgrid[-14:15,-9:10]
        neighbours=response[y[:,:,None,None]+v,np.clip(x[:,:,None,None]+u,0,W-1)]-.008*(u*u+v*v)**.5
        i=neighbours.reshape(40,5,-1).argmax(-1)
        x=np.clip(x+u.ravel()[i],13,W-14)
        y=y+v.ravel()[i]
    patches=page[y[:,:,None,None]+YY,x[:,:,None,None]+XX]
    core=patches[:,:,CORE]
    paper=np.median(patches[:,:,EDGE],axis=2).astype('float32')
    # The median discounts the thin printed letters inside empty rings.
    k=core.shape[-1]//2
    light=np.partition(core,k,axis=2)[:,:,k]
    ink=(paper-light)/np.maximum(paper,35)
    return ink

def read(gray):
    """Return raw single-choice candidates and review signals, never a course score."""
    pose=locate(gray)
    if pose is None:
        return None
    _,page,offsets,quality=pose
    if np.max(np.abs(offsets[:,1]))>150:
        return None
    fixed=measure(page,np.zeros((40,2),int))
    ink=measure(page,offsets,True)
    vals=np.sort(ink,axis=1)
    margin=vals[:,-1]-vals[:,-2]
    review=(margin<.085)|(vals[:,-1]<.115)|(vals[:,-2]>.18)|(quality<.16)
    return {'fixed':fixed.argmax(1),'choice':ink.argmax(1),'margin':margin,
            'quality':quality,'review':review,'offsets':offsets,'ink':ink}
