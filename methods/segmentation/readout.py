"""Trace connected centerline evidence in the original image geometry."""
import cv2
import numpy as np
from .network import W, H, probability_maps

SIZE = (1920, 1080)
VIEWS = ((1., False, 1.), (1., True, 1.), (.91, False, .92))


def all_views(extractor,net,path,n):
    raw=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Unable to decode image {path}")
    height,width=raw.shape
    if (width,height) != SIZE:
        raise ValueError(f"Expected {SIZE}, got {(width, height)}")
    src=np.asarray([[width/W,0,0],[0,height/H,0],[0,0,1]])
    accum=np.zeros((2,H,W),np.float32);weights=np.zeros((H,W),np.float32)
    frames={}
    for j,(scale,flip,gamma) in enumerate(VIEWS[:n]):
        mat=cv2.getRotationMatrix2D(((width-1)/2,(height-1)/2),0,scale)
        if flip:mat[1]=-mat[1];mat[1,2]+=height-1
        if j==0:im=raw
        else:
            im=cv2.warpAffine(raw,mat,(width,height),borderMode=cv2.BORDER_REPLICATE)
            if gamma!=1:im=cv2.LUT(im,(255*(np.arange(256)/255)**gamma).astype('uint8'))
        f,_=extractor(im)
        maps=probability_maps(net,f)
        gm=(np.linalg.inv(src)@np.vstack([mat,[0,0,1]])@src)[:2]
        flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP
        for i,m in enumerate(maps):accum[i]+=cv2.warpAffine(m,gm,(W,H),flags=flags)
        weights+=cv2.warpAffine(np.ones_like(weights),gm,(W,H),flags=flags)
        if j in (0,2):frames[j+1]=(accum/weights.clip(.01)).copy()
    return frames

def prefix(seg,threshold):
    # Score all possible contiguous shafts rooted at the left of the image.
    # The cumulative evidence can peak anywhere, including well before the mouth.
    s=np.clip(seg,.004,.996)
    unary=np.clip(np.log(s/(1-s))-np.log(threshold/(1-threshold)),-2,2)
    out=np.empty_like(s)
    cur=unary[:,0].copy()
    out[:,0]=cur
    for x in range(1,W):
        best=cur.copy()
        best[1:]=np.maximum(best[1:],cur[:-1]-.09)
        best[:-1]=np.maximum(best[:-1],cur[1:]-.09)
        cur=best+unary[:,x]
        out[:,x]=cur
    return out

def endpoint_map(seg,end,threshold,decay):
    if not decay:return end
    cost=prefix(seg,threshold)
    norm=(cost-cost.max())/decay
    # A bounded background floor lets a centerline termination form a new
    # endpoint even when the point-only branch does not generate a local peak.
    confidence=(end+.04)/(1.04)
    return (np.exp(norm.clip(-36,0))*confidence).astype('float32')
