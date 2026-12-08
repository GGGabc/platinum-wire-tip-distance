"""Six-view heatmap architecture, transform and subpixel readout."""


import cv2
import numpy as np
from torch import nn
from torch.nn import functional as F
import torch


W, H = 768, 448
OW, OH = W // 2, H // 2


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class LandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([block(2,16,2),block(16,24,2),block(24,32,2),
                                block(32,48,2),block(48,64,2)])
        self.dec=nn.ModuleList([block(64+48,40),block(40+32,32),block(32+24,24),block(24+16,20)])
        self.head=nn.Conv2d(20,4,1)
        nn.init.constant_(self.head.bias,-3)
    def forward(self,x):
        features=[]
        for down in self.enc:
            x=down(x);features.append(x)
        for up,skip in zip(self.dec,reversed(features[:-1])):
            x=F.interpolate(x,size=skip.shape[2:],mode='bilinear',align_corners=False)
            x=up(torch.cat((x,skip),1))
        return self.head(x)


def features(img):
    a=img.astype('float32')/255
    residual=(a-cv2.GaussianBlur(a,(0,0),3))*5
    return np.stack((2*a-1,np.clip(residual,-1,1)))


def peak(hm):
    iy,ix=np.unravel_index(hm.argmax(),hm.shape)
    # Parabolic interpolation on the log response for sub-grid refinement.
    offset=[]
    for dx,dy in [(1,0),(0,1)]:
        if ix-dx<0 or ix+dx>=hm.shape[1] or iy-dy<0 or iy+dy>=hm.shape[0]:
            offset.append(0);continue
        l,c,r=np.log(np.maximum([hm[iy-dy,ix-dx],hm[iy,ix],hm[iy+dy,ix+dx]],1e-8))
        offset.append(float(np.clip(.5*(l-r)/min(-1e-7,l-2*c+r),-.5,.5)))
    return np.array([ix,iy])+offset,float(hm[iy,ix])


def decode(hms,wh):
    coords,conf=zip(*[peak(h) for h in hms[:3]])
    a,b,p=coords
    # Robust fit in a local band around the line joining the two mouth predictions.
    if b[1]-a[1]>8:
        samples=[]
        for y in range(int(a[1]+2),int(b[1]-1)):
            x=a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])
            lo=max(0,int(x)-10);hi=min(OW,int(x)+11)
            if hi<=lo:continue
            k=lo+int(np.argmax(hms[3,y,lo:hi]))
            if hms[3,y,k]>.15: samples.append([float(k),float(y)])
        if len(samples)>=8:
            vx,vy,x0,y0=cv2.fitLine(np.float32(samples),cv2.DIST_HUBER,0,.01,.01).ravel()
            if abs(vy)>.8:
                for point in (a,b):point[0]=x0+(point[1]-y0)*vx/vy
    return np.stack((a,b,p))*wh/[OW,OH],np.array(conf)


VIEWS = ((1.00, False, 1.00, 1.00),
    (1.00, True,  1.00, 1.00),
    (0.94, False, 0.85, 0.90),
    (0.94, True,  1.15, 1.05),
    (0.87, False, 1.15, 1.05),
    (0.87, True,  0.85, 0.90),
)


def transform(im, scale, flip, gamma, gain):
    affine = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), 0, scale)
    if flip:
        affine[1, :] *= -1
        affine[1, 2] += H - 1
    warped = cv2.warpAffine(im, affine, (W, H), borderMode=cv2.BORDER_REPLICATE)
    table = np.clip(255 * gain * (np.arange(256) / 255) ** gamma, 0, 255)
    return cv2.LUT(warped, table.astype('uint8')), affine
