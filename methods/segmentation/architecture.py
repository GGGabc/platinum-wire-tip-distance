"""Frozen encoder components from the project's original multiview landmark implementation."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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
