"""Image features, wire segmentation and terminal landmark decoder."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import architecture as landmarks

H, W = 224, 384
INPUTS = 32


class Extractor:
    def __init__(self, state_dict):
        self.model = landmarks.LandmarkNet().to(memory_format=torch.channels_last)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self,path):
        raw=path if isinstance(path,np.ndarray) else cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
        if raw is None:raise ValueError(path)
        im=cv2.resize(raw,(W*2,H*2),interpolation=cv2.INTER_AREA)
        image=torch.from_numpy(landmarks.features(im)[None]).contiguous(memory_format=torch.channels_last)
        skips=[]
        x=image
        for layer in self.model.enc:
            x=layer(x)
            skips.append(x)
        for layer,skip in zip(self.model.dec,reversed(skips[:-1])):
            x=F.interpolate(x,size=skip.shape[2:],mode='bilinear',align_corners=False)
            x=layer(torch.cat((x,skip),1))
        prior=self.model.head(x)[0,2].numpy().clip(-16,8)
        gray=im.astype('float32')
        down=lambda a:np.ascontiguousarray(a[::2,::2])
        blur=cv2.GaussianBlur(gray,(0,0),5)
        local=np.sqrt(np.maximum(0,cv2.GaussianBlur(gray*gray,(0,0),5)-blur*blur))
        channels=[down(gray/127.5-1),down((gray-blur)/(6+.4*local)),down(local/40)]
        for radius in (1,2,4,7):
            upper=np.roll(gray,radius,axis=0)
            lower=np.roll(gray,-radius,axis=0)
            channels.extend([down((gray-np.maximum(upper,lower))/(6+.3*local)),
                             down((np.minimum(upper,lower)-gray)/(6+.3*local))])
        f=np.concatenate((x[0].numpy(),np.stack(channels).clip(-5,5),prior[None]),axis=0)
        assert f.shape==(INPUTS,H,W) and np.isfinite(f).all()
        return f, (raw.shape[1],raw.shape[0])

def conv(a,b,d=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d),
                         nn.BatchNorm2d(b),nn.SiLU())

class JointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=conv(INPUTS,20)
        self.mid=conv(20,20,2)
        self.deep=conv(20,20,4)
        self.seg=nn.Sequential(conv(20,12),nn.Conv2d(12,1,1))
        self.tip=nn.Sequential(conv(20+7,20),conv(20,12,2),nn.Conv2d(12,1,1))
        nn.init.constant_(self.seg[-1].bias,-2)
        nn.init.constant_(self.tip[-1].bias,-2)

    def forward(self,x):
        f=self.stem(x)
        f=f+self.mid(f)
        f=f+self.deep(f)
        seg=self.seg(f)
        line=seg.sigmoid()
        # Each endpoint can see whether the segmented shaft persists before
        # and after it, at three lengths and with tolerance to shaft slope.
        cues=[line]
        for span,rise in ((3,1),(9,3),(21,6)):
            wide=F.max_pool2d(line,(2*rise+1,1),stride=1,padding=(rise,0))
            before=F.avg_pool2d(F.pad(wide,(span,0,0,0),mode='replicate'),(1,span+1),stride=1)
            after=F.avg_pool2d(F.pad(wide,(0,span,0,0),mode='replicate'),(1,span+1),stride=1)
            cues.extend([before,after])
        logits=self.tip(torch.cat([f,*cues],dim=1))+.27*x[:,-1:]
        return seg,logits

def probability_maps(head,features):
    with torch.inference_mode():
        x=torch.from_numpy(features.astype('float32'))[None].contiguous(memory_format=torch.channels_last)
        seg,end=head(x)
        maps=[p.sigmoid()[0,0].numpy() for p in (seg,end)]
    return maps

def decode(end,wh):
    hm=end.copy()
    candidates=[]
    for _ in range(8):
        # Parabolic maximum yields sub-grid endpoint coordinates.
        p,score=landmarks.peak(hm)
        c=np.clip(p*np.array(wh)/[W,H],0,np.array(wh)-1)
        candidates.append({'p':c.tolist(),'score':float(score)})
        y,x=np.unravel_index(hm.argmax(),hm.shape)
        cv2.circle(hm,(int(x),int(y)),5,0.,-1)
    return dict(p=candidates[0]['p'],score=candidates[0]['score'],candidates=candidates)
