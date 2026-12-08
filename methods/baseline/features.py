"""Native-scale dark/bright ridges, curved tracks and termination features."""


import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter1d, uniform_filter


def paths(evidence):
    # One horizontal step represents 8 original pixels; a vertical step is
    # 4 px. Directions can change at every step, with a cost for a turn.
    h,w=evidence.shape
    out=np.zeros((3,h,w),np.float32)
    slopes=np.zeros((h,w),np.float32)
    discount=np.array([.69,.90,.965],dtype=np.float32)[:,None,None]
    state=np.zeros((3,3,h),np.float32)
    for x in range(w):
        updated=np.empty_like(state)
        for direction in range(3):
            turn=np.full(3,.048,np.float32)
            turn[direction]=0
            best=np.max(state-turn[None,:,None],axis=1)
            dy=direction-1
            before=np.roll(best,dy,axis=1)
            if dy>0: before[:,:dy]=0
            if dy<0: before[:,dy:]=0
            updated[:,direction]=before
        state=(1-discount)*evidence[None,None,:,x]+discount*updated
        out[:,:,x]=np.max(state,axis=1)
        slopes[:,x]=(np.argmax(state[1],axis=0)-1)*.5
    return out,slopes


class Trace:
    def __init__(self,path):
        with Image.open(path) as im:
            gray=im.convert("L")
            self.w, self.h = gray.size
            half=np.asarray(gray.resize((gray.width//2,gray.height//2),Image.Resampling.BILINEAR),dtype="f")
        self.half=gaussian_filter(half,.65)
        self.bg=uniform_filter(self.half,35)
        self.scale=np.sqrt(np.maximum(0,uniform_filter(self.half**2,35)-self.bg**2))+12
        dark=np.zeros_like(half);bright=dark.copy()
        for width in (2,4,7,11):
            up=np.roll(self.half,width,axis=0);down=np.roll(self.half,-width,axis=0)
            dark=np.maximum(dark,np.minimum(up,down)-self.half)
            bright=np.maximum(bright,self.half-np.maximum(up,down))
        dark[:12]=0;dark[-12:]=0;bright[:12]=0;bright[-12:]=0
        ridge=np.maximum(dark,bright)
        self.dark=dark;self.bright=bright
        # Native response retains amplitude as well as local contrast; the
        # largest ridges cannot dominate by a saturated intensity alone.
        ev=np.minimum(2.5,ridge/(24+.6*self.scale)+.15*np.log1p(ridge/14))
        ev=maximum_filter1d(ev,3,axis=0)
        # The last cell may be incomplete when the input width is not a multiple of eight.
        extra = -ev.shape[1] % 4
        if extra:
            ev = np.pad(ev, ((0, 0), (0, extra)), mode="edge")
        self.ev=(ev[::2,::4]+ev[::2,1::4]+ev[::2,2::4]+ev[::2,3::4])*.25
        self.left,_=paths(self.ev)
        r,_=paths(self.ev[:,::-1])
        self.right=r[:,:,::-1]



def pick(a,x,y):
    return a[np.clip(y,0,a.shape[0]-1),np.clip(x,0,a.shape[1]-1)]


class CandidateTrace:
    def __init__(self,path):
        tr=Trace(path)
        self.tr=tr
        for label,image in (("dark",tr.dark),("light",tr.bright)):
            setattr(self,label,maximum_filter1d(image,3,axis=0)[::2,::4])
            setattr(self,label+"_w",maximum_filter1d(image,7,axis=0)[::2,::4])
        scale=6.+.32*tr.scale
        self.response=np.minimum(4.,np.maximum(tr.dark,tr.bright)/scale).astype("f")
        self.response_near=maximum_filter1d(self.response,3,axis=0)
        self.polarity=(tr.dark-tr.bright)/(tr.dark+tr.bright+8)

    def curved(self,x,y,direction):
        tr=self.tr
        xx=np.rint(x/8).astype(np.int16); yy=np.rint(y/4).astype(np.int16)
        y_start=yy.copy(); dy=np.zeros(len(x),np.int8)
        signal=tr.left if direction<0 else tr.right
        features=[]; totals=None; stops=(3,8,18,36)
        for step in range(1,37):
            xx=xx+direction
            # Path states allow change of slope. Compare neighboring states
            # by their continuation support, present response and turn cost.
            trial=[]
            for vy in (-1,0,1):
                sy=yy+vy
                value=(.64*pick(signal[1],xx,sy)+.36*pick(tr.ev,xx,sy)
                       -.075*np.abs(vy-dy)-.018*abs(vy))
                trial.append(value)
            vnew=np.argmax(np.stack(trial),axis=0).astype(np.int8)-1
            turn=np.abs(vnew-dy)
            yy=yy+vnew;dy=vnew
            valid=(xx>=0)&(xx<tr.ev.shape[1])&(yy>=1)&(yy<tr.ev.shape[0]-1)
            dark=pick(self.dark,xx,yy); light=pick(self.light,xx,yy)
            ridge=pick(tr.ev,xx,yy)
            values=np.stack((ridge,ridge>.3,
                             (dark-light)/(12.+dark+light),
                             np.maximum(dark,light)/(8.+np.maximum(pick(self.dark_w,xx,yy),pick(self.light_w,xx,yy))),
                             turn,abs(vnew),valid))
            values=values*valid[None,:]
            if totals is None: totals=values
            else: totals+=values
            if step in stops:
                last=0 if step==3 else stops[stops.index(step)-1]
                features.extend((totals/(step-last)).astype('f'))
                features.append((yy-y_start)/step)
                totals=None
        return features

    def ray(self,points):
        # A wire can be above or below a coarse heat peak. Evaluate shallow
        # axes using the same hypothesis across all three distance ranges.
        angles,offsets=np.meshgrid(np.linspace(-.48,.48,25,dtype="f"),np.arange(-18,19,3,dtype="f"))
        slopes=angles.ravel()[None,:,None]
        yoff=offsets.ravel()[None,:,None]
        x=points[:,0,None,None];y=points[:,1,None,None]
        back=np.arange(8,321,8,dtype="f")
        all_y=y+yoff-slopes*back
        all_x=x-back
        tr=self.tr
        def sample(xx,yy,field=self.response_near):
            ix=np.clip(np.rint(xx*.5).astype(int),0,field.shape[1]-1)
            iy=np.clip(np.rint(yy*.5).astype(int),0,field.shape[0]-1)
            valid=(xx>=0)&(xx<tr.w)&(yy>=0)&(yy<tr.h)
            return field[iy,ix]*valid
        strength=sample(all_x,all_y)
        on=np.minimum(1.4,strength)
        segments=[on[:,:,lo:hi].mean(2) for lo,hi in ((0,8),(8,20),(20,40))]
        objective=.30*segments[0]+.35*segments[1]+.35*segments[2]
        objective+=.24*np.minimum.reduce(segments)
        objective-=np.abs(offsets.ravel())[None,:]*.005
        idx=np.arange(len(points));best=objective.argmax(1)
        m=angles.ravel()[best];off=offsets.ravel()[best]
        def scan(distances):
            d=np.asarray(distances,dtype="f")[None,:]
            xx=points[:,0,None]+d;yy=points[:,1,None]+off[:,None]+m[:,None]*d
            v=sample(xx,yy)
            upper=sample(xx,yy-12);lower=sample(xx,yy+12)
            pol=sample(xx,yy,self.polarity)
            return v,(v-.5*(upper+lower)),pol
        left,contrast_l,pol_l=scan(-back)
        right,contrast_r,pol_r=scan(back)
        desc=[]
        for lo,hi in ((0,3),(3,8),(8,20),(20,40)):
            for arr in (left,right,contrast_l,contrast_r,pol_l,pol_r):
                block=arr[:,lo:hi]
                desc.extend((block.mean(1),np.quantile(block,.25,axis=1)))
            for cut in (.3,.7,1.2):
                desc.extend(((left[:,lo:hi]>cut).mean(1),(right[:,lo:hi]>cut).mean(1)))
            desc.append(np.mean(np.minimum(2,left[:,lo:hi])-np.minimum(2,right[:,lo:hi]),1))
        speed=np.abs(m);desc.extend((m,speed,abs(off),objective[idx,best]))
        # Continuous reach tolerates short stretches of low contrast.
        support=left>.36
        reach=np.zeros(len(points),int)
        for i,row in enumerate(support):
            stop=len(back);gap=0
            for j,b in enumerate(row):
                gap=0 if b else gap+1
                if gap>=3:
                    stop=j-2;break
            ok=np.flatnonzero(row[:stop]);reach[i]=int(back[ok[-1]]) if len(ok) else 0
        desc.append(reach/320)
        support_end=(np.minimum(left,1.5)[:,:20].mean(1)-np.minimum(right,1.5)[:,:10].mean(1))
        desc.append(support_end)
        return np.column_stack(desc),dict(slope=m,offset=off,reach=reach,ray=objective[idx,best],
            back=left[:,:20].mean(1),front=right[:,:10].mean(1),termination=support_end)

    def describe(self,coords):
        xy=np.asarray(coords,dtype="f")
        x=xy[:,0];y=xy[:,1]
        lin=self.curved(x,y,-1);rout=self.curved(x,y,1)
        diff=[lin[j]-rout[j] for j in (0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27)]
        # Preserve the historical three decay scales on each side of the candidate.
        X=np.rint(x/8).astype(int);Y=np.rint(y/4).astype(int)
        memory=[]
        for arr in (self.tr.left,self.tr.right):
            for j in range(3):
                for off in (-2,0,2):memory.append(pick(arr[j],X+off,Y))
        oriented,aux=self.ray(xy)
        features=np.column_stack((*lin,*rout,*diff,*memory,oriented)).astype("f")
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite centerline features")
        return features, aux
