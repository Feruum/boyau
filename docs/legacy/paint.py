import cv2,numpy as np,os,sys
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(7)
def kuw(a,r):
    # a: HxWxC float 0..1 premultiplied-safe; square-window Kuwahara -> flat blocky dabs
    k=r+1; g=a[...,:3]@np.array([.114,.587,.299],np.float32)
    best=None;var=None
    for ax in (0,r):
        for ay in (0,r):
            m=cv2.boxFilter(a,-1,(k,k),anchor=(ax,ay),borderType=cv2.BORDER_REFLECT)
            mg=cv2.boxFilter(g,-1,(k,k),anchor=(ax,ay),borderType=cv2.BORDER_REFLECT)
            v=cv2.boxFilter(g*g,-1,(k,k),anchor=(ax,ay),borderType=cv2.BORDER_REFLECT)-mg*mg
            if best is None: best,var=m.copy(),v
            else:
                s=v<var; best[s]=m[s]; var=np.where(s,v,var)
    return best
def fill(img,al):
    # push figure colours outward so no old background bleeds into the edge dabs
    solid=(al>.92).astype(np.float32); acc=img*solid[...,None]; w=solid.copy(); out=acc.copy(); done=solid>0
    for s in (2,5,12,30):
        n=np.dstack([gaussian_filter(acc[...,c],s) for c in range(3)]); d=gaussian_filter(w,s)
        m=(~done)&(d>.02); out[m]=(n[m]/d[m][:,None]); done|=m
    return out
def dry(h,w,start,soft=.16,side='b'):
    n=gaussian_filter(rng.random((h,w)),(26,3)); n2=gaussian_filter(rng.random((h,w)),(5,5))
    f=lambda x:(x-x.min())/(x.max()-x.min())
    n=.7*f(n)+.3*f(n2); y=np.linspace(0,1,h)[:,None]
    t=(y-start)/soft
    return np.clip((n*1.15-t+.15)*9,0,1)
# n, name, height px out, r, faces[(x0,y0,x1,y1) fractions], dry start, gain, gamma
J=[(0,'berkut',1500,8,[(.40,.38,.52,.50)],None,1.12),
(1,'berkutchi',1500,8,[(.42,.10,.60,.32)],.80,1.12),
(2,'zhigit',1500,7,[(.48,.05,.68,.21)],.80,1.0),
(3,'kyzkuu',1500,7,[(.02,.05,.2,.32),(.72,.0,.92,.24)],.80,1.12),
(4,'dombra',1600,8,[(.33,.17,.56,.33),(.66,.33,.83,.45)],.86,1.0),
(5,'saukele',1600,6,[(.11,.28,.28,.48),(.42,.26,.58,.44),(.68,.26,.82,.46)],.80,1.12),
(6,'altyn',1800,5,[],None,1.1),
(7,'akboken',1500,8,[(.1,.25,.28,.55)],None,1.0),
(8,'barys',1600,8,[(.02,.2,.2,.5)],None,1.0)]
os.makedirs('fig',exist_ok=True)
for i,name,W,r,faces,ds,gain in J:
    im=cv2.imread(f'big/{i:02d}.jpg').astype(np.float32)/255; m=cv2.imread(f'm2/{i:02d}.png',0).astype(np.float32)/255
    H0,W0=m.shape
    if i==4:
        m[int(.24*H0):int(.299*H0),:int(.292*W0)]=0; m[int(.15*H0):int(.31*H0),:int(.07*W0)]=0; m[int(.545*H0):int(.58*H0),:int(.118*W0)]=0
    nl,lab,st,_=cv2.connectedComponentsWithStats((m>.3).astype(np.uint8)); 
    keep=np.isin(lab,[j for j in range(1,nl) if st[j,4]>.004*H0*W0]); m*=cv2.dilate(keep.astype(np.uint8),np.ones((5,5)))
    if i in (3,6):   # rebuild the few pixels the photo cropped off the top
        t=np.where(m[2]>.5)[0]
        if i==6: t=t[t>t.max()-70]
        a,b=t.min(),t.max(); w=b-a; h=int(w*(2.6 if i==6 else .42)); print('extend',name,a,b,h)
        im=np.vstack([np.zeros((h+8,W0,3),np.float32),im]); m=np.vstack([np.zeros((h+8,W0),np.float32),m]); o0=h+8
        for k in range(h):
            z=k/h; f=(1-z)**.9 if i==6 else np.sqrt(1-z*z)
            hw=max(w*f/2,1); cx=(a+b)/2; l,rr=int(cx-hw),int(cx+hw)+1
            src=im[o0+2+(k%60 if i==6 else min(k,int(h*.5)))]
            im[o0-1-k,l:rr]=src[np.linspace(a+3,b-3,rr-l).astype(int)]; m[o0-1-k,l:rr]=1
        for q in range(2): m[o0+q,a:b]=1
        faces=[(x,(y*H0+(o0 if y>0 else o0*.6))/(H0+o0),X,(Y*H0+o0)/(H0+o0)) for x,y,X,Y in faces]; H0+=o0
    ys,xs=np.where(m>.3); p=6
    x0,x1,y0,y1=max(xs.min()-p,0),min(xs.max()+p,W0),max(ys.min()-p,0),min(ys.max()+p,H0)
    fm=np.zeros_like(m)
    for a,b,c,d in faces: fm[int(b*H0):int(d*H0),int(a*W0):int(c*W0)]=1
    im,m,fm=[z[y0:y1,x0:x1] for z in (im,m,fm)]
    s=W/max(m.shape); sz=(round(m.shape[1]*s),round(m.shape[0]*s))
    q=cv2.INTER_CUBIC if s>1 else cv2.INTER_AREA
    im,m,fm=[cv2.resize(z,sz,interpolation=q) for z in (im,m,fm)]; m=np.clip(m,0,1)
    im=np.clip(fill(im,m),0,1).astype(np.float32)
    a=np.dstack([im,m]).astype(np.float32)
    big=kuw(kuw(a,r),max(3,r-2)); fine=kuw(a,3)
    f=gaussian_filter(fm,18)[...,None]; o=big*(1-f)+fine*f
    c,al=np.clip(o[...,:3],0,1),o[...,3]
    c=c**(1/gain); L=(c@np.array([.114,.587,.299]))[...,None]
    c=L+(c-L)*1.18
    c=c*(1-.13)+.13*np.where(L<.5,np.array([.23,.14,.13]),np.array([.80,.93,1.0]))   # navy shadows, warm lights
    c=(c-.5)*1.04+.5; c=np.array([.17,.095,.085])+c*(1-np.array([.17,.095,.085]))
    if ds: al=al*dry(*al.shape,ds)
    al=np.clip((gaussian_filter(al,.8)-.2)/.65,0,1)
    out=np.dstack([np.clip(c,0,1),al]); out=(out*255).astype(np.uint8)
    cv2.imwrite(f'fig/{name}.png',out); cv2.imwrite(f'fig/{name}.webp',out,[cv2.IMWRITE_WEBP_QUALITY,84]); print(name,sz,os.path.getsize(f'fig/{name}.webp')//1024)
