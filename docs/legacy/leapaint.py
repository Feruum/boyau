import cv2,numpy as np,os,sys
from scipy.ndimage import gaussian_filter
exec(open('tools/paint.py').read().split("# n, name")[0])
OUT='../kaif/assets/fig/'
def load(n): return cv2.imread(f'leap/big/{n:02d}.jpg').astype(np.float32)/255, cv2.imread(f'leap/big/{n:02d}.png',0).astype(np.float32)/255
def grade(c,al,hi=1.0):
    L=(c@np.array([.114,.587,.299],np.float32))[...,None]; sat=c-L
    red=np.clip((c[...,2:3]-c[...,1:2])*5-.35,0,1)                      # tongue and nose keep their red
    lo,h=np.percentile(L[al>.8],[2,97]); x=np.clip((L-lo)/(h-lo),0,1)*hi; x=x**.92; x=x*x*(3-2*x)*.45+x*.55
    a=np.array([.24,.13,.15]);b=np.array([.58,.52,.56]);d=np.array([.90,.945,.98])
    y=np.where(x<.5,a+(b-a)*x*2,b+(d-b)*(x-.5)*2)
    return np.clip(y*(1-red)+(x*.95+.05+sat*2.1)*red+sat*.5*(1-red),0,1).astype(np.float32)
def paint(c,al,r):
    c=fill(c,al); z=np.dstack([c,al]).astype(np.float32); z=kuw(kuw(z,r),max(r-2,2)); a=np.clip((gaussian_filter(z[...,3],.8)-.3)/.4,0,1); return (np.dstack([np.clip(z[...,:3],0,1),a])*255).astype(np.uint8)
def sheet(F,cols,name,mob):
    h,w=F[0].shape[:2]; rows=-(-len(F)//cols)
    for suf,s,q in(('',1,80),('-m',mob,76)):
        W,H=int(w*s),int(h*s); A=np.zeros((H*rows,W*cols,4),np.uint8)
        for i,f in enumerate(F): A[i//cols*H:i//cols*H+H,i%cols*W:i%cols*W+W]=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA)
        cv2.imwrite(OUT+name+suf+'.webp',A,[cv2.IMWRITE_WEBP_QUALITY,q]); print(name+suf,A.shape,(W,H),os.path.getsize(OUT+name+suf+'.webp')//1024)
def blob(X,Y,cx,cy,rx,ry): return np.exp(-(((X-cx)/rx)**2+((Y-cy)/ry)**2)**1.5)
# ---- the charge
c,al=load(0); H0,W0=al.shape; pad=170; c=cv2.copyMakeBorder(c,pad,pad,pad,pad,cv2.BORDER_REPLICATE); al=cv2.copyMakeBorder(al,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
c=c.copy(); g=np.clip((c[...,1]-np.maximum(c[...,0],c[...,2]))*14-.3,0,1); yy=np.arange(c.shape[0])[:,None]-pad; al=al*(1-g*(yy>1750)); al=gaussian_filter(al,2)
c0=c; c=grade(c,al,.93); Y,X=np.mgrid[0:c.shape[0],0:c.shape[1]].astype(np.float32)
sh=np.clip(1.0-.42*blob(X,Y,330+pad,900+pad,260,700)-.30*np.clip((1000+pad-Y)/900,0,1)-.3*blob(X,Y,1500+pad,1100+pad,240,700),.4,1)[...,None]; c=c*(sh+(1-sh)*np.array([.62,.36,.34]))
for ex,ey in((697,1232),(1072,1207)):
    m=np.clip(1.6-1.6*(((X-ex-pad)/56)**2+((Y-ey-pad)/30)**2),0,1)[...,None]*.72; c=c*(1-m)+np.array([.70,.88,.80])*m; m=np.clip(1.6-1.6*(((X-ex-pad)/17)**2+((Y-ey-pad)/22)**2),0,1)[...,None]; c=c*(1-m)+.08*m
c=c.astype(np.float32); s=880/c.shape[0]; c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); al=cv2.resize(al,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_AREA)
P=paint(c,al,4); h,w=P.shape[:2]; Y,X=np.mgrid[0:h,0:w].astype(np.float32); f=lambda x,y:((x+pad)*s,(y+pad)*s)
N=10; F=[]
for i in range(N):
    t=2*np.pi*i/N; dx=np.zeros_like(X); dy=np.zeros_like(X)
    lx,ly=f(720,2280); rx,ry=f(1130,2420); bx,by=f(1520,2030); hx,hy=f(930,1350); sx1,sy1=f(480,1500); sx2,sy2=f(1400,1500); tx,ty=f(950,250)
    L=blob(X,Y,lx,ly,85,95); R=blob(X,Y,rx,ry,75,95); a=np.sin(t); 
    L=L*np.clip((Y-f(0,1880)[1])/60,0,1); R=R*np.clip((Y-f(0,1950)[1])/60,0,1)
    dy+=L*(46*a+6); dx+=L*(-9*np.cos(t)); dy+=R*(-62*(.5-.5*a)); dx+=R*(10*np.cos(t))
    dy+=blob(X,Y,bx,by,60,70)*(-16*np.cos(t)); dy+=blob(X,Y,sx1,sy1,95,170)*(-22*a); dy+=blob(X,Y,sx2,sy2,95,170)*(22*a)
    dy+=blob(X,Y,tx,ty,240,140)*(-24*np.cos(2*t)); dy+=blob(X,Y,hx,hy,120,130)*5*np.cos(2*t)
    F.append(cv2.remap(P,X-dx,Y-dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT))
x0,x1=int(pad*s*.55),int(w-pad*s*.35); F=[q[:,x0:x1] for q in F]; sheet(F,5,'barys-run',.6)
# ---- the roar
def wrap(y):
    a,b=1130*.62,1272*.62; d=np.maximum(y-b,0)%(2*(b-a)); return np.where(y>b,np.where(d<b-a,b-d,a+d-(b-a)),y).astype(np.float32)
c,al=load(2); e,_=load(0)
def eye(sc,dc,k,ang,rx,ry):
    global c
    M=cv2.getRotationMatrix2D((float(sc[0]),float(sc[1])),ang,k); M[:,2]+=np.array(dc)-np.array(sc); q=cv2.warpAffine(e,M,(c.shape[1],c.shape[0]),borderMode=cv2.BORDER_REPLICATE)
    Y,X=np.mgrid[0:c.shape[0],0:c.shape[1]]; m=np.clip(1.6-1.6*(((X-dc[0])/rx)**2+((Y-dc[1])/ry)**2),0,1)[...,None]; mm=m[...,0]>.5
    q=q*(c[mm].mean()/q[mm].mean())**.35; c=(c*(1-m)+q*m).astype(np.float32)
eye((697,1230),(712,282),1.18,-9,120,72); eye((1072,1205),(1160,238),1.38,10,135,80)
c0=c; c=grade(c,al,.95)
Y,X=np.mgrid[0:c.shape[0],0:c.shape[1]].astype(np.float32)
for ex,ey in((716,282),(1160,236)):                                  # cold light in the eyes
    m=np.clip(1.5-1.5*(((X-ex)/52)**2+((Y-ey)/34)**2),0,1); lum=c0@np.array([.114,.587,.299],np.float32); m=m*np.clip((lum-.2)*4,0,1); c=c*(1-m[...,None])+np.array([.68,.90,.84])*m[...,None]
for pts in([(838,640),(884,632),(880,700),(862,772),(846,705)],[(1062,640),(1112,640),(1104,712),(1082,790),(1066,710)]):
    m=np.zeros(al.shape,np.uint8); cv2.fillPoly(m,[np.int32(pts)],255,cv2.LINE_AA); m=gaussian_filter(m/255.,2)[...,None]; sh=np.clip(1.02-(X-pts[0][0])/90,.6,1)[...,None]; c=c*(1-m)+np.array([.72,.88,.97])*sh*m
c=c.astype(np.float32); s=.62; c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); al=cv2.resize(al,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_AREA)
al=np.dstack([al])[...,0].astype(np.float32); P=paint(c,al,3); h,w=P.shape[:2]; Y,X=np.mgrid[0:h,0:w].astype(np.float32); y0,y1=560*s,1085*s; F=[]
for q in (.30,.48,.68,.86,1,1.05):
    H=(y1-y0)*q; f2=np.clip((X-560*s)/(140*s),0,1)*np.clip((1500*s-X)/(200*s),0,1); f2=f2*f2*(3-2*f2)
    S=np.where(Y<y0,Y,np.where(Y<y0+H,y0+(Y-y0)/q,Y+(y1-y0)-H)); sy=Y+(S-Y)*f2
    br=(1.05-q)*26; bl=blob(X,Y,930*s,200*s,330*s,140*s); F.append(cv2.remap(P,X,wrap(sy+bl*(q-.3)*-14),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
F=[q[:int(1175*s), int(262*s):int(1900*s)] for q in F]; sheet(F,3,'barys-roar',.56)
a=cv2.imread(OUT+'barys-run.webp',-1); b=cv2.imread(OUT+'barys-roar.webp',-1)
v=lambda a:(a[...,:3]*(a[...,3:]/255.)+np.array([110,70,40])*(1-a[...,3:]/255.)).astype(np.uint8)
a=v(a);b=v(b); W=1700; cv2.imwrite('b2.jpg',np.vstack([cv2.resize(x,None,fx=W/x.shape[1],fy=W/x.shape[1],interpolation=cv2.INTER_AREA)[:, :W] for x in(a,b)]))
