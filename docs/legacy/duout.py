import sys; exec(open('tools/dress.py').read())
AF=list(range(60,136,2))+[138,142,146,150,156]; BF=list(range(88,130,2))
def gm(k):
    m=np.maximum(*[cv2.imread(f'du/{q}/{k[0]}g{k[1:]}.png',0) for q in('isnet-general-use','u2net_human_seg')]); f=f'du/{k[0]}m/g{k[1:]}.png'
    return cv2.imread(f,0) if os.path.exists(f) else m
def rival(k,m):
    im=cv2.imread(f'du/{k[0]}/{k[1:]}.jpg').astype(np.float32)/255; m=m.astype(np.float32)/255; ys,xs=np.where(m>.5)
    if len(xs)<3000: return None
    lb,n=label(m>.3); ct=np.bincount(lb.ravel()); ct[0]=0; m=m*cv2.dilate((ct[lb]>ct.max()*(.06 if k[0]=='b' else .02)).astype(np.uint8),np.ones((5,5)))
    ys,xs=np.where(m>.3); x0,x1,y0,y1=max(0,xs.min()-14),min(im.shape[1],xs.max()+14),max(0,ys.min()-14),min(im.shape[0],ys.max()+14)
    c=im[y0:y1,x0:x1]; a=m[y0:y1,x0:x1]; L=c@np.array([.114,.587,.299],np.float32); warm=c[...,2]-c[...,0]
    skin=np.clip((warm+(.10 if k[0]=='b' else .005))*14,0,1)*np.clip((L-(.27 if k[0]=='b' else .17))*9,0,1); skin=gaussian_filter(skin,1)[...,None]
    x=np.clip((L-.015)/max(.2,float(np.percentile(L[a>.5],93))),0,1)**.75; x=np.clip(gaussian_filter(x,.7),0,1)[...,None]      # night-blue iron, lit from the sunset side
    lo,mi,hi=np.array([.14,.075,.055]),np.array([.42,.27,.20]),np.array([.80,.66,.54])
    y=np.where(x<.5,lo+(mi-lo)*x*2,mi+(hi-mi)*(x-.5)*2)
    t=np.clip(L*1.5,0,1)[...,None]; s=np.array([.17,.24,.42])*(1-t)+np.array([.58,.72,.96])*t; y=y*(1-skin)+s*skin
    ga=gaussian_filter(a,1); warm_rim=np.clip(ga-gaussian_filter(np.roll(a,(6,-6),(0,1)),3.5),0,1)[...,None]; cool=np.clip(ga-gaussian_filter(np.roll(a,(4,5),(0,1)),2),0,1)[...,None]
    y=y*(1-warm_rim*.85)+warm_rim*.85*np.array([.30,.60,1.0]); y=y*(1-cool*.5)+cool*.5*np.array([.85,.68,.48])
    c=fill(np.clip(y,0,1).astype(np.float32),a); z=np.dstack([c,a]).astype(np.float32); z=kuw(z,3); al=np.clip((gaussian_filter(z[...,3],.7)-.3)/.4,0,1); return (np.dstack([np.clip(z[...,:3],0,1),al])*255).astype(np.uint8),(x0,y0)
def trim(p,o):
    a=p[...,3]; ys,xs=np.where(a>20); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; return p[y0:y1,x0:x1],(o[0]+x0,o[1]+y0)

def pack(S,name,scale,suf,q,W):
    R=[]; order=sorted(range(len(S)),key=lambda i:-S[i][0].shape[0]); x=y=row=0; pos={}
    ims=[cv2.resize(p,(max(2,round(p.shape[1]*scale)),max(2,round(p.shape[0]*scale))),interpolation=cv2.INTER_AREA) for p,_ in S]
    for i in order:
        h,w=ims[i].shape[:2]
        if x+w>W: x=0; y+=row+2; row=0
        pos[i]=(x,y,w,h); x+=w+2; row=max(row,h)
    A=np.zeros((y+row,W,4),np.uint8)
    for i,(a,b,w,h) in pos.items(): A[b:b+h,a:a+w]=ims[i]
    cv2.imwrite(OUT+name+suf+'.webp',A,[cv2.IMWRITE_WEBP_QUALITY,q]); print(name+suf,A.shape,os.path.getsize(OUT+name+suf+'.webp')//1024,'KB'); return [pos[i] for i in range(len(S))]

if __name__=='__main__' and 'save' in sys.argv:
    G=[];V=[];J=[];keys=[f'a{i:03d}' for i in AF]+[f'b{i:03d}' for i in BF]
    for k in keys:
        p,o,P=dress(k,gm(k)); G.append(trim(p,o)); f=f'du/{k[0]}m/r{k[1:]}.png'; r=rival(k,cv2.imread(f,0)) if os.path.exists(f) else None; V.append(trim(*r) if r else (np.zeros((4,4,4),np.uint8),(1900,500))); J.append([P[6]+o,P[5]+o]); print(k,end=' ',flush=True)
    gy=np.array([g[1][1]+g[0].shape[0] for g in G],float); n=len(AF)
    e=np.pad(gy[:n],4,mode='edge'); gy[:n]=gaussian_filter(np.array([e[i:i+9].max() for i in range(n)]),1.2); gy[n:]=1080
    D={}
    for suf,sc,q,W in(('',.72,82,4000),('-m',.40,78,2400)):
        a=pack(G,'duel-gold',sc,suf,q,W); b=pack(V,'duel-dark',sc,suf,q,W); D[suf]=[[*a[i],*b[i]] for i in range(len(G))]
    meta=dict(src=AF+BF,n=n,o=[[round(G[i][1][0]),round(G[i][1][1]-gy[i]),G[i][0].shape[1],G[i][0].shape[0],round(V[i][1][0]),round(V[i][1][1]-gy[i]),V[i][0].shape[1],V[i][0].shape[0]] for i in range(len(G))],j=[[round(float(v)-(gy[i] if c else 0)) for u in J[i] for c,v in enumerate(u)] for i in range(len(G))],a=D[''],m=D['-m'])
    json.dump(meta,open('../kaif/assets/fig/duel.json','w'),separators=(',',':'))
    json.dump(meta,open('du/meta.json','w'))
