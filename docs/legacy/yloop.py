import cv2,numpy as np
ns=list(range(24,236,2)); T={}
for n in ns:
    f=cv2.imread(f'seq/yurt/{n:03d}.png').astype(np.float32); m=cv2.imread(f'seq/yurt/h{n:03d}.png',0)/255.
    T[n]=cv2.resize((f*m[...,None]).astype(np.float32),(220,208),interpolation=cv2.INTER_AREA)
w=cv2.createHanningWindow((220,208),cv2.CV_32F); R=[]
for i,a in enumerate(ns):
    for b in ns[i+18:i+46]:
        A,B=T[a].mean(2),T[b].mean(2); (dx,dy),_=cv2.phaseCorrelate(A,B,w)
        if abs(dx)>25 or abs(dy)>25: continue
        c=cv2.warpAffine(T[b],np.float32([[1,0,-dx],[0,1,-dy]]),(220,208)); d=np.abs(c-T[a])[10:-10,10:-10].mean()
        R.append((d,a,b,b-a,round(dx),round(dy)))
R.sort(); seen=[]
for r in R:
    if all(abs(r[1]-s[1])+abs(r[2]-s[2])>8 for s in seen): seen.append(r); print(r)
    if len(seen)>12: break
