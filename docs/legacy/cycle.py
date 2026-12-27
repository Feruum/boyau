import cv2,numpy as np,glob
for n in('saiga','leo'):
    M=[cv2.imread(f,0) for f in sorted(glob.glob(f'seq/{n}/*.png'))]; R=[]; st=[]
    for m in M:
        k=(m>127).astype(np.uint8); nl,l,s,c=cv2.connectedComponentsWithStats(k); j=1+np.argmax(s[1:,4]); k=(l==j)
        ys,xs=np.where(k); st.append((s[j][0],s[j][1],s[j][2],s[j][3],s[j][4])); y0=np.percentile(ys,0.5);h=ys.max()-y0
        cx=np.median(xs); w=np.sqrt(k.sum()); A=np.float32([[300/w,0,300-cx*300/w],[0,300/w,300-np.median(ys)*300/w]]); a=cv2.warpAffine(k.astype(np.uint8),A,(600,600)); a[:330]=0; R.append(a)
    print(n,len(M),st[0],st[len(st)//2],st[-1]); N=len(R); L=[]
    for s in range(N):
        for e in range(s+14,min(N,s+40)):
            i=(R[s]&R[e]).sum()/max((R[s]|R[e]).sum(),1); L.append((round(float(i),3),s,e,e-s))
    print(sorted(L,reverse=True)[:14])
