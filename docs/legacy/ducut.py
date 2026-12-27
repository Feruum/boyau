import os,sys,time,cv2,numpy as np,onnxruntime as ort
o_=ort.SessionOptions(); o_.intra_op_num_threads=8; o_.enable_cpu_mem_arena=False; o_.enable_mem_pattern=False
import rembg.sessions.base as b
_i=ort.InferenceSession
ort.InferenceSession=lambda p,providers=None,sess_options=None,**k:_i(p,providers=providers,sess_options=o_,**k)
from rembg import remove,new_session
from PIL import Image
s=new_session(sys.argv[1]); 
for job in sys.argv[2:]:
    d,r=job.split(':'); A,B,S=map(int,r.split(','))
    for i in range(A,B,S):
        a=cv2.imread(f'du/{d}/{i:03d}.jpg'); H,W=a.shape[:2]; f=a.astype(int); org=(f[...,2]>110)&(f[...,2]-f[...,0]>70)&(f[...,2]-f[...,1]>35)
        n,l,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(org.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25)))); st=[q for q in st[1:] if q[4]>9000 and q[0]<W*.5]
        x0=min(q[0] for q in st); x1=max(q[0]+q[2] for q in st); y0=min(q[1] for q in st); y1=max(q[1]+q[3] for q in st); print(i,x0,x1,y0,y1,end=' '); W0=os.environ.get('WHO','gr')
        for who,bx in(('g',(max(0,x0-90),max(0,y0-130),min(W,x1+95),min(H,y1+70))),('r',(min(W-300,x1+(95 if d=='a' else 20)),max(0,y0-200),min(W,x1+(1700 if i<90 else 1200)) if d=='a' else min(W,x1+1000),min(H,y1+120)))):
            if who not in W0: continue
            o=f'du/{d}m/{who}{i:03d}.png'
            if os.path.exists(o): continue
            t=time.time(); im=Image.fromarray(a[...,::-1]).crop(bx); m=remove(im,session=s,only_mask=True); q=Image.new('L',(W,H)); q.paste(m,bx[:2]); q.save(o); print(who,bx,round(time.time()-t,1),end=' ')
        print(flush=True)
