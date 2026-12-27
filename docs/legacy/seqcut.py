import glob,os,time
from rembg import remove,new_session
from PIL import Image
s=new_session('isnet-general-use'); t=time.time()
for f in sorted(glob.glob('seq/saiga/*.jpg')+glob.glob('seq/leo/*.jpg')):
    o=f[:-3]+'png'
    if not os.path.exists(o): remove(Image.open(f).convert('RGB'),session=s,only_mask=True).save(o)
print(time.time()-t)
