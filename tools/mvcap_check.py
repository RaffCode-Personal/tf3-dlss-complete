# mvcap_check.py - check recorded motion vectors against how the picture really moves.
# Usage: python mvcap_check.py <TF3-DLSS\mvcap folder>   (needs numpy, pillow)
# The camera test (Ctrl+Shift+T, debug_keys=1) records frames in pairs. For each pair this warps the
# first frame's colour by the second frame's motion vectors and compares with the second frame:
# "final" error should be well below "zero" (no motion) while the camera moves. Writes, per pair,
# <mvcap>/check/<name>.png: the colour next to the remaining error (bright = vectors wrong there).
# Depth files are D24 (low 24 bits) or, with depth_r32f in the json, the layer's R32F depth copy.
import numpy as np, json, glob, sys, os
from PIL import Image
D=sys.argv[1] if len(sys.argv)>1 else 'mvcap'
def r11g11b10(u):
    def f(bits, mbits):
        e=(bits>>mbits)&0x1f; m=bits&((1<<mbits)-1)
        v=np.where(e==0, m/(1<<mbits)*2.0**-14, (1+m/(1<<mbits))*2.0**(e.astype(np.float64)-15))
        return v
    r=f(u&0x7ff,6); g=f((u>>11)&0x7ff,6); b=f((u>>22)&0x3ff,5)
    return np.stack([r,g,b],-1)
def load(base):
    j=json.load(open(base+'.json')); w,h=j['file_w'],j['file_h']
    c=r11g11b10(np.fromfile(base+'.color.bin',np.uint32).reshape(h,w))
    mvf=np.fromfile(base+'.mvfinal.bin',np.uint32).reshape(h,w)
    mvc=np.fromfile(base+'.mv.bin',np.uint32).reshape(h,w)
    def half2(u):
        x=(u&0xffff).astype(np.uint16).view(np.float16).astype(np.float32)
        y=(u>>16).astype(np.uint16).view(np.float16).astype(np.float32)
        return np.stack([x,y],-1)
    d=np.fromfile(base+'.depth.bin',np.float32).reshape(h,w).astype(np.float64) if j.get('depth_r32f') else (np.fromfile(base+'.depth.bin',np.uint32).reshape(h,w)&0xffffff)/16777215.0
    return j,c,half2(mvf),half2(mvc),d
def sample(img,x,y):
    h,w=img.shape[:2]
    x=np.clip(x,0,w-1.001); y=np.clip(y,0,h-1.001)
    x0=np.floor(x).astype(int); y0=np.floor(y).astype(int); fx=(x-x0)[...,None]; fy=(y-y0)[...,None]
    a=img[y0,x0]; b=img[y0,x0+1]; c=img[y0+1,x0]; d=img[y0+1,x0+1]
    return (a*(1-fx)+b*fx)*(1-fy)+(c*(1-fx)+d*fx)*fy
def tm(c): return np.clip((c/(1+c))**(1/2.2)*255,0,255).astype(np.uint8)
caps=sorted(glob.glob(D+'/cap*.json'))
bases=[c[:-5] for c in caps]
out=os.path.join(D,'check'); os.makedirs(out,exist_ok=True)
for i in range(0,len(bases),2):
    a,b=bases[i],bases[i+1]
    ja,ca,_,_,da=load(a); jb,cb,mvf,mvc,db=load(b)
    h,w=cb.shape[:2]
    yy,xx=np.mgrid[0:h,0:w].astype(np.float64)
    # file pixel p corresponds to render pixel 2p (+0.5 centre). mv in render px; in file px /2
    def err(mv):
        px=xx+mv[...,0]/2; py=yy+mv[...,1]/2
        warped=sample(ca,px,py)
        return np.abs(tm(warped).astype(float)-tm(cb).astype(float)).mean(-1), warped
    e0,_=err(np.zeros_like(mvf)); ef,wf=err(mvf); ec,_=err(mvc)
    name=os.path.basename(b)
    mag=np.linalg.norm(mvf,axis=-1)
    print(f"{name:45s} |mv| med {np.median(mag):6.2f} max {mag.max():7.2f}  err zero {e0.mean():5.2f}  cam {ec.mean():5.2f}  final {ef.mean():5.2f}")
    # save visual: color b, error final, error zero
    viz=np.concatenate([tm(cb), np.repeat(np.clip(ef*4,0,255).astype(np.uint8)[...,None],3,-1)],1)
    Image.fromarray(viz).save(f'{out}/{name}.png')
