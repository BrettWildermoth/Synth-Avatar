import numpy as np, sys
from PIL import Image
import os
HERE=os.path.dirname(os.path.abspath(__file__))
U=os.path.join(HERE,'..','..','assets','source','gemini')+os.sep
names={k:k for k in ['base', 'piping_off', 'concerned', 'puzzled', 'thinking', 'happy', 'mouth_ah', 'mouth_oo', 'mouth_small', 'halfblink', 'blink']}
L=lambda k: np.asarray(Image.open(U+names[k]+'.jpg').convert('RGB')).astype(np.float32)
b=L('base'); g=b.mean(2)
def shift(a,b):
    A=np.fft.fft2(a-a.mean());B=np.fft.fft2(b-b.mean())
    R=A*np.conj(B);R/=np.abs(R)+1e-9;r=np.abs(np.fft.ifft2(R))
    y,x=np.unravel_index(r.argmax(),r.shape);H,W=r.shape
    return (y if y<H/2 else y-H, x if x<W/2 else x-W)
# face box approx (from visual): x 330-530, y 140-330
fy0,fy1,fx0,fx1=130,340,320,540
for k in names:
    if k=='base':continue
    v=L(k); d=np.abs(v-b).mean(2)
    m=np.ones_like(d,bool); m[fy0:fy1,fx0:fx1]=False
    # rows/cols where diff >25
    big=d>30
    ys,xs=np.where(big)
    print(f"{k:12s} shift={shift(v.mean(2),g)} face={d[fy0:fy1,fx0:fx1].mean():5.1f} outside={d[m].mean():5.1f} p95out={np.percentile(d[m],95):5.1f} bigpx={big.sum():7d}",
      f"bbox_big=({xs.min() if len(xs) else -1},{ys.min() if len(ys) else -1})-({xs.max() if len(xs) else -1},{ys.max() if len(ys) else -1})")
