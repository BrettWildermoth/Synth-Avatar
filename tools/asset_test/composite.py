import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont
from scipy import ndimage as ndi
import os
HERE=os.path.dirname(os.path.abspath(__file__))
U=os.path.join(HERE,'..','..','assets','source','gemini')+os.sep
names={k:k for k in ['base', 'blink', 'halfblink', 'mouth_small', 'mouth_ah', 'mouth_oo', 'happy', 'thinking', 'puzzled', 'concerned', 'piping_off']}
L=lambda k: np.asarray(Image.open(U+names[k]+'.jpg').convert('RGB')).astype(np.float32)
b=L('base')
fy0,fy1,fx0,fx1=120,350,310,550
out={}
for k in names:
    if k in('base','piping_off'):continue
    v=L(k); d=np.abs(v-b).max(2)
    m=np.zeros(d.shape,bool); sub=d[fy0:fy1,fx0:fx1]>28
    sub=ndi.binary_opening(sub,iterations=1); sub=ndi.binary_dilation(sub,iterations=10)
    m[fy0:fy1,fx0:fx1]=sub
    mf=ndi.gaussian_filter(m.astype(np.float32),6)[...,None]
    c=b*(1-mf)+v*mf
    ys,xs=np.where(m)
    out[k]=(c,(xs.min(),ys.min(),xs.max(),ys.max()),mf[...,0])
    # seam metric: diff between composite and the true variant in a ring just outside the mask
    ring=ndi.binary_dilation(m,iterations=8)&~m
    print(f"{k:12s} mask bbox x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()}  {xs.max()-xs.min()}x{ys.max()-ys.min()}px  ring err={np.abs(c-v).max(2)[ring].mean():.1f}")
# contact sheet: face crops at display scale (crop 3:5 then scale to 480x800 => s=800/1264)
s=800/1264
cx0,cx1,cy0,cy1=300,560,100,380
tiles=[]
def tile(img,label):
    t=Image.fromarray(np.clip(img,0,255).astype(np.uint8)).crop((cx0,cy0,cx1,cy1))
    t=t.resize((int((cx1-cx0)*s*1.5),int((cy1-cy0)*s*1.5)),Image.LANCZOS)  # 1.5x display size for viewing
    dr=ImageDraw.Draw(t); dr.rectangle((0,0,t.width,18),fill=(0,0,0)); dr.text((4,3),label,fill=(255,255,255))
    return t
tiles.append(tile(b,'base'))
for k,(c,_,_) in out.items(): tiles.append(tile(c,k+' (composited)'))
W,H=tiles[0].size; cols=5; rows=(len(tiles)+cols-1)//cols
sheet=Image.new('RGB',(cols*W,rows*H),(20,20,20))
for i,t in enumerate(tiles): sheet.paste(t,((i%cols)*W,(i//cols)*H))
sheet.save(os.path.join(HERE,'face_composite_test.png'))
# full display preview: base cropped to 3:5, scaled to 480x800, with blink composite side by side + piping glow layer
def disp(img):
    w=int(1264*0.6); x0=(848-w)//2
    return Image.fromarray(np.clip(img,0,255).astype(np.uint8)).crop((x0,0,x0+w,1264)).resize((480,800),Image.LANCZOS)
po=L('piping_off'); glow=np.clip(b-po,0,255)
# tint glow amber to demo DMA2D recolour
lum=glow.max(2,keepdims=True); amber=po+lum*np.array([1.0,0.55,0.1])
red=po+lum*np.array([1.0,0.15,0.15])
prev=Image.new('RGB',(480*4+30,800),(20,20,20))
for i,(img,lab) in enumerate([(b,'idle (base)'),(out['thinking'][0],'thinking'),(amber,'piping tinted amber'),(red,'error: piping red')]):
    p=disp(img); ImageDraw.Draw(p).text((8,8),lab,fill=(255,255,255)); prev.paste(p,(i*490,0))
prev.save(os.path.join(HERE,'display_preview_480x800.png'))
