import numpy as np, cv2, json, os, time, glob, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
shots=[('open',3),('intro',4),('optic',2.5),('pov',4),('phone',5),('check',3.5),('hud',3),('audio',2.5),('play',3.5),('poker',4.5),('end',4.5)]
dest=Path('build/base')
dest.mkdir(exist_ok=True)
W,H=1920,1080
grid=np.stack(np.meshgrid(np.arange(W),np.arange(H)),axis=-1).astype('float32')
def remap(a,f,u):
 m=grid-f*u
 m=grid-u*cv2.remap(f,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 return cv2.remap(a,m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def warp(a,src,dst):
 h=cv2.getPerspectiveTransform(np.float32(src),np.float32(dst))
 return cv2.warpPerspective(a,h,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def flow(a,b):
 dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
 dis.setFinestScale(1);dis.setVariationalRefinementIterations(3)
 return dis.calc(a,b,None)
def read(p):
 a=cv2.imread(str(p))
 a=cv2.resize(a,(W,H),interpolation=cv2.INTER_LANCZOS4)
 j=json.loads(p.with_suffix('.json').read_text())
 return a,{k:np.float32(v) for k,v in j.items()}
def write(a,j,name,i):
 p=dest/('%s_%04d'%(name,i))
 cv2.imwrite(str(p)+'.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,97])
 p.with_suffix('.json').write_text(json.dumps({k:v.tolist() for k,v in j.items()}))
def render(it):
 name,a1,a2=it
 p=Path('build/frames')/('%s_%04d.jpg'%(name,a1))
 a,j=read(p);write(a,j,name,a1)
 if a2-a1<=1:return
 b,k=read(Path('build/frames')/('%s_%04d.jpg'%(name,a2)))
 if name!='phone':
  g,h=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in [a,b]]
  f=flow(g,h);r=flow(h,g)
 for i in range(a1+1,a2):
  u=(i-a1)/(a2-a1)
  l={key:j[key]*(1-u)+k[key]*u for key in j}
  if name=='phone':
   pa,pb=warp(a,j['screen'],l['screen']),warp(b,k['screen'],l['screen'])
  else:pa,pb=remap(a,f,u),remap(b,r,1-u)
  img=cv2.addWeighted(pa,1-u,pb,u,0)
  write(img,l,name,i)
if __name__=='__main__':
 for name,sec in shots:
  if len(sys.argv)>1 and name not in sys.argv[1:]:continue
  last=int(24*sec-1)
  while not Path('build/frames/%s_%04d.jpg'%(name,last)).exists():time.sleep(.62)
  poses=sorted(int(p.stem.split('_')[-1]) for p in Path('build/frames').glob(name+'_*.jpg'))
  ts=time.time()
  with ThreadPoolExecutor(max_workers=4) as pool:
   list(pool.map(render,[(name,a,b) for a,b in zip(poses,poses[1:]+[poses[-1]])]))
  print('finished',name,time.time()-ts,flush=True)
