import os,sys,math,json,subprocess,time
from pathlib import Path
from functools import lru_cache
from math import sin,cos,pi
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFilter,ImageChops
from mats import font,hand,out
from sequence import shots,W,H
cv2.setNumThreads(1)
base=Path('build/base');preview=Path('build/comps');preview.mkdir(exist_ok=True)
white=(250,251,244);mint=(114,255,211);pale=(203,231,222);amber=(255,210,144);night=(7,23,27);shadow=(0,10,16)
def ease(t):
 t=min(1,max(0,t));return t*t*(3-2*t)
def E(t,start,d=.37):return ease((t-start)/d)
def alpha(c,v):return (*c,round(max(0,min(1,v))*255))
def text(d,x,y,msg,size=40,key='b',color=white,v=1,anchor='lm',spacing=0):
 if v<=0:return
 f=font(size,key)
 if spacing:
  if anchor=='mm':x-=(f.getlength(msg)+spacing*(len(msg)-1))/2
  for ch in msg:
   d.text((x,y),ch,fill=alpha(color,v),font=f,anchor='lm')
   x+=f.getlength(ch)+spacing
 else:d.text((x,y),msg,fill=alpha(color,v),font=f,anchor=anchor)
def phrase(d,t,x,y,txt,size,key,col,delay,dur=.39,anc='lm',spacing=0):
 p=E(t,delay,dur);text(d,x,y+round((1-p)*24),txt,size,key,col,p,anc,spacing)
def line(d,p,c=white,v=1,w=3):
 if v>0:d.line([tuple(np.int32(np.round(pt))) for pt in p],fill=alpha(c,v),width=w,joint='curve')
def dot(d,x,y,r,c=white,v=1,th=0):
 b=(round(x-r),round(y-r),round(x+r),round(y+r))
 if th>0:d.ellipse(b,outline=alpha(c,v),width=th)
 else:d.ellipse(b,alpha(c,v))
def logo(d,x,y,s=1,c=mint,v=1):
 for j in (-1,1):
  x0=x+j*20*s
  pts=[]
  for i in range(65):
   a=2*pi*i/64;xx=cos(a);yy=sin(a)
   px=math.copysign(abs(xx)**.67,xx);py=math.copysign(abs(yy)**.67,yy)
   pts.append((x0+px*(17-2*py)*s,y+py*14*s))
  line(d,pts,c,v,round(4.9*s))
 line(d,[(x-5*s,y-6*s),(x+5*s,y-6*s)],c,v,round(5*s))
 dot(d,x+20*s,y,5.3*s,c,v)
def tag(d,t,x,y,msg,delay=0,col=mint):
 v=E(t,delay,.27);line(d,[(x,y),(x+56*v,y)],col,v,4)
 text(d,x+76,y,msg,32,'m',col,v,'lm',3)
def brackets(d,x1,y1,x2,y2,L,sz,c,v):
 for x,dx in [(x1,1),(x2,-1)]:
  for y,dy in [(y1,1),(y2,-1)]:
   line(d,[(x+dx*L,y),(x,y),(x,y+dy*L)],c,v,sz)
def focus(d,p,c,v=1,margin=9,w=6,full=False):
 if v<=.001:return
 p=np.array(p);a=p.mean(axis=0);r=p+(p-a)*margin/(np.linalg.norm(p-a,axis=1).reshape(-1,1)+.01)
 for i,z in enumerate(r):
  u=r[(i+1)%4];q=r[i-1]
  b=z+.5*(q-z) if full else z+.26*(q-z)
  h=z+.5*(u-z) if full else z+.26*(u-z)
  line(d,[b,z,h],night,v*.69,w+6)
  line(d,[b,z,h],c,v,w)
def pill(d,x,y,w,h,color,v=.87,stroke=None,sw=2,r=None):
 d.rounded_rectangle((x,y,x+w,y+h),h/2 if r==None else r,alpha(color,v),outline=alpha(stroke,v*.68) if stroke else None,width=sw)
def speaker(d,x,y,t,amp=26,v=1,col=mint,n=17):
 for j in range(n):
  k=j-(n-1)*.5
  r=(4+amp*(.05+.95*abs(sin(t*8-k*.69)*cos(t*4.7+k*.18)))*(1-abs(k)/(n*.51))**.45)
  d.rounded_rectangle((x+k*10-2,y-r,x+k*10+3,y+r),2,alpha(col,v))
def render_logo(d,x,y,s=1,v=1):
 logo(d,x+37*s,y,s,mint,v)
 text(d,x+103*s,y,'MINGJU',round(33*s),'eb',white,v,'lm',6*s)
@lru_cache(64)
def tile(n,w):
 h=round(w*1.375)
 im=Image.open('build/mats/'+n+'.png').convert('RGBA').resize((w,h),Image.Resampling.LANCZOS)
 mask=Image.new('L',im.size,0);ImageDraw.Draw(mask).rounded_rectangle((0,0,w-1,h-1),radius=round(w*.117),fill=255);im.putalpha(mask)
 return im
def showtile(im,n,x,y,w,v=1):
 if v<=0:return
 tt=tile(n,w)
 if v<1:
  tt=tt.copy();tt.putalpha(tt.getchannel('A').point(lambda i:i*v))
 im.alpha_composite(tt,(int(x),int(y)))
Y,X=np.mgrid[0:H,0:W].astype(np.float32);X/=W;Y/=H
def ramp(u):
 q=np.clip(u,0,1)
 return q*q*(3-2*q)
lut=np.clip((np.arange(256)-105)*1.064+106,0,255).astype('uint8')
@lru_cache(18)
def shade(name):
 m=.19*ramp(((X-.5)**2+(Y-.5)**2)*2.42)
 if name=='open':m+=.85*ramp((.556-X)/.366)
 if name=='intro':m+=.38*ramp((.53-X)/.41)
 if name in ['optic']:m+=.62*ramp((.49-X)/.44)
 if name=='end':m+=.21*ramp((.40-Y)/.35)+.48*ramp((Y-.65)/.29)
 if name in ['check','poker']:m+=.92*ramp((.452-X)/.289)
 if name in ['hud','pov']:m+=.61*ramp((.36-Y)/.30)+.28*ramp((Y-.77)/.24)
 if name=='audio':m+=.64*ramp((X-.46)/.45)
 if name=='play':m+=.58*ramp((.485-Y)/.33)
 return Image.fromarray(np.uint8(np.minimum(1,m)*255))
def dim(bg,opacity):
 return Image.composite(Image.new('RGB',(W,H),shadow),bg,opacity)
def read(name,i):
 p=base/('%s_%04d'%(name,i));a=cv2.imread(str(p)+'.jpg')
 im=Image.fromarray(cv2.cvtColor(cv2.LUT(a,lut),cv2.COLOR_BGR2RGB))
 return dim(im,shade(name)),json.loads(p.with_suffix('.json').read_text())
def hilite(bg,points,strength=.45,radius=22):
 mask=Image.new('L',bg.size);d=ImageDraw.Draw(mask)
 for p,c in points:
  if c<=0:continue
  pts=np.float32(p);d.polygon([tuple(x) for x in pts],fill=int(255*c))
 mask=mask.filter(ImageFilter.GaussianBlur(radius))
 return Image.composite(bg,dim(bg,Image.new('L',bg.size,int(255*strength))),mask)
def overlay(bg,layer):
 return Image.alpha_composite(bg.convert('RGBA'),layer).convert('RGB')
def panel(bg,t,u,marks):
 # live scene moves from full-frame viewfinder into the phone
 size=(1560,726)
 app=Image.new('RGBA',size,(9,24,29,255))
 d=ImageDraw.Draw(app)
 v=E(t,.32,.8)
 content=E(t,.66,.38)
 x0=112;y0=90
 logo(d,x0,y0,1.18,mint,content)
 text(d,183,y0,'明局',48,'b',white,content)
 text(d,327,y0,'麻将练习',36,'m',pale,content)
 text(d,1482,y0,'眼镜已连接',32,'m',mint,content,'rm')
 dot(d,1291,y0,8,mint,content)
 line(d,[(64,149),(1498,149)],pale,.21*content,2)
 text(d,86,218,'实时画面',38,'m',white,content)
 dot(d,282,218,8,mint,content*(.75+.25*sin(t*6)))
 text(d,755,218,'手牌',39,'b',white,content)
 text(d,930,218,'14 张',32,'m',pale,E(t,1.58),'rm')
 text(d,755,452,'已打出的牌',39,'b',white,E(t,2.11))
 text(d,1092,452,'20 张',32,'m',pale,E(t,3.08),'rm')
 for i,n in enumerate(hand):
  a=E(t,.93+.047*i,.20)
  showtile(app,n,756+51*i,285+int(15*(1-a)),47,a)
 for i,n in enumerate(sum(out,[])):
  a=E(t,2.27+i*.049,.21)
  x=756+(i%10)*54+(i%10//5)*30;y=502+(i//10)*71
  showtile(app,n,x,y+int(14*(1-a)),46,a)
  if n=='E' and t>3.35:
   e=E(t,3.36,.5)
   d.rounded_rectangle((x-3,y-3,x+48,y+65),7,outline=alpha(mint,e),width=5)
 text(d,1414,556,'东风',35,'m',mint,E(t,3.28),'mm')
 text(d,1414,606,'× 3',39,'e',mint,E(t,3.41),'mm')
 pill(d,1150,184,348,67,(19,58,56),content,None,0,19)
 text(d,1324,218,'手机 AI 分析中' if t<3.66 else '手机 AI 已识别',36,'m',mint,content,'mm')
 # use animated POV content in the screen
 feed,j=read('pov',round(95-76*ease(t/5)))
 w=round(1000+(611-1000)*v)
 h=round(w*9/16);x=round(280+(85-280)*v);y=round(82+(277-82)*v)
 feed=feed.resize((w,h),Image.Resampling.LANCZOS)
 app.paste(feed,(x,y))
 if v>.75:
  brackets(d,x+17,y+17,x+w-17,y+h-17,23,3,mint,v)
  if t<3.4:
   a=E(t,.92,2.47)
   line(d,[(x+22,y+30+a*(h-60)),(x+w-22,y+30+a*(h-60))],mint,.74,3)
  for pt in j['east']:
   if t>3.38:focus(d,np.float32(pt)*w/1920+[x,y],mint,E(t,3.38),4,3)
 # front camera and home indicator
 pill(d,17,288,30,150,(2,6,9),1)
 dot(d,32,411,8,(22,38,43))
 pill(d,651,703,258,6,pale,.69)
 mask=Image.new('L',size);ImageDraw.Draw(mask).rounded_rectangle((0,0,1559,725),radius=95,fill=255)
 app=Image.alpha_composite(Image.new('RGBA',size,(9,24,29,255)),app)
 app.putalpha(mask)
 tr=cv2.getPerspectiveTransform(np.float32([[0,0],[1560,0],[1560,726],[0,726]]),np.float32(marks['screen']))
 img=cv2.warpPerspective(np.asarray(app),tr,(W,H),flags=cv2.INTER_CUBIC)
 return overlay(bg,Image.fromarray(img))
def pulse(d,x,y,t,offset,rate,r0,r1,c,count=3):
 for k in range(count):
  a=t-offset-rate*k
  if 0<a<rate*count:
   u=a/(rate*count)
   dot(d,x,y,r0+(r1-r0)*u,c,.82*(1-u)**1.7*min(1,u*10),4)
def paint(name,i):
 t=i/24;length=dict(shots)[name];u=t/length
 bg,m=read(name,i)
 ly=Image.new('RGBA',bg.size);d=ImageDraw.Draw(ly)
 if name=='open':
  tag(d,t,127,322,'麻将练习',.18)
  phrase(d,t,116,480,'东风',150,'b',white,.45)
  phrase(d,t,120,655,'留，还是打？',82,'m',mint,1.12)
 if name=='intro':
  render_logo(d,126,320,1.16,E(t,.16))
  phrase(d,t,114,511,'明局',172,'b',white,.31,.5,'lm',7)
  phrase(d,t,128,691,'AI 训练眼镜',67,'m',mint,.6,.52,'lm',2)
 if name=='optic':
  tag(d,t,126,365,'同桌已同意',0)
  phrase(d,t,117,518,'开启练习',101,'b',white,.25)
  x,y=m['led'];v=E(t,.42)
  pulse(d,x,y,t,.38,.45,39,150,mint,4)
  dot(d,x,y,8,mint,v)
  line(d,[(132,641),(176,641)],mint,v,5)
  text(d,205,641,'采集指示灯亮起',39,'m',pale,v)
 if name=='pov':
  v=E(t,0,.26)*(1-E(t,3.68,.3))
  brackets(d,73,64,1847,1016,60,4,mint,.87*v)
  x=135;y=132
  dot(d,x,y,12,mint,v)
  text(d,x+36,y,'眼镜视角',42,'m',white,v)
  r=E(t,1.86)*v
  for j in range(3):
   a=(t*1.35-j*.21)%1
   line(d,[(1460+22*j,121),(1470+22*j,132),(1460+22*j,143)],mint,r*(.4+sin(pi*a)*.6),4)
  text(d,1772,y,'实时回传手机',38,'m',mint,r,'rm')
  u0=E(t,.21,2.2)
  if 0<u0<1:
   xx=90+1740*u0
   line(d,[(xx,203),(xx,888)],mint,.95*sin(pi*u0)**.4,4)
   for j in range(1,63):line(d,[(xx-j*2,205),(xx-j*2,886)],mint,.23*sin(pi*u0)*(1-j/63),2)
  for j,pt in enumerate(m['hand']):
   c=E(t,.32+j*.125,.16)*(1-E(t,2.67,.45))
   a=np.array(pt[2:]).mean(axis=0)
   dot(d,a[0],a[1]+28,6,mint,c)
  for j,pt in enumerate(m['east']):focus(d,pt,mint,E(t,1.15+j*.19)*.76*(1-E(t,3.31)),7,4)
 if name=='phone':
  bg=panel(bg,t,u,m)
 if name=='check':
  steps=[E(t,a,.29) for a in (.77,1.27,1.77)]
  n=sum(1 for v in steps if v>.38)
  bg=hilite(bg,list(zip(m['east'],steps)),.38*E(t,.44),9)
  tag(d,t,115,332,'桌面识别')
  phrase(d,t,107,468,'东风已出',92,'b',white,.15)
  text(d,109,654,str(n),174,'e',mint,E(t,.82))
  text(d,243,685,'张',63,'m',white,E(t,.82))
  phrase(d,t,117,816,'手里这张无法成对',41,'m',pale,1.93)
  for j,(pt,v) in enumerate(zip(m['east'],steps)):
   focus(d,pt,mint,v,11,7,True)
   p=np.array(pt).mean(axis=0)
   if v and v!=1:dot(d,*p,100+35*v,mint,1-v,3)
 if name=='hud':
  tag(d,t,118,118,'镜片 HUD')
  v=E(t,.4)
  pt=np.array(m['hand'][-1]);px,py=pt[:2].mean(axis=0)
  bg=hilite(bg,[(pt,v)],.32*v,10)
  brackets(d,69,61,1851,1019,53,3,mint,.71)
  focus(d,pt,mint,v,14+3*sin(t*5),7,True)
  y=py-105+9*sin(5.2*t)
  d.polygon([(px-24,y),(px+24,y),(px,y+25)],alpha(mint,v))
  line(d,[(px-20,y-21),(px,y-4),(px+20,y-21)],mint,v,5)
  pill(d,1350,320,459,137,night,v*.93,mint,3,35)
  text(d,1580,388,'建议打东风',67,'b',mint,v,'mm')
  line(d,[(px,459),(px,y-29)],mint,v,3)
 if name=='audio':
  x,y=m['pad']
  pulse(d,x,y,t,0,.47,91,357,mint,5)
  tag(d,t,1171,387,'镜腿内侧',.06)
  phrase(d,t,1166,514,'骨传导耳机',97,'b',white,.21)
  speaker(d,1364,663,t,39,E(t,.35),mint,39)
 if name=='play':
  v=E(t,0)
  pill(d,106,74,756,265,night,.92*v,mint,2,39)
  speaker(d,206,145,t,30,v,mint,11)
  text(d,301,144,'打东风',56,'b',white,v)
  a=E(t,.72)
  text(d,154,257,'听',48,'m',mint,a)
  for k,(label,n) in enumerate([('三条','b3'),('六条','b6')]):
   c=E(t,.93+.62*k)
   showtile(ly,n,271+272*k,210,67,c)
   text(d,364+272*k,255,label,48,'m',white,c)
  for j,pt in enumerate(m['hand'][-3:-1]):
   focus(d,pt,mint,E(t,1.1+.12*j),5,5)
  focus(d,m['hand'][-1],mint,(1-E(t,1.39,.2))*v,7,6)
 if name=='poker':
  tag(d,t,109,334,'斗地主练习',.04)
  phrase(d,t,103,465,'出顺子',98,'b',white,.29)
  phrase(d,t,101,608,'4 – 9',116,'e',mint,.63)
  phrase(d,t,113,749,'留一对 Q',53,'m',white,2.16)
  for j,pt in enumerate(m['cards'][:6]):
   x,y=np.array(pt[0])
   dot(d,x+22,y-22,9,mint,E(t,.805+.056*j,.13)*(1-E(t,2.0,.27)))
 if name=='end':
  v=E(t,.14)
  logo(d,717,154,1.37,mint,v)
  phrase(d,t,803,154,'明局',81,'b',white,.12,.43)
  text(d,995,161,'AI 训练眼镜',48,'m',pale,v)
  phrase(d,t,960,858,'下一手，你来定。',74,'b',white,1.37,.56,'mm',4)
  phrase(d,t,960,981,'产品概念演示   ·   仅用于全员知情同意的练习局',30,'r',pale,.29,.44,'mm',1)
 img=overlay(bg,ly)
 if name=='open' and t<.15:img=Image.blend(Image.new('RGB',img.size,shadow),img,E(t,-.032,.185))
 if name=='end' and t>4.08:img=Image.blend(img,Image.new('RGB',img.size,shadow),E(t,4.08,.38))
 return img
def preview_frame(name,t):
 i=round(t*24)
 if (base/('%s_%04d.json'%(name,i))).exists():
  paint(name,i).save(preview/('%s_%04d.jpg'%(name,i)),quality=96)
if __name__=='__main__':
 if 'compose' not in sys.argv:
  for name,l in shots:
   for t in [l*.42,l*.83]:preview_frame(name,t)
  for name,t in [('phone',.15),('phone',.62),('play',1.91),('open',.4),('pov',2.32),('end',2.91)]:preview_frame(name,t)
 else:
  ff=subprocess.Popen(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate','24','-i','-','-i','build/mix.wav','-i','build/明局.srt','-map','0:v:0','-map','1:a:0','-map','2:s:0','-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-threads','7','-crf','15','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','224k','-ar','48000','-c:s','mov_text','-metadata:s:a:0','language=zho','-metadata:s:s:0','language=zho','-metadata:s:s:0','handler_name=简体中文','-disposition:s:0','0','-movflags','+faststart','-metadata','title=明局 AI 训练眼镜｜下一手，你来定。','明局-AI智能眼镜-产品概念片.mp4'],stdin=subprocess.PIPE)
  with ThreadPoolExecutor(max_workers=4) as pool:
   for name,l in shots:
    ts=time.time()
    for i,img in enumerate(pool.map(lambda idx:paint(name,idx),range(round(24*l)))):
     ff.stdin.write(img.tobytes())
    print(name,'finished',round(time.time()-ts,1),flush=True)
  ff.stdin.close();assert ff.wait()==0
