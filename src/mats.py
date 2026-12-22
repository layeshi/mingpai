from PIL import Image, ImageDraw, ImageFont
import glob,math
from pathlib import Path
from functools import lru_cache
find=lambda s:glob.glob('/System/Library/AssetsV2/*Font*/**/'+s,recursive=True)[0]
ping=find('PingFang.ttc');kai=find('Kaiti.ttc');avenir='/System/Library/Fonts/Avenir Next.ttc'
@lru_cache(None)
def font(n,key='b'):
 f,i={'b':(ping,11),'m':(ping,7),'r':(ping,3),'l':(ping,15),'e':(avenir,2),'eb':(avenir,0),'en':(avenir,7),'song':('/System/Library/Fonts/Supplemental/Songti.ttc',0),'kai':(kai,5),'poker':('/System/Library/Fonts/Supplemental/Georgia Bold.ttf',0)}[key]
 return ImageFont.truetype(f,round(n),index=i)
def center(d,x,y,t,f,c,stroke=0):
 x0,y0,x1,y1=d.textbbox((0,0),t,font=f)
 d.text((x-(x0+x1)/2,y-(y0+y1)/2),t,font=f,fill=c,stroke_width=stroke,stroke_fill=c)
hand=['w1','w2','w3','w4','w5','w6','p5','p5','p7','p8','p9','b4','b5','E']
out=[['N','p1','E','b2','w9'],['R','w8','b9','E','p3'],['b7','E','S','w9','p4'],['W','p2','w7','G','b8']]
cards=['4s','5h','6c','7d','8s','9h','Qc','Qd']
lead=['3h','4c','5d','6s','7h','8c']
cream='#fff6df';red='#ba1a15';blue='#0c2041';jade='#006046'
def tile(name):
 im=Image.new('RGB',(480,660),cream);d=ImageDraw.Draw(im)
 def circle(x,y,r,fill=None,outline=None,w=0):
  d.ellipse((x-r,y-r,x+r,y+r),fill,outline,width=w)
 def dot(x,y,r,c):
  circle(x,y,r,c);circle(x,y,r*.77,None,cream,max(3,round(r*.064)))
  circle(x,y,r*.45,cream);circle(x,y,r*.285,red if r>105 else c)
  for j in range(12):
   a=j*math.pi/6;circle(x+r*.58*math.cos(a),y+r*.58*math.sin(a),r*.046,cream)
 def stick(x,y,r,col):
  for k in (-1,1):
   d.rounded_rectangle((x-.195*r,y-r*.77,x+.195*r,y+r*.77),r*.17,col)
   for h in [-.80,0,.80]:
    d.rounded_rectangle((x-.28*r,y+(h-.124)*r,x+.28*r,y+(h+.124)*r),r*.09,col)
   d.line((x-.072*r,y-.643*r,x-.072*r,y-.182*r),cream,round(.043*r))
   d.line((x-.072*r,y+.17*r,x-.072*r,y+.641*r),cream,round(.043*r))
 if len(name)==1:
  center(d,240,326,dict(E='東',W='西',N='北',S='南',G='發',R='中')[name],font(418,'kai'),dict(G=jade,R=red).get(name,blue),4)
 elif name[0]=='w':
  n=int(name[1]);center(d,240,170,'一二三四五六七八九'[n-1],font(306,'kai'),blue,4);center(d,240,458,'萬',font(307,'kai'),red,3)
 else:
  n=int(name[1])
  rows={1:[1],2:[1,1],3:[1,1,1],4:[2,2],5:[2,1,2],6:[2,2,2],7:[3,2,2],8:[2,2,2,2],9:[3,3,3]}[n]
  for i,num in enumerate(rows):
   for j in range(num):
    y=330+(i-(len(rows)-1)/2)*{1:0,2:248,3:189,4:140}[len(rows)]
    x=240+(j-(num-1)/2)*({1:0,2:208,3:132}[num])+(i-1)*108*(n==3)
    if n==7 and not i:y+=(j-1)*36
    col=[jade,blue,red,blue][i%4]
    if n==5:col=red if i==1 else (blue if name[0]=='p' else jade)
    if n==4:col=jade if name[0]=='b' or i!=j else blue
    if n==8:col=blue
    if name[0]=='p':dot(x,y,{1:171,2:99,3:82,4:90,5:80,6:79,7:61,8:62,9:61}[n],col)
    else:stick(x,y,{2:113,3:88,4:113,5:100,6:91,7:83,8:70,9:89}[n],col)
 return im
def poker(name):
 im=Image.new('RGB',(630,880),'#fffaf1');d=ImageDraw.Draw(im)
 v,s=name;col='#c52435' if s in 'hd' else '#12232f'
 def suit(x,y,r):
  if s=='d':d.polygon([(x-r*.83,y),(x,y-r*1.18),(x+r*.83,y),(x,y+r*1.18)],col)
  if s in 'hs':
   u=1 if s=='h' else -1
   pts=[]
   for i in range(201):
    a=2*math.pi*i/200;pts.append((x+r*math.sin(a)**3,y-u*(13*math.cos(a)-5*math.cos(2*a)-2*math.cos(3*a)-math.cos(4*a)+2)*r/16))
   d.polygon(pts,col)
  if s=='c':
   for i in range(3):
    a=2*math.pi*i/3;x0=x+.55*r*math.sin(a);y0=y-.55*r*math.cos(a)
    d.ellipse((x0-.51*r,y0-.51*r,x0+.51*r,y0+.51*r),col)
  if s in 'cs':d.polygon([(x,y),(x-r*.145,y+.83*r),(x-r*.4,y+1.07*r),(x+r*.4,y+1.07*r),(x+r*.145,y+.83*r)],col)
 center(d,68,83,v,font(104,'poker'),col)
 suit(68,189,39)
 im.paste(im.crop((0,0,140,238)).rotate(180),(490,642))
 if v=='Q':
  d.rounded_rectangle((133,100,497,780),16,None,col,5)
  for i in range(6):d.regular_polygon((315,440,172-i*17),6,rotation=i*15,outline=col,width=5)
  suit(315,440,65)
  center(d,315,185,'Q',font(112,'poker'),col);center(d,315,692,'Q',font(112,'poker'),col)
 else:
  n=int(v);rows={3:[1,1,1],4:[2,2],5:[2,1,2],6:[2,2,2],7:[2,1,2,2],8:[2,1,2,1,2],9:[2,2,1,2,2]}[n]
  for i,num in enumerate(rows):
   for j in range(num):suit(315+(j-(num-1)/2)*235,440+(i/(len(rows)-1)-.5)*566,64)
 return im
if __name__=='__main__':
 for name in set(hand+sum(out,[])+['b3','b6']):tile(name).save('build/mats/'+name+'.png')
 for name in set(cards+lead):poker(name).save('build/mats/'+name+'.png')
