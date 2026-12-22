import sys,os
sys.path.insert(0,os.getcwd()+'/src')
from base import *
world('aec6dd',.24)
frame=mat('192326',.32,.25,.5)
dark=mat('0a0e12',.24,.22,.58)
alu=mat('455054',.87,.23,.5)
gold=mat('dfb77e',.85,.22,.28)
rubber=mat('1a2326',.1,.5)
black=mat('03050a',.05,.42)
mint=mat('5dffcf',0,.23,.2,4)
camglass=mat('163150',.68,.095,1)
camblue=mat('090e21',.42,.08,1)
lens=mat('26424a',.5,.112,1)
nodes=lens.node_tree.nodes;links=lens.node_tree.links
mx=nodes.new('ShaderNodeMixShader');mx.inputs[0].default_value=.59
tr=nodes.new('ShaderNodeBsdfTransparent');tr.inputs[0].default_value=(.68,.86,.89,1)
links.new(nodes.get('Principled BSDF').outputs[0],mx.inputs[1]);links.new(tr.outputs[0],mx.inputs[2]);links.new(mx.outputs[0],nodes.get('Material Output').inputs[0])
def bez(path,n=10):
 pts=[]
 for a,bb,c,d in zip(path[::3],path[1::3],path[2::3],path[3::3]):
  for i in range(n):
   t=i/n
   pts.append(tuple((1-t)**3*x+3*(1-t)**2*t*y+3*t**2*(1-t)*z+t**3*w for x,y,z,w in zip(a,bb,c,d)))
 return pts
def extr(coords,fn,w,a,bv=.04,mirror=False,closed=False):
 n=len(coords)
 pts=[fn(x,y,z) for z in (-w/2,w/2) for x,y in coords]
 faces=[[j,(j+1)%n,(j+1)%n+n,j+n] for j in range(n)]+[list(range(n))[::-1],list(range(n,2*n))]
 if mirror:faces=[f[::-1] for f in faces]
 return apply(geom(pts,faces),a,bv)
outline=bez([(.62,1.43),(.56,2.34),(2.02,2.41),(3.78,2.43),(5.05,2.44),(6.76,2.38),(7.01,2.09),(7.35,1.7),(6.80,-1.19),(6.21,-1.77),(5.53,-2.49),(2.71,-2.51),(1.79,-1.89),(1.01,-1.36),(.66,.82),(.62,1.43)],14)
def yoff(x):return .0125*x*x
def rim(sign,a,outer,inner,d,w,bv):
 def scaled(scale):
  return [(3.87+(x-3.87)*scale,.02+(z-.02)*(1-.05*(1-scale))*scale) for x,z in outline]
 pts=[];faces=[];n=len(outline)
 for scale,depth in [(outer,d-w/2),(outer,d+w/2),(inner,d+w/2),(inner,d-w/2)]:
  pts.extend([(x*sign,depth+yoff(x),z) for x,z in scaled(scale)])
 for i in range(4):
  for j in range(n):
   k=(i+1)%4;q=(j+1)%n
   f=[i*n+j,k*n+j,k*n+q,i*n+q]
   faces.append(f if sign==1 else f[::-1])
 return apply(geom(pts,faces),a,bv)
def logo(x,y,z,sign):
 curve=b.data.curves.new('MINGJU','FONT');curve.body='M I N G J U';curve.align_x='CENTER';curve.align_y='CENTER';curve.size=.315;curve.extrude=.004;curve.bevel_depth=.002
 curve.font=b.data.fonts.load('/System/Library/Fonts/Avenir Next.ttc')
 o=b.data.objects.new('Engraving',curve);s.collection.objects.link(o);o.location=(x,y,z);o.rotation_euler=(pi/2,0,sign*pi/2);curve.materials.append(gold)
for sign in (1,-1):
 rim(sign,frame,1,.845,0,.63,.069)
 rim(sign,alu,.862,.829,-.095,.225,.019)
 rim(sign,gold,.855,.839,-.212,.015,.004)
 # smoked curved visor
 n=len(outline);pts=[(sign*3.87,yoff(3.87)-.1,0)];faces=[]
 for j in range(1,13):
  t=j/12*.85
  for x,z in outline:
   px=3.87+(x-3.87)*t
   pts.append((sign*px,yoff(px)-.1+.009*z*z*t*t,z*t))
  for i in range(n):
   m=1+(j-1)*n+i;k=1+(j-1)*n+(i+1)%n
   f=[m,k,0] if j==1 else [m,k,k-n,m-n]
   faces.append(f[::-1] if sign>0 else f)
 apply(geom(pts,faces),lens)
 # hinge
 box((6.89*sign,.73,1.69),(1.08,1.01,1.28),frame,.22)
 box((6.94*sign,1.21,1.69),(.92,.18,1.08),gold,.075)
 box((6.94*sign,1.34,1.69),(.94,.14,1.09),black,.054)
 # sculpted temples
 arm=bez([(1.37,2.27),(3.9,2.26),(7.5,2.08),(9.8,1.93),(11.75,1.8),(12.53,.74),(14.12,-1.05),(14.48,-1.58),(13.94,-2.03),(13.45,-1.61),(12.28,-.24),(11.20,.88),(9.23,.87),(7.4,.85),(3.2,.94),(1.37,1.13),(1.27,1.44),(1.27,2.04),(1.37,2.27)],12)
 extr(arm,lambda y,z,t:(sign*(6.96+t-.035*max(0,y-9)**2),y,z),.90,frame,.103,sign>0)
 line([(sign*7.414,1.66,1.977),(sign*7.414,3.22,1.93),(sign*7.414,5.97,1.819)],gold,.018)
 logo(sign*7.414,3.03,1.53,sign)
 for i in range(5):
  cyl((sign*7.417,5.07+i*.128,1.433),.039,.015,black,.004,(1,0,0),24)
 # inset pill transducer & metallic trim on inner temple
 for x,w,h,d,a in [(6.51,2.75,1.16,.26,alu),(6.37,2.56,1.049,.12,gold),(6.22,2.49,1.01,.33,rubber)]:
  pts=[(7.61+(w-h)/2*(1 if i<32 else -1)+h/2*cos(pi*(i-.0)/32-pi/2),1.508+h/2*sin(pi*i/32-pi/2)) for i in range(64)]
  extr(pts,lambda y,z,t:(sign*(x+t),y,z),d,a,min(d*.43,.12),sign<0)
 for i in range(4):
  ring((6.052*sign,7.61,1.5),.107+.078*i,.012,alu,(1,0,0))
 cyl((6.046*sign,7.61,1.5),.068,.035,gold,.008,(1,0,0))
 for i in range(2):
  cyl((sign*6.5,2.1+i*3.25,1.65),.125,.045,alu,.016,(1,0,0));box((sign*6.476,2.1+i*3.25,1.65),(.01,.18,.032),dark,.003,(.4,0,0))
 # nose
 ball((sign*1.02,.57,.087),(.21,.53,.788),rubber).rotation_euler[1]=-sign*.237
# bridge
bridge=bez([(-1.16,2.17),(-.45,1.98),(.45,1.98),(1.16,2.17),(1.15,1.89),(1.08,1.3),(.81,1.13),(.52,1.66),(-.52,1.66),(-.81,1.13),(-1.08,1.3),(-1.15,1.89),(-1.16,2.17)])
extr(bridge,lambda x,z,t:(x,.042+t,z),.572,frame,.068,True)
# camera optics
for ix,(r,y,d,a) in enumerate([(.563,.257,.25,dark),(.504,.127,.095,alu),(.46,.078,.066,gold),(.424,.045,.074,black),(.362,.027,.041,camglass),(.289,.013,.046,camblue),(.195,-.012,.028,black)]):
 cyl((6.821,y,1.705),r,d,a,.014 if ix<4 else .007)
ring((6.821,-.023,1.705),.235,.012,camglass)
ball((6.821,.003,1.705),(.187,.059,.187),camblue)
ball((6.759,-.050,1.764),(.028,.011,.028),mat('a2d8ff',0,.18,0,1.2))
cyl((5.92,.113,2.157),.099,.074,alu,.011)
cyl((5.92,.067,2.157),.065,.043,mint,.014)
cyl((-6.821,.209,1.71),.366,.15,alu,.039);cyl((-6.821,.128,1.71),.3,.044,dark,.02)
for i in (-1,0,1):
 box((-6.821+i*.105,.095,1.715),(.035,.038,.251-abs(i)*.086),gold,.016)
# studio
floor=mat('0d2024',.43,.338)
box((0,0,-3.49),(3800,3800,.1),floor)
nodes=s.world.node_tree.nodes;links=s.world.node_tree.links
mixshader=nodes.new('ShaderNodeMixShader'); bg=nodes.new('ShaderNodeBackground');bg.inputs[0].default_value=rgb('252f37');bg.inputs[1].default_value=1
links.new(nodes.new('ShaderNodeLightPath').outputs[0],mixshader.inputs[0]);links.new(nodes.get('Background').outputs[0],mixshader.inputs[1]);links.new(bg.outputs[0],mixshader.inputs[2]);links.new(mixshader.outputs[0],nodes.get('World Output').inputs[0])
light((-4,-4,12),(0,0,0),2300,16,2.5,'efffff')
light((2,12,6),(0,5,1),2580,16,2,'83ffe4')
light((-11,2,3),(0,4,0),1800,3,6,'b5ecff')
light((13,7,3),(4,5,0),960,2,8,'ffcb95')
light((4,-9,-1),(4,1,1),450,1,8,'d5e9ff')
light((-3,-10,1),(3,0,0),600,1.2,10,'fcf6e8')
light((0,1,-2.65),(0,0,2),125,10,2,'83d8dd')
def shot(name,u,t):
 if name=='intro':
  camera(mix((24,-25,9),(12,-31,7),u),(0,3,.28),48,(3,1,1),.86,5-6*u,(-.107,.002))
 elif name=='optic':
  camera(mix((11.1,-6.22,3.37),(7.23,-5.85,2.55),u),(6.43,.18,1.68),61,(6.82,0,1.7),1.95,-10+12*u,(-.098,0))
 elif name=='audio':
  camera(mix((-2.83,11.2,4.2),(-1.19,9.72,2.97),u),(6.28,7.68,1.53),52,(6.05,7.6,1.51),1.35,14-6*u,(.124,.044))
 elif name=='end':
  camera(mix((-12,-32,9),(-3,-33,10),u),(0,3,.44),48,(0,1,1),1.35,-3+3*u,(0,-.028))
 return dict(cam=track(None,(6.82,-.05,1.705)),led=track(None,(5.92,.05,2.157)),pad=track(None,(6.03,7.61,1.5)))
render(shot,[('intro',4),('optic',2.5),('audio',2.5),('end',4.5)])
