import sys,os
sys.path.insert(0,os.getcwd()+'/src')
from base import *
from tabledata import *
random.seed(9)
world('89a4af',.195)
felt=mat('034437',0,.78)
def noise(a,scale,detail,strength,dist):
 nodes=a.node_tree.nodes;links=a.node_tree.links
 ns=nodes.new('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=scale;ns.inputs['Detail'].default_value=detail
 links.new(nodes.new('ShaderNodeTexCoord').outputs['Object'],ns.inputs[0])
 bm=nodes.new('ShaderNodeBump');bm.inputs['Strength'].default_value=strength;bm.inputs['Distance'].default_value=dist
 links.new(ns.outputs[0],bm.inputs['Height']);links.new(bm.outputs[0],nodes.get('Principled BSDF').inputs['Normal'])
noise(felt,17,2,.31,.023)
wood=mat('291c16',.12,.31,.4);edge=mat('151c18',.18,.4)
gold=mat('cda460',.8,.33);emboss=mat('43806c',.14,.57)
ivory=mat('fff6df',0,.27,.16);jade=mat('0a6252',.09,.28,.3)
paper=mat('fff8e6',0,.55)
def texmat(name,iscard):
 a=mat('fff6df',0,.5 if iscard else .42,.015)
 ns=a.node_tree.nodes;ls=a.node_tree.links
 img=ns.new('ShaderNodeTexImage')
 img.image=b.data.images.load(str(root/'build'/'mats'/(name+'.png')))
 tex=ns.new('ShaderNodeTexCoord');sep=ns.new('ShaderNodeSeparateXYZ');com=ns.new('ShaderNodeCombineXYZ')
 ls.new(tex.outputs[0],sep.inputs[0])
 ls.new(sep.outputs[0],com.inputs[0]);ls.new(sep.outputs[1 if iscard else 2],com.inputs[1])
 ls.new(com.outputs[0],img.inputs[0]);ls.new(img.outputs[0],ns.get('Principled BSDF').inputs['Base Color'])
 return a
def surface(o,normal,texture):
 o.data.materials.append(texture)
 for p in o.data.polygons:
  if p.normal.dot(Vector(normal))>.95:p.material_index=1
def inst(o,loc,rot):
 cp=o.copy();cp.data=o.data;s.collection.objects.link(cp);cp.location=loc;cp.rotation_euler=rot;return cp
patterns={}
def tile(n,x,y,z,theta=0,az=0):
 if n not in patterns:
  o=box((0,0,0),(2.90,1.91,4),ivory,.159)
  if n:surface(o,(0,-1,0),texmat(n,False))
  back=box((0,0,0),(2.89,.535,3.988),jade,.145)
  patterns[n]=o,back
 else:
  o,back=[inst(a,(0,0,0),(0,0,0)) for a in patterns[n]]
 o.location=(x,y,z);o.rotation_euler=(theta,0,az)
 back.parent=o;back.location=(0,.787,0)
 return o
def card(n):
 o=box((0,0,0),(6.30,8.80,.058),paper)
 # cards with a thin rounded die-cut perimeter
 v=[]
 for i in range(4):
  for j in range(8):
   a=(i+j/7)*pi/2
   v.append(((1 if i in (0,3) else -1)*2.886+.264*cos(a),(1 if i<2 else -1)*4.136+.264*sin(a)))
 pts=[(x,y,z) for z in (-.029,.029) for x,y in v]
 faces=[(j,(j+1)%32,(j+1)%32+32,j+32) for j in range(32)]+[list(range(32))[::-1],list(range(32,64))]
 b.data.objects.remove(o,do_unlink=True)
 o=apply(geom(pts,faces),paper,.012)
 surface(o,(0,0,1),texmat(n,True))
 return o
box((0,18,-1.5),(86,86,3),felt,1.08)
for i in range(4):
 a=pi*i/2
 for d,width,z,depth,r,m in [(42.7,1.05,-.25,1.77,.39,edge),(43.3,.27,-.2,2.21,.108,gold),(45,3.23,-.28,2.44,.73,wood)]:
  box((d*sin(a),18+d*cos(a),z),(86,width,depth),m,r,(0,0,-a))
 for k in [39.8,40.2]:
  line([(-k*sin(a)+j*cos(a),18+k*cos(a)+j*sin(a),.001) for j in [-k,k]],emboss,.02)
light((-23,-12,35),(0,9,0),25700,20,13,'fff4dd')
light((25,26,20),(5,8,1),12700,13,10,'b6ffe6')
light((13,-19,13),(18,1,1),5700,12,7,'ffe7c4')
light((-17,45,12),(-18,29,3),5400,24,4,'ffe8be')
poker=os.getenv('GAME')=='cards'
if not poker:
 box((0,0,-8),(490,490,1),mat('091116'))
 # tea, brass coasters
 stone=mat('173035',.1,.245,.3);tea=mat('693111',.13,.105,.6)
 for x,y in [(-33.9,36),(33.5,36)]:
  cyl((x,y,.27),4.74,.54,wood,.147,(0,0,1))
  ring((x,y,.53),4.29,.056,gold,(0,0,1))
  cyl((x,y,.77),2.75,.46,stone,.119,(0,0,1))
  cyl((x,y,3.61),3.32,5.53,stone,.29,(0,0,1))
  ring((x,y,6.41),3.19,.167,gold,(0,0,1))
  cyl((x,y,6.38),3.08,.069,tea,.023,(0,0,1))
  ring((x,y,1.27),3.304,.043,gold,(0,0,1))
 ring((0,17.7,-.019),6.36,.05,emboss,(0,0,1))
 ring((0,17.7,-.017),6.63,.027,emboss,(0,0,1))
 cyl((0,17.7,.029),4.67,.12,edge,.043,(0,0,1))
 cyl((0,17.7,.075),4.29,.14,felt,.056,(0,0,1))
 ring((0,17.7,.159),4.03,.04,gold,(0,0,1))
 for j in range(36):
  a=j*pi/18
  line([(r*cos(a),17.7+r*sin(a),.155) for r in [3.27,3.7 if j%3==0 else 3.49]],gold,.027)
 for a in [-1,1]:
  for i in range(2):
   for j in range(11):tile('',a*24.7,17.7+(j-5)*2.94,.955+i*2.013,pi/2,pi/2)
   for j in range(10-i):tile('',(j-4.5)*2.94,17.7+a*15.43,.955+i*2.012,pi/2,0) if a==1 else None
  for j in range(13):tile('',a*33.7,17.7+(j-6)*2.94,2,0,pi*a/2)
 for j in range(13):tile('',(j-6)*2.94,38.54,2,0,pi)
 held=[tile(n,(i-6.5)*3.003+(.79 if i==13 else 0),0,2) for i,n in enumerate(hand)]
 thrown=[]
 for k,row in enumerate(out):
  a=pi*k/2
  for j,n in enumerate(row):
   x=(j-2)*3.16;y=-10
   x,y=x*cos(a)-y*sin(a),17.7+y*cos(a)+x*sin(a)
   o=tile(n,x+random.uniform(-.08,.08),y+random.uniform(-.085,.085),1.055,-pi/2,a+random.uniform(-.04,.04))
   if n=='E':thrown.append(o)
 last=held[-1]
 def rect(o):
  return [track(o,(x,-.97,z)) for x,z in [(-1.45,2),(1.45,2),(1.45,-2),(-1.45,-2)]]
 def shot(name,u,t):
  last.rotation_euler=(0,0,0);last.location=(20.31,0,2)
  if name=='open':
   # newly drawn tile arrives
   v=1-smooth(t/.56);last.location=(20.31+2.21*v,.88*v,2+3.8*v**2)
   last.rotation_euler=(.07*v,.116*v,.16*v)
   camera(mix((25,-11.65,6.35),(21.36,-12.25,4.21),u),(19.81,0,2),50,(20.2,-.93,2),.43,-5+4*u,(-.132,.017))
  if name=='pov':
   camera(mix((-3.24,-35.5,27.6),(2.24,-33.4,25.4),u),(0.14,10.45,1.3),29.6,None,2,-1.6+1.9*u)
  if name=='check':
   camera(mix((1.82,11,56),(0,15,52),u),(0,17.66,0),34.1,None,2,4-5*u,(-.148,0))
  if name=='hud':
   camera(mix((-1.31,-32.79,24.46),(1.58,-34.29,25.24),u),(.52,11.3,1.52),28.65,None,1,1.1-1.3*u)
  if name=='play':
   v=smooth((t-1.61)/.76)
   last.rotation_euler=(-pi/2*v,0,.032*v)
   last.location=(20.31-10.87*v,7.67*v,2-.945*v+4*4*v*(1-v))
   camera(mix((11.31,-26.4,20.48),(10.7,-23,23.77),u),(10.46,6.87,1.14),42,None,2,-1+2*u)
  return {'hand':[rect(o) for o in held],'east':[rect(o) for o in thrown],'center':track(None,(0,17.7,.15))}
 render(shot,[('open',3),('pov',4),('check',3.5),('hud',3),('play',3.5)])
else:
 for i in [1,2]:
  for j in range(5):ring((0,9,-.01),9.82+j*.116+i*.5,.018,emboss,(0,0,1))
 leadcard=[card(n) for n in lead];mycards=[card(n) for n in cards]
 for i,o in enumerate(leadcard):
  o.location=((i-2.5)*3.34,14,.033+i*.064)
 def game(name,u,t):
  for i,o in enumerate(mycards):
   a=rad(5.07*(3.5-i));rise=smooth((t-.81-.056*i)/.33) if i<6 else 0
   move=smooth((t-2.12-i*.057)/.56) if i<6 else 0
   pair=smooth((t-2.69)/.61) if i>=6 else 0
   y=31+rise*1.53
   o.location=mix((-y*sin(a),y*cos(a)-33.41,.039+i*.07+rise*.38),((i-2.5)*3.34,6.55,.44+i*.065),move)
   o.location.z+=2.96*sin(move*pi)
   o.location.x-=pair*6.9
   o.rotation_euler=(.13*sin(move*pi),0,a*(1-move-pair*.67))
  camera(mix((1.66,-13.24,37.9),(-1.1,-7.9,41),u),(0,5.3,0),27.85,None,2,1-u,(-.136,-.011))
  return {'cards':[[track(o,(x,y,.03)) for x,y in [(-3.15,4.4),(3.15,4.4),(3.15,-4.4),(-3.15,-4.4)]] for o in mycards]}
 render(game,[('poker',4.5)])
