import sys,os
sys.path.insert(0,os.getcwd()+'/src')
from base import *
world('84959c',.37)
frame=mat('596266',.95,.24,.33)
edge=mat('16191e',.67,.22,.48)
rim=mat('bd9667',.83,.22,.14)
screen=mat('050b11',.03,.135,.25)
def device(w,h,r,z,d,m,bvl):
 co=[]
 for i in range(4):
  for j in range(12):
   a=(i+j/11)*pi/2
   co.append(((w/2-r)*(1 if i==0 or i==3 else -1)+r*cos(a),(h/2-r)*(1 if i<2 else -1)+r*sin(a)))
 n=len(co);pts=[(x,y,z+dz) for dz in [-d/2,d/2] for x,y in co]
 faces=[[i,(i+1)%n,n+(i+1)%n,n+i] for i in range(n)]+[list(range(n))[::-1],list(range(n,2*n))]
 return apply(geom(pts,faces),m,bvl)
device(15.64,7.62,1.14,0,.80,frame,.112)
device(15.61,7.59,1.12,.329,.111,rim,.045)
device(15.55,7.54,1.125,.407,.109,edge,.041)
device(15.495,7.464,1.105,.462,.136,screen,.061)
for x in (-4.63,-2.82):box((x,3.84,.032),(1.531,.152,.342),rim,.071)
box((2.46,-3.84,.04),(2.395,.152,.342),rim,.072)
for y in (-2.58,2.58):
 for x in (-7.83,7.83):box((x,y,0),(.014,.159,.59),edge,.005)
box((0,0,-1.551),(400,400,.1),mat('091f22',.53,.44))
light((0,9,7),(0,0,.5),2750,14,1,'a2fce3')
light((-10,-3,6),(-5,0,0),1820,2,8,'dff8ff')
light((11,3,3),(5,0,0),1100,3,6,'ffbb86')
light((0,-6,2),(0,0,0),475,12,1,'ecf4ff')
def scene(name,u,t):
 v=smooth(t/1.23)
 camera(mix((0,-.1,15.5),(-6+10*u,-7+4*u,30.8),v),(0,0,.39),56,(0,0,.5),2,(-4.46+5.8*u)*v,(0,.003))
 cam.rotation_euler=((Vector((0,0,.39))-cam.location).to_track_quat('-Z','Y').to_matrix() @ Matrix.Rotation(rad((-4.46+5.8*u)*v)-math.atan2(cam.location.x,-cam.location.y),3,'Z')).to_euler()
 b.context.view_layer.update()
 return {'screen':[track(None,(x,y,.536)) for x,y in [(-7.49,3.48),(7.49,3.48),(7.49,-3.48),(-7.49,-3.48)]]}
render(scene,[('phone',5)])
