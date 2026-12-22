import bpy as b, math, os, sys, json, random, time
from mathutils import Vector, Euler, Matrix
from bpy_extras.object_utils import world_to_camera_view
from math import pi,cos,sin,sqrt,radians as rad
from pathlib import Path
root=Path(os.getcwd())
sys.path.insert(0,str(root/'src'))
s=b.context.scene
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
p=b.context.preferences.addons['cycles'].preferences
p.compute_device_type='METAL'
p.refresh_devices()
s.render.engine='CYCLES'
s.cycles.device='GPU'
s.cycles.samples=int(os.getenv('SAMPLES','9'))
s.cycles.use_denoising=True
s.cycles.use_adaptive_sampling=False
s.cycles.max_bounces=4
s.cycles.diffuse_bounces=1
s.cycles.glossy_bounces=3
s.cycles.transmission_bounces=3
s.cycles.transparent_max_bounces=6
s.cycles.sample_clamp_indirect=3
s.cycles.blur_glossy=.5
s.render.use_persistent_data=True
s.render.resolution_x=1920
s.render.resolution_y=1080
s.render.resolution_percentage=int(os.getenv('SIZE','100'))
s.render.image_settings.file_format='JPEG'
s.render.image_settings.quality=98
s.render.fps=24
s.view_settings.view_transform='AgX'
s.view_settings.look='AgX - Medium High Contrast'
def rgb(h):
 a=[int(h[i:i+2],16)/255 for i in (0,2,4)]
 return tuple(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in a)+(1.,)
def mat(h,m=0,r=.38,coat=0,emit=0):
 a=b.data.materials.new(h)
 a.use_nodes=True
 bs=a.node_tree.nodes.get('Principled BSDF')
 for key,val in [('Base Color',rgb(h)),('Roughness',r),('Metallic',m),('Coat Weight',coat),('Coat Roughness',.18),('Emission Color',rgb(h)),('Emission Strength',emit)]:bs.inputs[key].default_value=val
 return a
def world(h,strength):
 w=b.data.worlds.new('Studio');s.world=w; w.use_nodes=True
 node=w.node_tree.nodes.get('Background');node.inputs[0].default_value=rgb(h);node.inputs[1].default_value=strength
def apply(o,a=None,bv=0,smooth=True):
 if a:o.data.materials.append(a)
 if smooth:
  for p in o.data.polygons:p.use_smooth=True
 if bv:
  mod=o.modifiers.new('Micro bevel','BEVEL');mod.width=bv;mod.segments=5;mod.harden_normals=True;mod.use_clamp_overlap=False
  mod=o.modifiers.new('Machined highlights','WEIGHTED_NORMAL');mod.keep_sharp=True
 return o
def geom(pts,faces,name='profile'):
 mesh=b.data.meshes.new(name);mesh.from_pydata(pts,[],faces);mesh.update()
 o=b.data.objects.new(name,mesh);s.collection.objects.link(o)
 return o
def box(loc,whd,a,bv=0,rot=(0,0,0)):
 b.ops.mesh.primitive_cube_add(size=2,location=loc)
 o=b.context.object
 o.data.transform(Matrix.Diagonal([q/2 for q in whd]+[1]))
 o.rotation_euler=rot
 return apply(o,a,bv,bv!=0)
def cyl(loc,r,d,a,bv=.012,normal=(0,-1,0),n=80):
 b.ops.mesh.primitive_cylinder_add(vertices=n,radius=r,depth=d,location=loc)
 o=b.context.object;o.rotation_euler=Vector(normal).to_track_quat('Z','Y').to_euler()
 return apply(o,a,bv)
def ring(loc,r,small,a,normal=(0,-1,0)):
 b.ops.mesh.primitive_torus_add(major_radius=r,minor_radius=small,location=loc,major_segments=96,minor_segments=12)
 o=b.context.object;o.rotation_euler=Vector(normal).to_track_quat('Z','Y').to_euler()
 return apply(o,a)
def ball(loc,dims,a):
 b.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,location=loc)
 o=b.context.object;o.scale=dims;return apply(o,a)
def line(pts,a,r=.02):
 data=b.data.curves.new('Rail','CURVE');data.dimensions='3D';data.bevel_depth=r;data.bevel_resolution=3;data.use_fill_caps=True
 path=data.splines.new('POLY');path.points.add(len(pts)-1)
 for point,loc in zip(path.points,pts):point.co=(*loc,1.)
 obj=b.data.objects.new('Rail',data);s.collection.objects.link(obj);data.materials.append(a)
 return obj
def light(loc,aim,power,w,h,col):
 l=b.data.lights.new('Softbox','AREA');l.energy=power;l.shape='RECTANGLE';l.size=w;l.size_y=h;l.color=rgb(col)[:3]
 o=b.data.objects.new('Softbox',l);s.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector(aim)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
 return o
def track(o,pt):
 v=world_to_camera_view(s,cam,o.matrix_world@Vector(pt) if o else Vector(pt))
 return [round(1920*v.x,3),round(1080*(1-v.y),3)]
def mix(a,d,u):return Vector(a).lerp(Vector(d),u)
def smooth(u):
 u=max(0,min(1,u));return u*u*(3-2*u)
cd=b.data.cameras.new('Lens');cam=b.data.objects.new('View',cd);s.collection.objects.link(cam);s.camera=cam
def camera(pos,target,lens=60,focus=None,f=2.2,roll=0,shift=(0,0)):
 cam.location=pos
 cam.rotation_euler=((Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_matrix() @ Matrix.Rotation(rad(roll),3,'Z')).to_euler()
 cd.lens=lens;cd.shift_x,cd.shift_y=shift
 cd.dof.use_dof=focus is not None
 if focus!=None:
  cd.dof.focus_distance=(Vector(focus)-Vector(pos)).dot((Vector(target)-Vector(pos)).normalized());cd.dof.aperture_fstop=f;cd.dof.aperture_blades=8
 b.context.view_layer.update()
def render(scene,items):
 preview=os.getenv('PREVIEW')
 step=int(os.getenv('STEP',1))
 dest=root/'build'/('proof' if preview else 'frames');dest.mkdir(exist_ok=True)
 for name,secs in items:
  if os.getenv('ONLY') and name not in os.getenv('ONLY').split(','):continue
  count=round(secs*24)
  frames=([round(float(q)*(count-1)) for q in preview.split(',')]) if preview else list(range(0,count,step))
  if count-1 not in frames and not preview:frames.append(count-1)
  if not preview:
   extra={'phone':range(0,31),'open':range(0,16),'poker':range(48,82),'play':range(37,61)}.get(name,[])
   frames=sorted(set(frames).union(extra))
  for i in frames:
   path=dest/('%s_%04d'%(name,i))
   if not preview and path.with_suffix('.jpg').exists() and not os.getenv('REDO'):continue
   ts=time.time();u=i/(count-1)
   coords=scene(name,u,i/24)
   s.render.filepath=str(path)+'.jpg'
   if coords:path.with_suffix('.json').write_text(json.dumps(coords))
   b.ops.render.render(write_still=True)
   print('FINISH',path.name,round(time.time()-ts,2),flush=True)
