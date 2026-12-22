import numpy as np, soundfile as sf
from scipy import signal
from math import pi,sqrt
rng=np.random.default_rng(134)
sr=48000
def time(d):return np.arange(round(sr*d))/sr
music=np.zeros((40*sr,2))
sfx=music.copy();voice=music.copy()
def put(bus,sec,val,pan=0):
 ch=int(sec*sr)
 n=min(len(bus)-ch,len(val))
 if n<=0:return
 bus[ch:ch+n]+=val[:n,None]*np.array([sqrt(1-pan),sqrt(1+pan)])[None,:]
def sweep(a,b,t):return np.minimum(1,np.maximum(0,(t-a)/(b-a)))
def sine(x):return np.sin(2*pi*x)
def filt(y,x,mode='lowpass',k=2):return signal.sosfilt(signal.butter(k,x,btype=mode,fs=sr,output='sos'),y)
def freq(n):return 440*2**((n-69)/12)
def strum(sec,n,vol=.06,pan=.1,d=.46,layer=music):
 f=freq(n);t=time(d*4.5);z=t*f;v=(sine(z+.16*sine(2.007*z)*np.exp(-t*20))+.23*sine(z*2.003)*np.exp(-t*3)+.13*sine(z*4.012)*np.exp(-t*8))
 v*=np.exp(-t/d)*sweep(0,.006,t)*sweep(t[-1],t[-1]-.065,t)
 put(layer,sec,vol*v,pan);put(layer,sec+.245,vol*v*.18,-pan);put(layer,sec+.51,vol*v*.082,pan)
def soft(sec,chord,vol):
 for j,n in enumerate(chord):
  f=freq(n);t=time(3.75);offset=rng.random()
  env=np.sin(sweep(0,.72,t)*pi/2)**2*np.cos(sweep(1.73,3.73,t)*pi/2)**2
  y=sine(f*t+offset+.036*sine(.4*t))+.37*sine(f*2.003*t+offset)
  put(music,sec,(vol*.65)*env*y,(-1)**j*.53)
def bass(sec,n,vol=.1):
 t=time(1.85);y=freq(n)*t;put(music,sec,(sine(y)+.37*sine(2*y)+.14*sine(3*y))*vol*np.exp(-t*1.46)*sweep(0,.04,t)*sweep(1.82,1.53,t))
def thump(sec,a):
 t=time(.49)
 put(music,sec,sine(t*59-2.7*np.exp(-t*36))*np.exp(-t*13)*sweep(0,.003,t)*a)
def tick(sec,vol,pan):
 t=time(.19);put(music,sec,filt(rng.normal(size=len(t)),7100,'highpass')*np.exp(-t*51)*vol,pan)
def clack(sec,vol=1,p=.34,tune=1):
 t=time(.23)
 clicks=(filt(rng.normal(size=len(t)),[1070,8800],'bandpass')*.42*np.exp(-t*240)+
 .18*sine(1120*t*tune)*np.exp(-73*t)+.19*sine(2365*t*tune)*np.exp(-91*t)+.19*sine(4217*t*tune)*np.exp(-176*t)+.13*sine(583*t*tune)*np.exp(-93*t))
 put(sfx,sec,vol*clicks,p)
def whoosh(sec,d=.6,vol=.19,f=1300,pan=0):
 t=time(d);a=rng.standard_normal(len(t));env=np.sin(pi*(t/d)**1.46)**3
 put(sfx,sec,filt(a,[250,f],'bandpass')*env*vol,pan)
 put(sfx,sec+.018,filt(a,[160,f*.7],'bandpass')*env*vol*.59,-pan)
chords=[(38,[53,57,60,64]),(34,[53,57,62,65]),(41,[53,57,60,67]),(36,[52,55,60,62])]
for j in range(19):
 sec=1+2*j;n,notes=chords[(j+3)%4]
 if j==18:n,notes=41,[53,57,60,67]
 soft(sec,notes,.017 if j!=18 else .022)
 if j not in (0,13):bass(sec,n,.066)
 if 1<=j<=17 and j!=13:
  for k in (0,1.25):thump(sec+k,.105 if not k else .055)
  if j not in (9,12,17):
   for k in (.25,.75,1,1.25,1.75):tick(sec+k,.023 if k!=1 else .044,(-1 if k<1 else 1)*.29)
   clack(sec+1,.114,-.32,.625)
  if j not in (10,12):
   for k,offset in enumerate([0,.375,.75,1.5]):
    note=notes[[1,3,2,0][k]]+12
    strum(sec+offset,note,[.031,.019,.022,.014][k],(-1)**k*.47,.25)
for sec,n in [(0,62),(.49,69),(2.75,72),(3,77),(4.5,76),(6.6,69),(9.5,74),(13.48,72),(14,76),(18.51,65),(22,69),(24,74),(31,69),(33.83,72),(35.54,77),(36.1,72),(37.32,69),(38.83,77)]:
 strum(sec,n,.048,-.31,.65)
for sec in (0.51,29.837):
 clack(sec,.83,.32);clack(sec+.037,.39,.1,1.17);clack(sec+.106,.175,-.32,.93)
for k in range(4):clack(.023*k,.145,-.65+.22*k,.82+.1*k)
for k in (2.52,6.66,9.18,12.96,18.06,21.52,24.64,30.62,35.04):
 whoosh(k,.56,.136,1280)
for k in (29.07,33.12):whoosh(k,.715,.177,2100,.32)
for k in range(6):whoosh(33.61+.06*k,.11,.103,5250,.21)
for sec,n in [(7.22,81),(7.36,86),(11.05,76),(12.12,79),(14.76,81),(16.82,76),(19.57,74),(20.07,77),(20.57,81),(22.62,84),(22.77,88),(27.32,77),(27.46,81),(31.9,79),(34.05,81),(38.88,84)]:
 strum(sec,n,.045,.41,.17,sfx)
for j in range(3):
 t=time(.37)
 put(sfx,25.24+j*.59,sine(t*311)*np.exp(-t*14)*sweep(0,.026,t)*.064,.4)
starts=[.327,3.147,7.258,9.603,13.78,18.67,22.22,25.228,27.671,31.371,35.71]
lines=['这张东风，留，还是打？','戴上明局，让每一手牌都变成一次练习。','同桌同意后，开启练习。','眼镜实时采集你的视野，把牌桌画面传到手机。','手机上的 AI 既能认出你的手牌，也能记住打过的牌。','你看，另外三张东风都已经打出来了。','镜片上的提示，点亮了这张东风。','也可以听听骨传导耳机里的建议。','打东风，听三条、六条。','练斗地主，出 4 到 9 的顺子，留一对 Q。','明局智能眼镜。下一手，你来定。']
def stamp(sec):
 t=round(1000*sec);return '00:00:%02d,%03d'%(t//1000,t%1000)
subs=''
for i,sec in enumerate(starts):
 a,r=sf.read('build/sound/%02d.mp3'%i)
 ix=np.where(abs(a)>.007)[0];a=a[max(0,ix[0]-int(r*.064)):ix[-1]+int(.117*r)]
 a=filt(signal.resample_poly(a,sr,r),93,'highpass')
 a=np.tanh(a*(.135/(np.mean(a*a)**.5))*1.38)*.71
 if i==8:
  a=filt(a,8700)
  put(voice,sec+.073,a*.068,-.6);put(voice,sec+.141,a*.046,.6)
 put(voice,sec-.055,a)
 subs+=f'{i+1}\n{stamp(sec-.05)} --> {stamp(sec+len(a)/sr-.02)}\n{lines[i]}\n\n'
open('build/明局.srt','w').write(subs)
for b,vol in [(music,.72),(sfx,.86),(voice,1.0)]:b*=vol
for ch in range(2):
 t=time(.84)
 ir=rng.normal(size=len(t))*np.exp(-t*6.5)*sweep(.012,.022,t);ir/=np.linalg.norm(ir)
 for bus,v in [(music,.16),(sfx,.19),(voice,.043)]:bus[:,ch]+=signal.fftconvolve(bus[:,ch],ir)[:len(bus)]*v
mix=music+sfx+voice
mix*=sweep(40,39.42,time(40))[:,None]
mix=np.tanh(mix*1.27)*.91
sf.write('build/mix.wav',mix,sr,subtype='PCM_24')
