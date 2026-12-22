import asyncio,edge_tts,subprocess,pathlib,sys
lines=[
'这张东风，留，还是打？',
'戴上明局，让每一手牌，都变成一次练习。',
'同桌同意后，开启练习。',
'眼镜实时采集你的视野，把牌桌画面传到手机。',
'手机上的 AI，既能认出你的手牌，也能记住打过的牌。',
'你看，另外三张东风，都已经打出来了。',
'镜片上的提示，点亮了这张东风。',
'也可以听听骨传导耳机里的建议。',
'打东风，听三条、六条。',
'练斗地主，出四到九的顺子，留一对 Q。',
'明局，智能眼镜。下一手，你来定。']
async def run(i,li):
 path='build/sound/%02d.mp3'%i
 for _ in range(3):
  try:
   if not pathlib.Path(path).exists() or pathlib.Path(path).stat().st_size<1200 or str(i) in sys.argv[1:]:
    await edge_tts.Communicate(li,'zh-CN-XiaoxiaoNeural' if i==8 else 'zh-CN-YunxiNeural', rate='+2%' if i!=8 else '-5%',pitch='-4Hz' if i!=8 else '+1Hz').save(path)
   print(i,li,subprocess.check_output(['ffprobe','-v','quiet','-show_entries','format=duration','-of','csv=p=0',path]).decode().strip(),flush=True);break
  except Exception as e: print(e)
async def main():
 for i in range(0,len(lines),3):await asyncio.gather(*[run(k,lines[k]) for k in range(i,min(len(lines),i+3))])
asyncio.run(main())
