'use strict'
const $=id=>document.getElementById(id)
const codes=[...['w','p','b'].flatMap(s=>Array.from({length:9},(_,i)=>s+(i+1))),...'ESWNRGH']
const labels=['东','南','西','北','手牌']
const nameOf=t=>t==='?'?'？':t.length===1?'东南西北中发白'['ESWNRGH'.indexOf(t)]:t[1]+'万筒条'['wpb'.indexOf(t[0])]
const frame=$('frame'), ctx=frame.getContext('2d',{willReadFrequently:true})
const feed=$('feed')
const empty=()=>[[],[],[],[],[]]
function face(c,t,x,y){
  c.fillStyle='#fffcf0'
  c.fillRect(x,y,56,82)
  c.fillStyle=t[0]==='b'?'#125d44':t[0]==='p'?'#17395d':'#942818'
  c.font='bold 31px sans-serif'
  c.textAlign='center'
  c.textBaseline='middle'
  const text=nameOf(t)
  if(text.length===1)c.fillText(text,x+28,y+41)
  else{
    c.fillText(text[0],x+28,y+23)
    c.fillText(text[1],x+28,y+58)
  }
}
// Locate light, separate, upright faces. Compare normalized ink masks, not file names or text.
function detect(canvas,nRows){
  const w=canvas.width,h=canvas.height
  const pixels=canvas.getContext('2d',{willReadFrequently:true}).getImageData(0,0,w,h).data
  const mask=new Uint8Array(w*h), stack=new Int32Array(w*h), boxes=[]
  for(let i=0;i<mask.length;i++) mask[i]=Math.min(pixels[i*4],pixels[i*4+1],pixels[i*4+2])>162
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue
    let top=h,bottom=0,left=w,right=0,n=1
    stack[0]=i
    mask[i]=0
    while(n){
      const j=stack[--n], x=j%w,y=Math.floor(j/w)
      top=Math.min(top,y);bottom=Math.max(bottom,y);left=Math.min(left,x);right=Math.max(right,x)
      for(const k of [j-w,j+w,j-1,j+1]){
        if(!mask[k]||Math.abs(k%w-x)>1)continue
        mask[k]=0
        stack[n++]=k
      }
    }
    const a=right-left+1,b=bottom-top+1
    if(a<.24*h/nRows||b<.4*h/nRows)continue
    const row=Math.floor((top+bottom+1)*nRows/(2*h))
    const valid=a/b>.52&&a/b<.86&&b<=h/nRows
    // Estimate the face white point independently of table brightness.
    let white=1
    for(let yy=top;yy<=bottom;yy+=4)for(let xx=left;xx<=right;xx+=4){
      const off=4*(yy*w+xx)
      white=Math.max(white,pixels[off]+pixels[off+1]+pixels[off+2])
    }
    const ink=[]
    for(let y=0;y<40;y++)for(let x=0;x<28;x++){
      let total=0
      for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
        const off=4*((top+Math.floor((2*y+dy+.5)*b/80))*w+left+Math.floor((2*x+dx+.5)*a/56))
        total+=Math.max(0,Math.min(1,(.9-(pixels[off]+pixels[off+1]+pixels[off+2])/white)/.54))
      }
      ink.push(total/4)
    }
    boxes.push({row,x:left,y:top,w:a,h:b,valid,ink})
  }
  return boxes.sort((a,b)=>a.row-b.row||a.x-b.x)
}
function builtin(){
  const c=document.createElement('canvas')
  c.hidden=true;document.body.append(c)
  c.width=1000;c.height=500
  const g=c.getContext('2d',{willReadFrequently:true})
  g.fillStyle='#154a39';g.fillRect(0,0,1000,500)
  codes.forEach((t,i)=>face(g,t,i%9*62+8,Math.floor(i/9)*100+9))
  const templates=detect(c,5);c.remove();return templates
}
let samples=builtin()
function classify({ink,valid,...box}){
  const scores=samples.map(({ink:ref},i)=>{
    let union=0,both=0
    for(let j=0;j<ink.length;j++){union+=ink[j]**2+ref[j]**2;both+=2*ink[j]*ref[j]}
    return {tile:codes[i],score:union?both/union:0}
  }).sort((a,b)=>b.score-a.score)
  const best=scores[0]
  return {...box,tile:valid&&best.score>=.81&&best.score-scores[1].score>.021?best.tile:'?',
    similarity:+best.score.toFixed(3)}
}
function error(rows){
  if(rows.length!==5||rows.slice(0,4).some(row=>row.length>16))return '请核对公开区域'
  const all=rows.flat()
  if(all.some(t=>!codes.includes(t)))return '存在未知牌，请逐张确认'
  if(![13,14].includes(rows[4].length))return '请核对手牌数量，应为 13 或 14 张'
  if(all.some(t=>all.filter(x=>x===t).length>4))return '同一牌出现超过四张'
  return ''
}
const key=rows=>JSON.stringify(rows)
function transition(prev,next){
  if(error(next))return '待确认'
  if(!prev)return '初始快照'
  const changed=next.map((r,i)=>key(r)!==key(prev[i])?i:-1).filter(i=>i>=0)
  if(!changed.length)return '重复帧'
  const i=changed[0]
  if(changed.length===1&&i<4&&key(next[i].slice(0,-1))===key(prev[i]))
    return labels[i]+'家打出'+nameOf(next[i].at(-1))
  if(changed.length===1&&i===4&&key(next[i].slice(0,-1))===key(prev[i]))
    return '摸入'+nameOf(next[i].at(-1))
  return '待确认'
}
let history=[],cursor=-1,rows=empty(),observations=[],prior='',stable=0,held=false,gap=false
let generation=0,stream,url,timer,revision=0,exampleCount=0,pending=false
function status(s){$('status').textContent=s}
function invalidate(){revision++;$('advice').textContent=''}
function save(label){
  history.length=cursor+1
  history.push({label,rows:structuredClone(rows)})
  cursor++
  pending=false
}
function button(label,fn){
  const b=document.createElement('button')
  b.textContent=label
  b.onclick=fn
  return b
}
function pause(value){
  held=value
  $('hold').textContent=held?'恢复取帧':'暂停取帧'
  if(value)feed.pause()
  else if(feed.srcObject||feed.src)feed.play().catch(()=>disconnect('无法恢复视频'))
}
function pick(i,j){
  pause(true)
  const choose=t=>{
    invalidate()
    if(t)rows[i][j]=t
    else rows[i].splice(j,1)
    pending=true
    $('picker').close()
    render()
    status(error(rows)||'已修改，请确认当前快照')
  }
  $('opts').replaceChildren(...codes.map(t=>button(nameOf(t),()=>choose(t))))
  if(j<rows[i].length)$('opts').append(button('移除',()=>choose(null)))
  $('picker').showModal()
}
function render(){
  $('rows').replaceChildren(...rows.map((r,i)=>{
    const div=document.createElement('div')
    div.append(labels[i],...r.map((t,j)=>button(nameOf(t),()=>pick(i,j))),button('＋',()=>pick(i,r.length)))
    return div
  }))
  $('undo').disabled=!pending&&cursor<0
  $('redo').disabled=pending||cursor>=history.length-1
  $('confirm').disabled=!!error(rows)
  $('events').replaceChildren(...history.slice(0,cursor+1).map(e=>{
    const li=document.createElement('li');li.textContent=e.label;return li
  }))
  $('json').textContent=JSON.stringify({source:$('source').textContent,observations,rows,pending,
    events:history.slice(0,cursor+1).map(e=>e.label)},null,2)
}
function observe(still=false){
  const boxes=detect(frame,5).map(classify), next=empty()
  boxes.forEach(b=>next[b.row].push(b.tile))
  const id=key(next)
  if(id!==prior){
    if(stable>0&&stable<3&&cursor>=0)gap=true
    prior=id;stable=0;invalidate()
    $('confirm').disabled=true
    status('画面变化，已撤回旧建议')
  }
  if(!still&&++stable!==3)return
  if(still)stable=3
  observations=boxes
  const label=transition(history[cursor]?.rows,next)
  rows=next
  pending=gap||label==='待确认'
  if(!pending&&label!=='重复帧')save(label)
  status(error(rows)||(pending?'顺序或牌面变化不明，请确认快照':label+' · 核对后可计算'))
  render()
}
function disconnect(msg){
  pause(true)
  gap=true;prior='';pending=true
  invalidate();render();status(msg+'，已撤回建议，请确认快照')
}
function clear(){
  generation++;clearInterval(timer)
  stream?.getTracks().forEach(t=>t.stop())
  $('picker').close()
  stream=null;feed.pause();feed.srcObject=null;feed.removeAttribute('src');feed.load()
  if(url)URL.revokeObjectURL(url)
  url=null;prior='';stable=0;held=false;gap=false;pending=false
  history=[];cursor=-1;rows=empty();observations=[]
  ctx.clearRect(0,0,frame.width,frame.height)
  $('hold').textContent='暂停取帧'
  $('source').textContent='已停止'
  invalidate();render();status('已清空')
}
function demo(){
  const hand='w1 w2 w3 w4 w5 w6 p5 p5 p7 p8 p9 b4 b5 E'.split(' ')
  const cards=[['N','p1'],['R','w8'],['b7','E'],['W','p2'],hand]
  for(let j=0;j<exampleCount;j++)cards[j%4].push('b6')
  ctx.fillStyle='#154a39';ctx.fillRect(0,0,1000,500)
  cards.forEach((r,i)=>r.forEach((t,j)=>face(ctx,t,j*62+8,i*100+9)))
  $('source').textContent='合成样例'
  observe(true)
}
async function load(input,atlas=false){
  const file=input.files[0]
  input.value=''
  if(!file||!$('consent').checked)return
  clear()
  const id=generation
  if(atlas&&!file.type.startsWith('image/'))throw Error('请选择图片')
  if(file.type.startsWith('image/')){
    const image=await createImageBitmap(file)
    if(id!==generation){image.close();return}
    if(atlas){
      const c=document.createElement('canvas')
      c.width=560;c.height=400
      c.getContext('2d').drawImage(image,0,0,560,400)
      image.close()
      const boxes=detect(c,4)
      if(boxes.length!==34||boxes.some((b,i)=>!b.valid||b.row!==Math.floor(i/9)))throw Error('牌样排列不符')
      samples=boxes
      $('template').textContent='本次自定义牌样'
      return
    }
    ctx.drawImage(image,0,0,1000,500)
    image.close()
    $('source').textContent='本地图片'
    observe(true)
  }else{
    url=URL.createObjectURL(file)
    feed.src=url
    try{await start(id,'本地录像')}catch{if(id===generation){clear();status('录像解码失败，请选择其他文件')}}
  }
}
async function start(id,label){
  await feed.play()
  if(id!==generation)return
  $('source').textContent=label
  let last=-1
  timer=setInterval(()=>{
    if(id!==generation||held||feed.readyState<2||feed.currentTime===last)return
    last=feed.currentTime
    ctx.drawImage(feed,0,0,1000,500)
    observe()
  },125)
}
function stop(){
  clear();samples=builtin();$('template').textContent='内置合成字形'
  $('consent').checked=false
  for(const key of ['file','atlas','camera'])$(key).disabled=true
}
$('consent').onchange=()=>{
  if(!$('consent').checked)return stop()
  for(const key of ['file','atlas','camera'])$(key).disabled=false
}
$('example').onclick=()=>{stop();exampleCount=0;demo()}
$('extend').onclick=()=>{
  if($('source').textContent!=='合成样例')return status('请先载入合成牌桌')
  if(exampleCount<4){exampleCount++;demo()}
}
$('file').onchange=e=>load(e.target).catch(e=>status(e.message))
$('atlas').onchange=e=>load(e.target,true).catch(e=>status(e.message))
$('camera').onclick=async()=>{
  if(!$('consent').checked)return
  clear()
  const id=generation
  try{
    const media=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'},audio:false})
    if(id!==generation){media.getTracks().forEach(t=>t.stop());return}
    stream=media;feed.srcObject=stream
    stream.getVideoTracks()[0].onended=()=>{if(id===generation)disconnect('相机断开')}
    await start(id,'相机取景中')
  }catch{if(id===generation){stop();status('相机不可用，请改用本地图片或录像')}}
}
feed.onwaiting=()=>{if(!held&&cursor>=0)disconnect('视频断流')}
feed.onended=()=>{if(url)disconnect('录像结束')}
feed.onerror=()=>{if(url)disconnect('录像无法继续解码')}
$('hold').onclick=()=>{
  if(!stream&&!url)return status('视频或相机启动后可暂停取帧')
  if(held){prior='';gap=true;invalidate();$('confirm').disabled=true}
  pause(!held)
}
$('stop').onclick=stop
window.addEventListener('pagehide',stop)
$('cancel').onclick=()=>$('picker').close()
function move(n){
  pause(true);invalidate()
  if(!pending)cursor+=n
  rows=structuredClone(history[cursor]?.rows||empty())
  pending=false;render();status(n<0?'已撤销':'已重放')
}
$('undo').onclick=()=>move(-1)
$('redo').onclick=()=>move(1)
$('confirm').onclick=async()=>{
  if(error(rows))return
  pause(true);invalidate()
  if(pending)save('手工确认快照 · 期间顺序未知')
  gap=false;render()
  const id=revision
  try{
    const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rows})})
    const d=await r.json()
    if(id!==revision)return
    if(!r.ok)throw Error(d.error)
    $('advice').textContent=d.text
    status('基础玩法 · 只计已确认公开张数，未见牌可能在对手手中')
  }catch(e){if(id===revision)status(e.message)}
}
demo()
