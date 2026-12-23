'use strict'
const $ = id => document.getElementById(id)
const seats = ['东','南','西','北']
const names = ['随机合法','基础牌理','向听与进张','两步进攻','攻守兼顾']
names[10]='增强试验版'
names[11]='攻守试验版'
const states = {running:'对战中',paused:'已暂停',checking:'核验记录中',complete:'已完成',invalid:'未通过检查'}
const intro = $('workspace').innerHTML
const esc = val => String(val).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const fmt = n => n == null ? '—' : n.toFixed(2)
const sign = n => (n>0?'+':'')+fmt(n)
const rate = n => n==null?'—':(100*n).toFixed(1)+'%'
let current='', data, timer, pair, originals, game, step, judge, side, onlyLoss=false
const alertUser = e => {
  $('message').hidden = !e
  $('message').textContent = e ? e.message : ''
}
async function api(path,body) {
  const response=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
  const result=await response.json()
  if(!response.ok) throw Error(result.error)
  return result
}
function bind(id,fn) {
  $(id).onclick=async e=>{
    alertUser()
    try {await fn(e)} catch(err){alertUser(err)}
  }
}
for(const [id,index] of Object.entries({candidate:2,reference:1,o1:0,o2:1,o3:2})){
  names.forEach((label,i)=>$(id).add(new Option('B'+i+(id[0]=='o'?'':' · '+label),'B'+i)))
  $(id).selectedIndex=index
}
const config=()=>({
  candidate:$('candidate').value, reference:$('reference').value,
  count:+$('count').value,mode:+$('mode').value,seed:+$('seed').value,limit:+$('limit').value,
  opponents:['o1','o2','o3'].map(id=>$(id).value)
})
function preview(){
  const c=config()
  $('preview').textContent=c.count+' 墙 × '+c.mode+' 座次 × 2 版本 ＝ '+c.count*c.mode*2+' 盘'
}
$('config').oninput=preview
preview()
async function historyList(){
  const items=await api('history')
  $('history').length=1
  for(const item of items){
    const clock=new Date(item.created*1000).toLocaleTimeString('zh-CN')
    $('history').add(new Option(clock+' · '+item.label+' · '+states[item.state],item.id))
  }
  $('history').value=current
}
$('config').onsubmit=async e=>{
  e.preventDefault()
  $('start').disabled=true
  alertUser()
  try{
    const r=await api('start',{config:config(),parent:data?.state==='invalid'?current:null})
    await select(r.id)
  }catch(err){alertUser(err);$('start').disabled=false}
}
$('history').onchange=()=>select($('history').value).catch(alertUser)
async function select(id){
  clearTimeout(timer)
  current=id
  onlyLoss=false
  data=null
  alertUser()
  if(!id){$('workspace').innerHTML=intro;$('start').disabled=false;return}
  await historyList()
  await refresh(id,true)
}
async function refresh(id,load=false){
  const r=await api('run?id='+id)
  if(id!==current)return
  data=r
  if(load){
    for(const k of ['candidate','reference','seed','limit','mode','count']) $(k).value=r.config[k]
    r.config.opponents.forEach((p,i)=>$('o'+(i+1)).value=p)
    preview()
  }
  const busy=['running','checking'].includes(r.state)
  $('start').disabled=busy
  render()
  if(busy)timer=setTimeout(()=>refresh(id).catch(alertUser),450)
  else await historyList()
}
function table(head,rows){
  return '<div class="scroll"><table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
}
function render(){
  const r=data,c=r.config,vs=[c.candidate,c.reference],keys=['甲','乙']
  const label=i=>keys[i]+' · '+vs[i]
  const valid=r.audit?.passed && r.state==='complete'
  let html='<div class="bar"><div><div class="eyebrow">02 &nbsp; / &nbsp; '+current+'</div><h2>'+label(0)+'　对比　'+label(1)+'</h2></div>'
  if(['running','paused'].includes(r.state)) html+='<button id="toggle">'+(r.state==='running'?'暂停并保存':'恢复对战')+'</button>'
  html+='</div><div class="block"><div class="bar"><strong>'+states[r.state]+' · '+r.done+' / '+c.games+' 盘</strong><a target="_blank" rel="noopener" href="/api/plan?id='+current+'">查看原清单 ↗</a></div>'+
    '<progress value="'+r.done+'" max="'+c.games+'"></progress><p>整墙完成 '+r.complete+'　部分完成 '+r.partial+'　待处理 '+r.pending+'　失败墙 '+r.failed+'</p>'+
    '<p class="hint">每次决策 '+c.limit+' ms　剩余 '+(c.games-r.done)+' 盘　累计执行 '+fmt(r.sides[0].seconds+r.sides[1].seconds)+' 秒　每盘结束后自动保存</p></div>'
  if(r.error)html+='<p class="warning">'+esc(r.error)+'</p>'
  if(r.audit && !valid) html+='<p class="warning">记录无效，仅供排查。重新发起会保留原实验。</p><p>'+r.audit.errors.slice(0,6).map(x=>esc(x.code)+' / '+esc(x.scope)).join('、')+'</p>'
  html+='<div class="metric"><div class="bar"><div>'+(valid?'研发对比 · 完整性通过':'未核验 · 临时统计')+'<br><strong>'+sign(r.mean)+'</strong> 分 / 盘</div><div>甲减乙 · '+r.complete+' 副独立牌墙<br>95% 区间 '+(r.ci?r.ci.map(sign).join(' 至 '):'暂不可用')+'</div></div><p>'+r.verdict+'</p></div>'+
    '<section class="block"><h3>版本成绩</h3><p class="hint">仅计入完整配对的整副牌墙。超时与失败按全部尝试统计，名次按单盘并列均分。</p>'+
    table(['版本','盘数','净分 / 盘','平均名次','和牌率','放铳率','超时 / 失败'],r.sides.map((s,i)=>[label(i),s.n,sign(s.net),fmt(s.rank),rate(s.win),rate(s.loss),s.timeouts+' / '+s.failures]))+
    '<details><summary>按座位、对手和牌墙展开</summary>'+
    table(['净分 / 盘',...seats],r.sides.map((s,i)=>[label(i),...s.seats.map(a=>sign(a.net))]))+
    table(['相对对手分差',...c.opponents.map((v,i)=>'#'+(i+1)+' '+v)],r.sides.map((s,i)=>[label(i),...s.opponents.map(a=>sign(a.margin))]))+
    '<p class="hint">'+r.walls.map(w=>'墙 '+(w.group+1)+'　'+sign(w.delta)).join('　·　')+'</p></details></section>'
  if(valid)html+=diagnostics(r)
  html+='<section class="block"><div class="bar"><h3>同墙回放</h3><button id="filter" class="small">'+(onlyLoss?'显示全部':'只看退步盘')+'</button></div><div id="pairs"></div></section>'
  $('workspace').innerHTML=html
  if($('toggle'))bind('toggle',async()=>{
    clearTimeout(timer)
    await api(r.state==='running'?'pause':'resume',{id:current})
    await refresh(current)
  })
  if(valid)bindCases(r)
  bind('filter',()=>{onlyLoss=!onlyLoss;render()})
  const rows=r.pairs.filter(p=>!onlyLoss||p.delta!=null&&p.delta<0).sort((a,b)=>(a.delta??Infinity)-(b.delta??Infinity))
  $('pairs').innerHTML=rows.length?table(['墙 / 座位','甲','乙','差值','首次分歧'],rows.map(p=>[
    (p.group+1)+' / '+seats[p.seat]+' · #'+(p.pair+1),...p.scores.map(sign),
    '<b class="'+(p.delta<0?'neg':'')+'">'+sign(p.delta)+'</b>',
    '<button class="small" id="p'+p.pair+'">'+(p.delta==null?'查记录':p.first==null?'无分歧 · 回放':'第 '+(p.first+1)+' 步 ↗')+'</button>'
  ])):'<p class="hint">'+(onlyLoss?'尚无退步盘':'等待首组对局')+'</p>'
  for(const p of rows)bind('p'+p.pair,()=>openPair(p))
}
function tileText(t){
  if(!t)return ''
  const [s,n]=t
  return s==='F'?seats[n-1]+'风':s==='J'?['红中','发财','白板'][n-1]:'一二三四五六七八九'[n-1]+({W:'万',B:'筒',T:'条'})[s]
}
function tiles(list){
  return '<div class="tiles">'+list.map(t=>{
    const text=tileText(t)
    return '<span class="tile '+t[0]+'">'+text[0]+'<small>'+text[1]+'</small></span>'
  }).join('')+'</div>'
}
const verbs={PASS:'过',PLAY:'打',PENG:'碰后打',CHI:'吃',GANG:'杠',BUGANG:'补杠',HU:'和牌',DRAW:'摸牌',INIT:'开局',DEAL:'发牌'}
function action(a){
  const [op,x,y]=a.split(' ')
  if(y)return '吃（中张'+tileText(x)+'）后打'+tileText(y)
  return verbs[op]+tileText(x)
}
function eventText(f,s,all){
  if(f.phase==='INIT'||f.phase==='DEAL')return verbs[f.phase]
  const req=f.players[s].request.split(' ')
  const shown=all || f.actor===s || !['DRAW','GANG'].includes(f.phase)
  return seats[f.actor]+'家 '+(f.phase==='CHI'?'吃（中张'+tileText(req[3])+'）后打':verbs[f.phase])+(shown?tileText(f.tile):'')
}
function reason(p){
  if(p.reason==='only')return '唯一合法动作'
  if(p.reason==='random')return '从合法动作中随机选择'
  if(p.reason==='branch')return '手动分支'
  return p.reason.replace('fan=','和牌番数 ').replace('shape=','牌形向听 ').replace('live=',' · 改良牌未见 ').replace('links=',' · 连接分 ').replace(/^ · /,'')
}
async function openPair(p){
  pair=p
  judge=false
  side=0
  step=p.first??0
  originals=await Promise.all([0,1].map(async i=>{
    try{return await api('game?id='+current+'&game='+(p.pair*2+i))}catch{return null}
  }))
  if(!originals[0])side=1
  game=originals[side]
  display()
  $('replay').showModal()
}
function display(){
  const s=pair.seat,branch=game!==originals[side]
  let html='<div class="bar"><h2 id="gameTitle">墙 '+(pair.group+1)+' · '+seats[s]+'位回放</h2><button id="close">关闭</button></div>'
  html+='<p class="warning">'+pair.errors.map((e,i)=>e?['甲','乙'][i]+' '+esc(e):'').join(' ')+'</p>'
  if(game){
    const frames=game.frames
    step=Math.max(0,Math.min(step,frames.length-1))
    const f=frames[step],p=f.players[s]
    html+='<div class="bar"><b>'+(branch?'假设分支 · ':'原盘 · ')+['甲','乙'][side]+' '+game.job.policies[s]+'　'+(judge?'裁判复核 · 含暗牌':'玩家视角 · '+seats[s]+'家')+'</b><button id="switchView">'+(judge?'返回玩家视角':'查看裁判视图')+'</button></div>'
    html+='<div class="board '+(judge?'judge':'')+'"><div class="bar"><h3>'+eventText(f,s,judge)+'</h3><span>'+seats[game.job.wind]+'风圈 · 余牌 '+f.left.join(' / ')+'</span></div>'
    for(const i of judge?[0,1,2,3]:[s]){
      const v=f.players[i]
      html+='<div>'+seats[i]+'家　'+(v.packs.map(x=>['','吃中张','碰',x[3]==='0'?'暗杠':'杠'][+x[0]]+tileText(x.slice(1,3))).join('　'))+'</div>'+tiles(v.hand)
      if(judge)html+='<p>'+action(v.action)+'</p>'
    }
    html+='<h3>本席选择　'+action(p.action)+'</h3><p>'+reason(p)+' · '+p.us+' μs</p></div>'
    html+='<div class="bar"><button id="prev">← 上一步</button><b>第 '+(step+1)+' / '+frames.length+' 步</b><button id="next">下一步 →</button></div><input aria-label="回放进度" type="range" id="step" min="0" max="'+(frames.length-1)+'" value="'+step+'">'
    html+='<div class="bar"><button id="switchSide" '+(!originals[1-side]?'disabled':'')+'>切换到'+['乙','甲'][side]+'方原盘</button><button id="first">回到首次分歧</button></div>'
    if(pair.first!=null && originals.every(Boolean)){
      html+='<p class="moves">首次分歧在第 '+(pair.first+1)+' 步　'+originals.map((g,i)=>['甲','乙'][i]+'选'+action(g.frames[pair.first].players[s].action)).join('　')+'</p>'
    }
    const alternatives=p.legal.filter(a=>a!==p.action)
    if(branch)html+='<button id="reset">退出假设，返回原盘</button>'
    else if(alternatives.length)html+='<div class="moves"><select id="alternative" aria-label="其他合法动作">'+alternatives.map(a=>'<option value="'+a+'">'+action(a)+'</option>').join('')+'</select> <button id="branch">试走分支</button></div>'
    else html+='<p class="hint">当前没有其他合法动作。</p>'
    const trail=frames.slice(0,step+1).filter(x=>!['INIT','DEAL','DRAW'].includes(x.phase))
    html+='<details><summary>此前公开动作（'+trail.length+'）</summary><p>'+trail.map(x=>eventText(x,s,false)).join('　·　')+'</p></details>'
    if(judge||step===frames.length-1)html+='<p class="moves">终局　'+(game.winner===-1?'荒牌':seats[game.winner]+'家'+(game.robbed?'抢杠和':game.payer===-1?'自摸':'和牌')+' '+game.fan+' 番')+'　东南西北 '+game.scores.join(' / ')+'<br>'+game.fans.map(([n,v,k])=>n+' '+v+'×'+k).join('　')+'</p>'
    html+='<p id="branchError" role="alert" class="warning"></p>'
  }else html+='<p>没有可回放的完整动作记录，请查阅失败原因。</p>'
  $('replayBody').innerHTML=html
  bind('close',()=>$('replay').close())
  if(!game)return
  bind('switchView',()=>{judge=!judge;display()})
  bind('switchSide',()=>{side=1-side;game=originals[side];display()})
  bind('first',()=>{game=originals[side];step=pair.first??0;display()})
  bind('prev',()=>{step--;display()})
  bind('next',()=>{step++;display()})
  $('prev').disabled=step===0
  $('next').disabled=step===game.frames.length-1
  $('step').onchange=e=>{step=+e.target.value;display()}
  if($('reset'))bind('reset',()=>{game=originals[side];display()})
  if($('branch'))bind('branch',async()=>{
    try{
      game=await api('branch',{id:current,game:pair.pair*2+side,step,action:$('alternative').value})
      display()
    }catch(e){$('branchError').textContent=e.message}
  })
}
historyList().catch(alertUser)

function diagnostics(r){
  const items=r.clusters.map(g=>'<details><summary>'+g.label+'　'+g.cases.length+' 盘　合计 '+sign(g.total)+'</summary>'+
    table(['配对','甲 → 乙','分差','替换甲的首次分歧'],g.cases.map(c=>[
      '<button id="case'+c.pair+'">#'+(c.pair+1)+' · 第 '+(c.step+1)+' 步</button>',
      c.moves.map(action).join(' → '),sign(c.delta),
      '<button id="probe'+c.pair+'">只改这一步</button> <span id="result'+c.pair+'"></span>'
    ]))+'</details>').join('')
  return '<section class="block"><h3>退步分析</h3><p class="hint">按首次分歧和终局分组。替换这一步后继续用甲的策略，单盘结果仅提供复查线索。</p>'+
    (items||'<p>没有可归类的退步盘。</p>')+'</section>'
}
function bindCases(r){
  for(const g of r.clusters) for(const c of g.cases){
    bind('case'+c.pair,()=>openPair(r.pairs[c.pair]))
    bind('probe'+c.pair,async()=>{
      const target=$('result'+c.pair)
      const d=await api('probe',{id:r.id,pair:c.pair})
      target.textContent='净分 '+sign(d.original)+' → '+sign(d.score)+(d.payer?' · 放铳':d.win?' · 和牌':'')
    })
  }
}

const categories={rules:'规则与和牌',efficiency:'向听与进张',discard:'弃牌与牌形',claims:'吃碰杠',high_value:'高价值牌型',defense:'防守与危险牌',push_fold:'攻守转换',endgame:'残局',observation:'观测缺失'}
bind('dismiss',()=>$('lab').close())
bind('research',async()=>{
  const d=await api('catalog')
  $('labBody').innerHTML=`<section class="block"><div class="bar"><h3>同墙版本比较</h3>
  <select id="variant" aria-label="档案玩法"><option value="mcr">复式国标</option><option value="cs">长沙经典</option><option value="sc">四川血战</option></select></div>
  <div id="rank"></div></section><section class="block"><h3>安卓模拟器 · 离线回放</h3><div id="devices"></div></section>
  <section class="block"><h3>研究预算</h3><p>合成训练流程已验证 · ${d.train.rows} 条样本，教师和学生各 ${d.train.steps} 步</p>
  ${d.budgets.length?table(['本地预试','已结算秒数','预算秒数','上次状态'],d.budgets.map(x=>[esc(x.name),fmt(x.used),x.limit,esc(x.status)])):'暂无本地预试账本'}</section>
  <section class="block"><h3>专项题库 · 仅开放开发题</h3><div id="bank"></div><div id="exercise"></div></section>`
  function show(){
    const rule=$('variant').value,base={mcr:'B2',cs:'长沙 v1',sc:'四川 v1'}[rule]
    $('rank').innerHTML='<p>对手为三名 '+base+'。仅列开发记录，按每轮净分排序，未参与正式排名。</p>'+
      d.trials.filter(t=>t.rule===rule).map(t=>{
        const versions=t.title==='第一轮'?[base,'B10']:['B10','B11']
        return '<h4>'+t.title+' · '+t.walls+' 墙　'+versions[1]+' 减 '+versions[0]+'　'+sign(t.mean)+'</h4>'+
          table(['版本','每盘净分','和牌率','放铳率'],[0,1].sort((a,b)=>t.net[b]-t.net[a]).map(i=>[versions[i],sign(t.net[i]),rate(t.win[i]),rate(t.deal_in[i])]))+
          '<details><summary>95% 区间 '+t.ci.map(sign).join(' 至 ')+' · 查看退步记录和构建</summary>牌墙种子 '+t.first+'–'+(t.first+t.walls-1)+'，退步 '+t.down+' 墙，超时 '+t.games_over_limit+' 盘。最大单座退步在种子 '+t.worst[0]+' 的'+seats[t.worst[1]]+'位，得分 '+t.worst[2]+' → '+t.worst[3]+'。<br>构建 '+esc(t.binary)+'</details>'
      }).join('')+(rule==='mcr'?'<button id="loadPair">载入第二轮阵容，另开小样本对战</button>':'')
    if($('loadPair'))bind('loadPair',()=>{
      $('lab').close()
      $('candidate').value='B11';$('reference').value='B10'
      for(const id of ['o1','o2','o3'])$(id).value='B2'
      preview()
    })
    $('devices').innerHTML=table(['版本 · 阶段','请求数','P95 ms','最慢 ms'],Object.entries(d.device)
      .filter(([k])=>k.includes(rule+'-v1-DRAW')).map(([k,v])=>[k.startsWith('balance')?'B11 · 摸牌':k.startsWith('attack')?'B10 · 摸牌':'基础 · 摸牌',v.requests,fmt(v.p95_us/1000),fmt(v.max_us/1000)]))
  }
  $('variant').onchange=show
  show()
  const counts=d.bank.counts||{}
  $('bank').innerHTML=table(['专项','开发','验证','封存',''],Object.entries(counts).map(([k,n])=>[categories[k],n.development,n.validation,n.sealed,'<button id="bank-'+k+'">练习</button>']))
  for(const k of Object.keys(counts)){
    let i=0
    bind('bank-'+k,async()=>{
      const item=await api('sample?category='+k+'&index='+i)
      i=(i+1)%counts[k].development
      exercise(item)
      bind('another',()=>$('bank-'+k).click())
      $('exercise').scrollIntoView()
    })
  }
  $('lab').showModal()
})

function exercise(item){
  const d=item.input,a=item.answer
  const code=t=>t.length===1?['F1','F2','F3','F4','J1','J2','J3']['ESWNRGH'.indexOf(t)]:({w:'W',p:'B',b:'T'})[t[0]]+t[1]
  const readable=t=>t.replace(/[wpb][1-9]|[ESWNRGH]/g,x=>tileText(code(x)))
  const line=(title,arr)=>'<p>'+title+'</p>'+tiles(arr.map(code))
  let h='<h4>'+categories[item.category]+' · '+esc(item.id)+'</h4><h3>'+esc(item.question)+'</h3>'+line('本人手牌',d.hand)
  if(d.visible?.length)h+=line('其他已知牌',d.visible)
  if(d.offered)h+=line(d.fromLeft?'上家打出':'非上家打出',[d.offered])
  if(d.missing)h+='<p>定缺 '+({w:'万',p:'筒',b:'条'})[d.missing]+'</p>'
  if(d.unseen)h+=line('未见牌池',d.unseen)
  if(d.threat)h+=line('风险成本 '+d.costFifths+'/5 分的牌',d.threat)
  if(d.events)h+=table(['事件号','座位','弃牌'],d.events.map(([i,s,t])=>[i,seats[s],readable(t)]))
  if(d.ranges)h+=table(['假设听口','权重','损失'],Object.entries(d.ranges).map(([ts,v])=>[readable(ts),...v]))
  const outcomes={deduplicate:'合并重复帧',conflict:'同号冲突',accept:'正常接收',gap:'漏号',unknown:'未知牌',fifth:'出现第五张'}
  function answer(v){
    if('win' in v)return v.win?'可以和牌':'不能和牌'
    if(v.action)return outcomes[v.action]+(v.confirm?'，暂停并确认':'，新增 '+v.new+' 条，还有 '+v.unseen+' 张未见')
    if(v.outs)return '向听 '+v.shanten+'　进张未见 '+v.total+' 张　'+Object.entries(v.outs).map(([t,n])=>readable(t)+'×'+n).join('、')
    if(v.before)return '威胁前　'+answer(v.before)+'威胁后　'+answer(v.after)
    return v.best.map(readable).join(' / ')+table(['选择','预期收益损失'],Object.entries(v.loss).sort((x,y)=>x[1]-y[1]).map(([t,n])=>[readable(t),n+'/'+v.denominator]))
  }
  $('exercise').innerHTML=h+'<p class="hint">'+esc(item.reference)+'</p><details><summary>核对答案与依据</summary>'+answer(a)+'</details><button id="another">下一题</button>'
}
