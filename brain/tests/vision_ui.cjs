// Independent expected hand and event assertions. No system camera or personal data.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const hand='w1 w2 w3 w4 w5 w6 p5 p5 p7 p8 p9 b4 b5 E'.split(' ')
;(async()=>{
  const b=await chromium.launch({executablePath:process.env.CHROMIUM})
  try{
    const p=await b.newPage({viewport:{width:1190,height:860}})
    p.setDefaultTimeout(5000)
    const errors=[]
    p.on('pageerror',e=>errors.push(e.message))
    await p.goto(process.argv[2]+'/vision.html')
    const state=()=>p.evaluate(()=>JSON.parse(document.querySelector('#json').textContent))
    assert.deepEqual((await state()).rows[4],hand)
    await p.click('#confirm')
    await p.getByText(/建议打东.*进张未见 8/).waitFor()
    for(let i=0;i<4;i++)await p.click('#extend')
    assert.equal(await p.innerText('#advice'),'')
    assert.equal((await state()).events.length,5)
    await p.evaluate(()=>{for(let i=0;i<10;i++)observe(true)})
    assert.equal((await state()).events.length,5)
    await p.click('#confirm')
    await p.getByText(/建议打东.*进张未见 4/).waitFor()
    await p.click('#undo')
    assert.equal((await state()).events.length,4)
    await p.click('#redo')
    assert.equal((await state()).events.length,5)
    await p.click('#example')
    const clip=await p.evaluate(async()=>{
      const c=frame.captureStream(10)
      const rec=new MediaRecorder(c,{mimeType:'video/webm'})
      const data=[]
      rec.ondataavailable=e=>data.push(e.data)
      const done=new Promise(resolve=>rec.onstop=resolve)
      rec.start()
      for(let i=0;i<23;i++){
        if(i===11)exampleCount++
        demo()
        await new Promise(resolve=>setTimeout(resolve,100))
      }
      rec.stop()
      await done
      c.getTracks().forEach(t=>t.stop())
      return Array.from(new Uint8Array(await new Blob(data).arrayBuffer()))
    })
    await p.check('#consent')
    await p.setInputFiles('#file',{name:'replay.webm',mimeType:'video/webm',buffer:Buffer.from(clip)})
    await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('录像结束'))
    const video=await state()
    console.log('video',video.events,video.rows)
    assert.deepEqual(video.rows[4],hand)
    assert.equal(video.events.length,2)
    assert.equal(video.events[1],'东家打出6条')
    await p.click('#example')
    await p.evaluate(()=>{ctx.fillStyle='#fff';ctx.fillRect(9,410,54,80);observe(true)})
    assert.ok(await p.isDisabled('#confirm'))
    await p.locator('#rows button').filter({hasText:'？'}).click()
    await p.locator('#opts button').filter({hasText:'1万'}).click()
    await p.click('#confirm')
    await p.getByText(/建议打东/).waitFor()
    await p.evaluate(()=>{ctx.fillStyle='#154a39';ctx.fillRect(8,409,56,82);observe(true)})
    assert.ok((await state()).pending)
    await p.click('#stop')
    assert.deepEqual((await state()).observations,[])
    assert.equal(await p.innerText('#advice'),'')
    await p.click('#example')
    const metrics=await p.evaluate(()=>{
      let correct=0,rejected=0,wrong=0,hands=0
      const rng=seed=>()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/2**32)
      for(let game=0;game<60;game++){
        const random=rng(17013+game)
        const deck=Array.from({length:136},(_,i)=>codes[i%34])
        const expected=[]
        ctx.fillStyle='#184b38';ctx.fillRect(0,0,1000,500)
        for(let i=0;i<14;i++){
          const t=deck.splice(Math.floor(random()*deck.length),1)[0]
          expected.push(t)
          face(ctx,t,8+i*63+Math.floor(5*random()),407+Math.floor(6*random()))
        }
        ctx.fillStyle='rgba(12,28,10,'+(random()*.19)+')'
        ctx.fillRect(0,0,1000,500)
        const obs=detect(frame,5).map(classify)
        if(obs.length!==14)throw Error('box count')
        obs.forEach((r,i)=>{if(r.tile===expected[i])correct++;else if(r.tile==='?')rejected++;else wrong++})
        hands+=+obs.every((r,i)=>r.tile===expected[i])
      }
      return {correct,rejected,wrong,hands}
    })
    console.log(metrics)
    assert.equal(metrics.wrong,0)
    assert.ok(metrics.hands>=55)
    // Feed a synthetic camera track; no request ever reaches OS hardware.
    await p.evaluate(()=>{
      const copy=document.createElement('canvas')
      copy.width=1000;copy.height=500
      const g=copy.getContext('2d')
      g.drawImage(frame,0,0)
      window.synthetic=copy.captureStream(15)
      window.ticker=setInterval(()=>g.fillRect(0,0,1,1),80)
      navigator.mediaDevices.getUserMedia=async()=>window.synthetic
    })
    await p.check('#consent')
    await p.click('#camera')
    await p.waitForFunction(()=>JSON.parse(document.querySelector('#json').textContent).rows[4].length===14)
    await p.click('#stop')
    assert.ok(await p.evaluate(()=>{
      clearInterval(window.ticker)
      return window.synthetic.getTracks().every(t=>t.readyState==='ended')
    }))
    await p.click('#example')
    const picture=await p.evaluate(()=>frame.toDataURL().split(',')[1])
    await p.check('#consent')
    await p.setInputFiles('#file',{name:'table.png',mimeType:'image/png',buffer:Buffer.from(picture,'base64')})
    await p.getByText('本地图片',{exact:true}).waitFor()
    assert.deepEqual((await state()).rows[4],hand)
    await p.setViewportSize({width:390,height:844})
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    assert.deepEqual(errors,[])
    console.log('vision UI passed')
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
