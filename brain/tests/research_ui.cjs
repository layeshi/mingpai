const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM})
  try{
    const page=await browser.newPage()
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    page.setDefaultTimeout(15000)
    await page.goto(process.argv[2])
    if(await page.locator('a[href="/research.html"]').count())await page.click('a[href="/research.html"]')
    await page.click('#research')
    await page.selectOption('#variant','sc')
    assert.match(await page.innerText('#rank'),/四川 v1/)
    await page.selectOption('#variant','mcr')
    await page.click('#loadPair')
    assert.equal(await page.inputValue('#candidate'),'B11')
    await page.fill('#count','6')
    await page.click('#start')
    await page.getByText(/研发对比 · 完整性通过/).waitFor()
    await page.locator('details:has([id^=probe]) summary').first().click()
    await page.locator('[id^=probe]').first().click()
    await page.locator('[id^=result]').first().getByText(/净分/).waitFor()
    await page.locator('[id^=case]').first().click()
    await page.getByText(/玩家视角 ·/).waitFor()
    await page.click('#close')
    await page.setViewportSize({width:390,height:844})
    await page.click('#research')
    if(process.argv[3]){
      for(const k of await page.locator('[id^=bank-]').evaluateAll(nodes=>nodes.map(n=>n.id))){
        await page.click('#'+k)
        await page.locator('#exercise h4').filter({hasText:k.slice(5)}).waitFor()
        await page.click('#exercise summary')
        const id=await page.innerText('#exercise h4')
        await page.click('#another')
        await page.waitForFunction(old=>document.querySelector('#exercise h4').innerText!==old,id)
      }
      assert.equal(await page.locator('[id^=bank-]').count(),9)
    }
    assert.ok(await page.evaluate(()=>lab.scrollWidth<=lab.clientWidth))
    assert.deepEqual(errors,[])
    console.log('research UI passed',await page.inputValue('#history'))
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
