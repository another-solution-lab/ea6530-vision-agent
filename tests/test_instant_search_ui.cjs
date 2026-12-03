const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require('playwright');

test('instant search is immediately usable, appends ten without replacing cards, and cancels pending work', async t => {
  const browser = await chromium.launch({channel:'chrome'});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:390,height:844}});
  const site = 'http://instant-search.test', web = path.resolve(__dirname,'../web');
  const errors = [], requests = [], failures = [];
  let release, slowStarted;
  const started = new Promise(r => {slowStarted=r;});
  const delayed = new Promise(r => {release=r;});
  const hit = id => ({id,camera_name:'门口',time:1796196000,image:'/test.jpg',...(id===1?{matched_person:{bbox:[20,10,80,170],width:100,height:200}}:{})});
  const snap = n => ({id:'instant',method:'clip_similarity',state:'completed',percent:100,
    batch_start:n===20?1:21,batch_end:n,candidate_count:42,has_more:true,
    result_kind:'similarity',hits:Array.from({length:n},(_,i)=>hit(i+1))});
  const jpg = await fs.readFile(path.resolve(__dirname,'../samples/query-person.jpg'));
  page.on('pageerror',e => errors.push(e.message));
  page.on('requestfailed',r => failures.push(new URL(r.url()).pathname));
  await page.route(site+'/**', async route => {
    const url = new URL(route.request().url());
    const reply = json => route.fulfill({json});
    if (url.pathname==='/api/status') return reply({cameras:[],tasks:[],events:[hit(99)],latest_alert_id:0});
    if (url.pathname==='/api/search') {
      const body=route.request().postDataJSON();requests.push(body);
      if (body.text==='慢请求') {slowStarted();await delayed;return reply({hits:[hit(88)],ranking:snap(20)});}
      const ranking=snap(20);return reply({hits:ranking.hits,ranking});
    }
    if (url.pathname==='/api/search/ranking/instant/more') {
      assert.deepEqual(route.request().postDataJSON(),{after:20});return reply(snap(30));
    }
    if (url.pathname==='/test.jpg') return route.fulfill({body:jpg,contentType:'image/jpeg'});
    if (url.pathname.startsWith('/api/')) return reply({items:[]});
    const name=url.pathname==='/'?'index.html':url.pathname.slice(1);
    return route.fulfill({body:await fs.readFile(path.join(web,name)),contentType:name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html'});
  });
  await page.goto(site+'/#search');
  await page.locator('[data-search-example="背包的人"]').click();
  await page.locator('#eventGrid .event-card').nth(19).waitFor();
  assert.equal(requests[0].text,'背包的人');
  assert.equal(await page.locator('#rankingLabel').innerText(),'已找到相似画面');
  assert.ok(await page.locator('#rankingBar').isHidden());
  assert.equal(await page.locator('.match-outline').first().getAttribute('viewBox'),'0 0 100 200');
  assert.equal(await page.locator('.match-outline rect').first().getAttribute('width'),'60');
  assert.equal(await page.locator('.event-thumb.has-match img').first().evaluate(n=>getComputedStyle(n).objectFit),'contain');
  await page.evaluate(() => {window.firstCard=document.querySelector('.event-card');});
  await page.locator('#searchMore').click();
  await page.locator('#eventGrid .event-card').nth(29).waitFor();
  assert.equal(await page.locator('#eventGrid .event-card').count(),30);
  assert.ok(await page.locator('.event-card').first().evaluate(n => n===window.firstCard));
  await page.fill('#query','慢请求');await page.click('#searchSubmit');await started;
  await page.click('#cancelSearch');release();
  await page.waitForTimeout(100);
  assert.ok(failures.includes('/api/search'));
  assert.equal(await page.locator('#searchFeedback').innerText(),'搜索已取消，可以重新输入条件。');
  assert.ok(await page.locator('#cancelSearch').isHidden());
  await page.click('[data-mode=image]');
  assert.ok(await page.locator('#searchExamples').isHidden());
  await page.locator('#reference').setInputFiles({name:'query.jpg',mimeType:'image/jpeg',buffer:jpg});
  assert.ok(await page.locator('#filePreview').isVisible());
  await page.click('#removeReference');
  assert.ok(await page.locator('#filePreview').isHidden());
  assert.equal(await page.locator('#reference').evaluate(n=>n.files.length),0);
  assert.deepEqual(errors,[]);
});
