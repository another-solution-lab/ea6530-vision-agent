const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require('playwright');

(async () => {
  const out = path.resolve(process.argv[2] || 'artifacts/private/browser-v0');
  await fs.mkdir(out, {recursive:true});
  const browser = await chromium.launch({channel:'chrome'});
  const page = await browser.newPage({viewport:{width:1440,height:1000},timezoneId:'Asia/Shanghai'});
  const evidence = {errors:[]};
  page.on('pageerror', err => evidence.errors.push(err.message));
  try {
    await page.goto('http://192.0.2.105:8765/#search');
    await page.locator('.event-card').first().waitFor();
    await page.fill('#query', '穿黑色衣服且戴帽子的人');
    const start = Date.now();
    await page.click('#searchSubmit');
    await page.getByRole('heading', {name:'搜索结果',exact:true}).waitFor();
    await page.locator('.event-card').first().waitFor();
    await page.waitForFunction(() => {
      const img = document.querySelector('.event-card img');
      return img && img.complete && img.naturalWidth > 0;
    });
    evidence.first_usable_ms = Date.now() - start;
    evidence.results = await page.locator('.event-card').count();
    evidence.status = await page.locator('#rankingStatus').innerText();
    await page.screenshot({path:path.join(out,'search.png'),fullPage:true});
    await page.goto('http://192.0.2.105:8765/#cameras');
    await page.locator('.camera-card').first().waitFor();
    await page.waitForTimeout(2500);
    evidence.preview = await page.locator('.camera-card video').evaluateAll(vs => vs.map(v => ({
      ready:v.readyState, time:v.currentTime, width:v.videoWidth,height:v.videoHeight,paused:v.paused})));
    await page.screenshot({path:path.join(out,'cameras.png'),fullPage:true});
    await page.goto('http://192.0.2.105:8765/#tasks');
    await page.locator('#taskText').waitFor();
    await page.screenshot({path:path.join(out,'tasks.png'),fullPage:true});
  } finally {
    await fs.writeFile(path.join(out,'evidence.json'),JSON.stringify(evidence,null,2));
    console.log(JSON.stringify(evidence));
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode=1; });
