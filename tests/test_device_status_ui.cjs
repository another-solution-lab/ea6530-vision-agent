const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('fs/promises'),path=require('path'),{chromium}=require('playwright');

test('startup restores without replaying historical alerts and connection loss is visible on search',async t=>{
  const browser=await chromium.launch({channel:'chrome'});t.after(()=>browser.close());
  const page=await browser.newPage(),site='http://device-status.test',web=path.resolve(__dirname,'../web');
  let phase='starting',alertFetches=0;const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route(site+'/**',async route=>{
    const p=new URL(route.request().url()).pathname;
    if(p==='/api/status'){
      if(phase==='offline')return route.abort('failed');
      return route.fulfill({json:{cameras:[],tasks:[],events:[],capacity:{cameras:8,tasks:4},
        ...(phase==='starting'?{startup:{state:'starting',message:'设备正在准备本地模型。'}}:{latest_alert_id:77})}});
    }
    if(p==='/api/search')return route.abort('failed');
    if(p.startsWith('/api/alerts'))alertFetches++;
    if(p.startsWith('/api/'))return route.fulfill({json:{items:[]}});
    const name=p==='/'?'index.html':p.slice(1);
    return route.fulfill({body:await fs.readFile(path.join(web,name)),contentType:name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html'});
  });
  await page.goto(site+'/#search');await page.locator('#startupNotice').waitFor();
  assert.match(await page.locator('#eventGrid').innerText(),/设备正在准备/);
  phase='ready';await page.evaluate(()=>refresh());
  assert.ok(await page.locator('#startupNotice').isHidden());
  assert.ok(await page.locator('#eventAlerts').isHidden());assert.equal(alertFetches,0);
  phase='offline';await page.evaluate(()=>refresh());
  assert.ok(await page.locator('#deviceError').isVisible());
  await page.fill('#query','穿蓝色上衣的人');await page.click('#searchSubmit');
  await page.locator('#searchMessage').getByText('暂时无法连接设备，请稍后重试。',{exact:true}).waitFor();
  assert.deepEqual(errors,[]);
});
