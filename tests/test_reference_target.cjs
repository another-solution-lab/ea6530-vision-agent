const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('fs/promises'),path=require('path'),{chromium}=require('playwright');

test('reference target uploads exactly the selected pixels, supports cancel, reset and new image',async t=>{
  const browser=await chromium.launch({channel:'chrome'});t.after(()=>browser.close());
  const page=await browser.newPage({viewport:{width:390,height:844}}),uploads=[],errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const web=path.resolve(__dirname,'../web'),site='http://reference.test';
  await page.route(site+'/**',async route=>{
    const p=new URL(route.request().url()).pathname;
    if(p==='/api/status')return route.fulfill({json:{cameras:[],tasks:[],events:[],latest_alert_id:0}});
    if(p==='/api/upload-image'){
      uploads.push(route.request().postDataBuffer());
      return route.fulfill({json:{hits:[],ranking:{method:'clip_similarity',state:'completed',percent:100,has_more:false}}});
    }
    if(p.startsWith('/api/'))return route.fulfill({json:{items:[]}});
    const name=p==='/'?'index.html':p.slice(1);
    return route.fulfill({body:await fs.readFile(path.join(web,name)),contentType:name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html'});
  });
  await page.goto(site+'/#search');await page.click('[data-mode=image]');
  const uri=await page.evaluate(()=>{
    const c=document.createElement('canvas');c.width=400;c.height=200;
    const x=c.getContext('2d');x.fillStyle='red';x.fillRect(0,0,200,200);x.fillStyle='blue';x.fillRect(200,0,200,200);
    return c.toDataURL('image/png').split(',')[1];
  });
  const file={name:'two-targets.png',mimeType:'image/png',buffer:Buffer.from(uri,'base64')};
  await page.locator('#reference').setInputFiles(file);
  await page.click('#selectReferenceTarget');await page.locator('#referenceTargetDialog').waitFor();
  const box=await page.locator('#referenceTargetCanvas').boundingBox();
  await page.mouse.move(box.x+box.width/2,box.y);await page.mouse.down();
  await page.mouse.move(box.x+box.width,box.y+box.height,{steps:6});await page.mouse.up();
  await page.click('#applyReferenceTarget');
  assert.ok(await page.locator('#resetReferenceTarget').isVisible());
  await page.click('#searchSubmit');await page.waitForFunction(()=>document.querySelector('#searchSubmit').textContent==='搜索事件');
  const inspect=async buffer=>page.evaluate(async base64=>{
    const img=new Image();img.src='data:image/jpeg;base64,'+base64;await img.decode();
    const c=document.createElement('canvas');c.width=img.naturalWidth;c.height=img.naturalHeight;
    c.getContext('2d').drawImage(img,0,0);return {width:c.width,height:c.height,pixel:[...c.getContext('2d').getImageData(10,10,1,1).data]};
  },buffer.toString('base64'));
  let result=await inspect(uploads[0]);assert.equal(result.width,200);assert.equal(result.height,200);assert.ok(result.pixel[2]>240&&result.pixel[0]<10);
  await page.click('#selectReferenceTarget');await page.click('#referenceTargetFull');
  await page.locator('#referenceTargetDialog [data-close]').first().click();
  await page.click('#searchSubmit');await page.waitForFunction(()=>document.querySelector('#searchSubmit').textContent==='搜索事件');
  assert.equal((await inspect(uploads[1])).width,200);
  await page.click('#resetReferenceTarget');await page.click('#searchSubmit');await page.waitForFunction(()=>document.querySelector('#searchSubmit').textContent==='搜索事件');
  result=await inspect(uploads[2]);assert.equal(result.width,400);assert.ok(result.pixel[0]>240);
  await page.locator('#reference').setInputFiles(file);
  assert.ok(await page.locator('#resetReferenceTarget').isHidden());
  await page.click('#removeReference');assert.ok(await page.locator('#filePreview').isHidden());
  assert.deepEqual(errors,[]);
});
