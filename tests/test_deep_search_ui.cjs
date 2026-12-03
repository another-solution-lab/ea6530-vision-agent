const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('fs/promises'),path=require('path'),{chromium}=require('playwright');
const web=path.resolve(__dirname,'../web'),src='a'.repeat(32),child='b'.repeat(32);
const h=id=>({id,time:1796210000,camera_name:'门口',image:'/test.jpg',alerts:[],score:.7});
const initial=(empty=false)=>({id:src,state:'completed',method:'structured_hybrid',batch_end:empty?0:20,candidate_count:empty?0:20,has_more:false,hits:empty?[]:Array.from({length:20},(_,i)=>h(i+1)),deep_available:true,search_query:'背包的人',search_scope:{camera_id:'door',start_ts:1796120000,end_ts:1796210000}});
async function setup(t,{defer=false,running=false,empty=false,noMatch=false,exhausted=false,scopeEmpty=false,uncertainOnly=false}={}){
 const browser=await chromium.launch({channel:'chrome'});t.after(()=>browser.close());const page=await browser.newPage({viewport:{width:390,height:844}}),base='http://deep.test';
 const errors=[],requests=[];page.on('pageerror',e=>errors.push(e.message));const jpg=await fs.readFile(path.resolve(__dirname,'../samples/query-person.jpg'));
 let more=false,release,state=running?'running':'completed',pausedOnce=false;const gate=new Promise(r=>release=r);
 const deep=(s=state)=>({id:child,source_id:src,deep_search:true,search_query:'背包的人',search_scope:initial().search_scope,method:'deep_search',state:s,percent:s==='completed'?100:s==='paused'?30:10,batch_start:more?11:1,batch_end:more?20:10,screened_count:s==='completed'?(more?20:10):3,accepted_count:noMatch?0:s==='completed'?(more?2:1):1,batch_added:noMatch?0:more?1:2,candidate_count:45,has_more:!exhausted,exhausted,unknown_count:0,uncertain_count:noMatch?0:1,uncertain_hits:noMatch?[]:[{...h(22),deep_match:'uncertain',deep_unclear:['帽子细节不足']}],resume_ready:true,hits:noMatch?[]:s==='queued'?[]:s==='completed'?(more?[h(25),h(35)]:[h(25)]):[h(25)],...(scopeEmpty?{batch_start:0,batch_end:0,screened_count:0,candidate_count:0}:{} )});
 const originalDeep=deep;
 const snapshot=(s=state)=>({...originalDeep(s),...(uncertainOnly?{accepted_count:0,hits:[],order:[]}:{} )});
 await page.route(base+'/**',async route=>{
  const u=new URL(route.request().url()),p=u.pathname,body=()=>route.request().postDataJSON();const reply=json=>route.fulfill({json});
  if(p==='/api/status')return reply({cameras:[{id:'door',name:'家门口',status:'online'}],tasks:[],events:[],capacity:{cameras:8,tasks:4}});
  if(p==='/api/search')return reply({hits:initial(empty).hits,ranking:initial(empty),attributes:[]});
  if(p==='/api/upload-image')return reply({hits:initial().hits,ranking:{...initial(),deep_available:false,search_query:''}});
  if(p===`/api/search/ranking/${src}/deep`){requests.push({path:p,body:body()});if(defer)await gate;return reply(snapshot('queued'));}
  if(p===`/api/search/ranking/${src}/deep/cancel`){requests.push({path:p});return reply(initial());}
  if(p===`/api/search/ranking/${child}/pause`){requests.push({path:p});state='paused';pausedOnce=true;return reply({...deep(),resume_ready:false});}
  if(p===`/api/search/ranking/${child}/more`){requests.push({path:p,body:body()});if(pausedOnce){pausedOnce=false;state='completed';}else more=true;return reply(deep());}
  if(p===`/api/search/ranking/${child}/cancel`){requests.push({path:p});return reply(deep('cancelled'));}
  if(p===`/api/search/ranking/${child}`)return reply(snapshot());
  if(p==='/test.jpg')return route.fulfill({body:jpg,contentType:'image/jpeg'});
  if(p.startsWith('/api/'))return reply({items:[]});
  const n=p==='/'?'index.html':p.slice(1);return route.fulfill({body:await fs.readFile(path.join(web,n)),contentType:n.endsWith('.js')?'text/javascript':n.endsWith('.css')?'text/css':'text/html'});
 });
 await page.goto(base+'/#search');await page.fill('#query','背包的人');await page.click('#searchSubmit');await page.locator('#startDeepSearch').waitFor();
 return {page,errors,requests,jpg,release,complete:()=>state='completed'};
}
test('deep search supplements unseen events in a separate view, keeps frozen scope, continues ten and preserves quick cards',async t=>{
 const {page,errors,requests,jpg}=await setup(t);assert.match(await page.locator('#deepSearchHint').innerText(),/尚未展示.*占用板端算力.*影响实时检测响应/);assert.equal(requests.length,0);
 await page.evaluate(()=>window.quickFirst=document.querySelector('.event-card'));await page.fill('#query','另一个尚未提交的条件');
 await page.click('#startDeepSearch');await page.getByText('本轮查找完成',{exact:true}).waitFor();
 assert.deepEqual(requests[0].body,{after:20});assert.match(await page.locator('#deepSearchContext').innerText(),/背包的人.*家门口/);
 assert.deepEqual(await page.locator('.event-card').evaluateAll(v=>v.map(e=>Number(e.dataset.event))),[25]);
 assert.match(await page.locator('#deepUncertainSummary').innerText(),/1 条可能相关/);
 await page.click('#deepUncertainSummary');await page.locator('#deepUncertainGrid .event-card').waitFor();assert.equal(await page.locator('#eventGrid .event-card').count(),1);
 await page.click('#deepQuickResults');assert.ok(await page.locator('#deepUncertain').isHidden());assert.equal(await page.locator('.event-card').count(),20);assert.ok(await page.locator('.event-card').first().evaluate(n=>n===window.quickFirst));
 await page.click('#deepMatchedResults');await page.click('#searchMore');await page.waitForFunction(()=>document.querySelectorAll('#eventGrid .event-card').length===2);
 assert.deepEqual(requests.find(r=>r.path.endsWith('/more')).body,{after:10});assert.equal(requests.filter(r=>r.path.endsWith('/more')).length,1);
 await page.click('[data-mode=image]');await page.locator('#reference').setInputFiles({name:'q.jpg',mimeType:'image/jpeg',buffer:jpg});await page.click('#searchSubmit');await page.locator('.event-card').nth(19).waitFor();
 assert.ok(await page.locator('#startDeepSearch').isHidden());assert.ok(await page.locator('#deepSearchHint').isHidden());assert.ok(await page.locator('#deepResultTabs').isHidden());
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert.deepEqual(errors,[]);
});
test('streaming only shows judged matches; switching to quick results does not cancel the ongoing search',async t=>{
 const {page,requests,complete,errors}=await setup(t,{running:true});await page.click('#startDeepSearch');await page.getByText('正在查找更多画面',{exact:true}).waitFor();
 assert.equal(await page.locator('.event-card').count(),1);await page.click('#deepQuickResults');assert.equal(await page.locator('.event-card').count(),20);
 assert.ok(!requests.some(r=>r.path.endsWith('/cancel')));complete();await page.getByText('本轮查找完成',{exact:true}).waitFor();
 await page.click('#deepMatchedResults');assert.equal(await page.locator('#eventGrid .event-card').count(),1);assert.deepEqual(errors,[]);
});
test('zero fast results still offer deep search and a failed round does not claim the whole scope is empty',async t=>{
 const {page,errors}=await setup(t,{empty:true,noMatch:true});await page.click('#startDeepSearch');await page.getByText('本轮查找完成',{exact:true}).waitFor();
 assert.match(await page.locator('#eventGrid').innerText(),/本轮暂未找到明确匹配.*下一批/);assert.ok(await page.locator('#searchMore').isVisible());assert.match(await page.locator('#rankingPercent').innerText(),/本轮 100%/);assert.deepEqual(errors,[]);
});
test('pause keeps matches and cursor; resume uses the current round rather than another candidate window',async t=>{
 const {page,requests,errors}=await setup(t,{running:true});await page.click('#startDeepSearch');await page.getByText('正在查找更多画面',{exact:true}).waitFor();
 await page.click('#pauseDeepSearch');await page.getByText('查找已暂停',{exact:true}).waitFor();await page.waitForFunction(()=>!document.querySelector('#searchMore').disabled);
 assert.equal(await page.locator('.event-card').count(),1);assert.match(await page.locator('#searchMore').innerText(),/继续本轮/);
 await page.click('#searchMore');await page.getByText('本轮查找完成',{exact:true}).waitFor();assert.deepEqual(requests.find(r=>r.path.endsWith('/more')).body,{after:10});assert.deepEqual(errors,[]);
});
test('navigation during recall invalidates its source generation and cancels a late returned job',async t=>{
 const {page,requests,release,errors}=await setup(t,{defer:true});await page.click('#startDeepSearch');await page.waitForTimeout(50);await page.click('a[href="#cameras"]');release();await page.waitForTimeout(200);
 assert.ok(requests.some(r=>r.path.endsWith('/deep/cancel')));assert.ok(requests.some(r=>r.path===`/api/search/ranking/${child}/cancel`));assert.deepEqual(errors,[]);
});
test('scope exhaustion uses qualified wording and hides continuation',async t=>{
 const {page,errors}=await setup(t,{noMatch:true,exhausted:true,scopeEmpty:true});await page.click('#startDeepSearch');await page.getByText('当前范围查找完毕',{exact:true}).waitFor();
 assert.match(await page.locator('#rankingCounts').innerText(),/本轮已查 0 \/ 0/);assert.ok(await page.locator('#searchMore').isHidden());assert.match(await page.locator('#rankingMessage').innerText(),/不代表现场一定没有发生/);assert.deepEqual(errors,[]);
});
test('possible-only results open once, stay separate and respect the user closing them',async t=>{
 const {page,errors}=await setup(t,{uncertainOnly:true});await page.click('#startDeepSearch');await page.getByText('本轮查找完成',{exact:true}).waitFor();
 assert.equal(await page.locator('#eventGrid .event-card').count(),0);assert.equal(await page.locator('#deepUncertainGrid .event-card').count(),1);
 assert.ok(await page.locator('#deepUncertain').evaluate(n=>n.open));await page.click('#deepUncertainSummary');await page.waitForTimeout(1000);
 assert.ok(await page.locator('#deepUncertain').evaluate(n=>!n.open));assert.deepEqual(errors,[]);
});
