const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const {chromium} = require("playwright");

const site = "http://search-batches.test";
const web = path.resolve(__dirname, "../web");
const event = id => ({id, camera_name:"门口", time:1795800000, title:"事件 " + id});
const hits = ids => ids.map(event);
const series = Array.from({length:20}, (_, i) => i+1);
function snapshot(id, ids, fields = {}) {
  return {id, method:"clip_then_internvl_filter", state:"queued", percent:0,
    candidate_count:42, batch_start:1, batch_end:20, screened_count:0,
    accepted_count:0, batch_added:0, has_more:true, hits:hits(ids), order:ids, ...fields};
}
function gate() {
  let resolve;
  return {promise:new Promise(r => { resolve = r; }), resolve};
}

test("progressive filtering replaces every snapshot, appends only accepted events and retries the same batch", async t => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:390,height:844}});
  const errors = [], posts = [], cancellations = [];
  let current = snapshot("main", series), moreGate, nextMore;
  page.setDefaultTimeout(6000);
  page.on("pageerror", e => errors.push(e.message));
  await page.route(site + "/**", async route => {
    const req = route.request(), url = new URL(req.url());
    const reply = json => route.fulfill({json});
    if (url.pathname === "/api/status") return reply({cameras:[],events:[event(71)],tasks:[],latest_alert_id:0});
    if (url.pathname === "/api/search" || url.pathname === "/api/upload-image") {
      const id = url.pathname.endsWith("upload-image") ? "picture" : req.postDataJSON().text;
      if (id === "other") return reply({hits:hits([90]), ranking:snapshot(id,[90],{state:"completed",percent:100,has_more:false})});
      current = snapshot(id,series);
      return reply({hits:hits(series),ranking:current});
    }
    if (url.pathname.endsWith("/cancel")) {
      cancellations.push(url.pathname.split("/")[4]);
      return reply({state:"cancelled"});
    }
    if (url.pathname.endsWith("/more")) {
      const id = url.pathname.split("/")[4];
      posts.push({id,body:req.postDataJSON()});
      const pending = moreGate, answer = nextMore;
      if (pending) await pending.promise;
      if (id === current.id) current = answer;
      return reply(answer);
    }
    if (url.pathname.startsWith("/api/search/ranking/")) return reply(current);
    if (url.pathname.startsWith("/api/")) return reply({items:[]});
    const file = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
    const type = {".html":"text/html; charset=utf-8",".css":"text/css",".js":"application/javascript"}[path.extname(file)];
    return type ? route.fulfill({contentType:type,body:await fs.readFile(path.join(web,file))}) : route.fulfill({status:404});
  });
  const cards = page.locator("#eventGrid .event-card"), more = page.locator("#searchMore");
  const waitOrder = ids => page.waitForFunction(expected => [...document.querySelectorAll("#eventGrid .event-card")].map(n=>n.dataset.event).join(",")===expected, ids.join(","));
  const submit = async text => { await page.locator("#query").fill(text); await page.locator("#searchSubmit").click(); };
  await page.goto(site + "/#search"); await submit("main"); await waitOrder(series);
  assert.match(await page.locator("#rankingCounts").innerText(), /本批第 1～20 条/);
  await page.getByText(/列表含待筛选的首批候选/).waitFor();
  current = snapshot("main", series.slice(2), {state:"running",percent:10,screened_count:2});
  await waitOrder(series.slice(2));
  assert.ok(await more.isHidden());
  current = snapshot("main", [], {state:"completed",percent:100,screened_count:20});
  await waitOrder([]); await more.waitFor();
  await page.getByText("本批没有匹配事件，可继续检索。").waitFor();
  const second = {batch_start:21,batch_end:30,screened_count:20};
  moreGate = gate(); nextMore = snapshot("main",[],second);
  await more.click(); await more.evaluate(n=>n.click());
  await page.waitForFunction(()=>document.querySelector("#searchMore").disabled);
  assert.equal(posts.length,1);
  moreGate.resolve(); moreGate = null;
  await page.getByText("正在查找匹配事件…").waitFor();
  await page.locator("#rankingCounts").getByText(/本批第 21～30 条/).waitFor();
  assert.equal(await cards.count(),0);
  current = snapshot("main",[24],{...second,state:"running",percent:40,screened_count:24,accepted_count:1,batch_added:1});
  await waitOrder([24]);
  await page.evaluate(()=>{window.retainedCard=document.querySelector('[data-event="24"]');});
  current = {...current,state:"unavailable",reason:"资源暂忙",retryable:true};
  await page.getByRole("button",{name:"重试本批"}).waitFor();
  await page.getByText("资源暂忙",{exact:true}).waitFor();
  nextMore = {...current,state:"running",retryable:false,reason:""};
  await more.click(); await page.getByText("正在筛选候选事件",{exact:true}).waitFor();
  current = snapshot("main",[24,29],{...second,state:"completed",percent:100,screened_count:30,accepted_count:2,batch_added:2});
  await waitOrder([24,29]); await more.waitFor();
  assert.equal(await page.evaluate(()=>window.retainedCard===document.querySelector('[data-event="24"]')),true);
  const third = {batch_start:31,batch_end:40,screened_count:40,accepted_count:2,batch_added:0,state:"completed",percent:100};
  nextMore = snapshot("main",[24,29], third);
  await more.click(); await page.getByText(/本批已筛选 10 \/ 10.*本批新增 0 条/).waitFor();
  assert.deepEqual(await cards.evaluateAll(ns=>ns.map(n=>+n.dataset.event)),[24,29]);
  nextMore = snapshot("main",[41,24,29],{...third,batch_start:41,batch_end:42,screened_count:42,accepted_count:3,batch_added:1,has_more:false});
  await more.click(); await waitOrder([41,24,29]); assert.ok(await more.isHidden());
  assert.match(await page.locator("#rankingCounts").innerText(), /本批第 41～42 条/);
  assert.deepEqual(posts.map(i=>i.body),[{after:20},{after:30,retry:true},{after:30},{after:40}]);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth===innerWidth));

  // A continuation that returns after leaving the image query cannot affect a different search.
  await page.locator('[data-mode="image"]').click();
  const jpeg=await page.evaluate(()=>document.createElement("canvas").toDataURL("image/jpeg").split(",")[1]);
  await page.locator("#reference").setInputFiles({name:"photo.jpg",mimeType:"image/jpeg",buffer:Buffer.from(jpeg,"base64")});
  await page.locator("#searchSubmit").click();await waitOrder(series);
  current=snapshot("picture",[3],{state:"completed",percent:100,screened_count:20,accepted_count:1,batch_added:1});
  await waitOrder([3]); await more.waitFor();
  moreGate=gate(); nextMore=snapshot("picture",[3],{...second,state:"running",accepted_count:1});
  await more.click();await page.locator('[data-mode="text"]').click();await submit("other");await waitOrder([90]);
  moreGate.resolve();await page.waitForTimeout(220);
  assert.deepEqual(await cards.evaluateAll(ns=>ns.map(n=>+n.dataset.event)),[90]);
  assert.ok(cancellations.includes("picture"));
  assert.deepEqual(errors,[]);
});

test("text and image searches freeze the same local time range, including custom end dates", async t => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage({timezoneId:"America/Los_Angeles", viewport:{width:390,height:844}});
  const now = new Date("2026-03-10T04:05:06.789Z");
  await page.clock.setFixedTime(now);
  const searches = [], more = [], cancelled = [];
  const recent = event(77);
  const done = (id, active = false) => snapshot(id, [19], {
    state:active ? "running" : "completed", percent:active ? 5 : 100,
    screened_count:active ? 1 : 20, accepted_count:1, batch_added:1
  });
  await page.route(site + "/**", async route => {
    const req = route.request(), url = new URL(req.url()), reply = json => route.fulfill({json});
    if (url.pathname === "/api/status") return reply({cameras:[], events:[recent], tasks:[], latest_alert_id:0});
    if (url.pathname === "/api/search" || url.pathname === "/api/upload-image") {
      const image = url.pathname === "/api/upload-image";
      const payload = image ? Object.fromEntries(url.searchParams) : req.postDataJSON();
      searches.push({image, payload});
      return reply({hits:hits([19]), ranking:done("job" + searches.length, payload.text === "active")});
    }
    if (url.pathname.endsWith("/more")) {
      more.push({path:url.pathname, body:req.postDataJSON(), query:url.search});
      return reply({...done("job" + searches.length), batch_start:21, batch_end:30, has_more:false});
    }
    if (url.pathname.endsWith("/cancel")) {
      cancelled.push(url.pathname);
      return reply({state:"cancelled"});
    }
    if (url.pathname.startsWith("/api/search/ranking/")) return reply(done("job" + searches.length, true));
    if (url.pathname.startsWith("/api/")) return reply({items:[]});
    const file = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
    const contentType = {".html":"text/html; charset=utf-8",".css":"text/css",".js":"application/javascript"}[path.extname(file)];
    return contentType ? route.fulfill({contentType, body:await fs.readFile(path.join(web,file))}) : route.fulfill({status:404});
  });
  await page.goto(site + "/#search");
  const range = page.getByLabel("时间范围"), button = page.locator("#searchSubmit");
  const start = page.getByLabel("开始日期"), end = page.getByLabel("结束日期（含当天）");
  const run = async () => {
    const request = page.waitForResponse(r => ["/api/search","/api/upload-image"].includes(new URL(r.url()).pathname));
    await button.click();
    await request;
    await page.waitForFunction(() => document.querySelector("#resultsTitle").textContent === "搜索结果");
    return searches.at(-1);
  };
  const sec = date => new Date(date).getTime()/1000;
  const endNow = now.getTime()/1000;
  await page.locator("#query").fill("背包");
  assert.equal(await range.inputValue(),"all");
  assert.deepEqual((await run()).payload,{text:"背包"});
  for (const [choice, expected] of [["today",sec("2026-03-09T07:00:00Z")],
    ["week",endNow-7*86400],["month",endNow-30*86400]]) {
    await range.selectOption(choice);
    await page.getByRole("heading",{name:"最近事件"}).waitFor();
    await page.locator("#recentLimitControl").waitFor();
    assert.deepEqual((await run()).payload,{text:"背包",start_ts:expected,end_ts:endNow});
  }
  await range.selectOption("custom");
  const count = searches.length;
  await button.click();
  await page.getByText("请选择开始日期和结束日期。").waitFor();
  await start.fill("2026-03-09"); await end.fill("2026-03-08");
  await button.click(); await page.getByText("开始日期不能晚于结束日期。").waitFor();
  assert.equal(searches.length,count);
  await start.fill("2026-03-08");
  // The spring DST transition makes this inclusive local day 23 hours long.
  const bounds = {start_ts:sec("2026-03-08T08:00:00Z"),end_ts:sec("2026-03-09T07:00:00Z")};
  assert.deepEqual((await run()).payload, {text:"背包",...bounds});
  await page.locator('[data-mode="image"]').click();
  const jpeg = await page.evaluate(() => document.createElement("canvas").toDataURL("image/jpeg").split(",")[1]);
  await page.locator("#reference").setInputFiles({name:"query.jpg",mimeType:"image/jpeg",buffer:Buffer.from(jpeg,"base64")});
  assert.deepEqual(await run(), {image:true,payload:{start_ts:String(bounds.start_ts),end_ts:String(bounds.end_ts)}});
  await page.clock.setFixedTime(new Date("2026-03-15T12:00:00Z"));
  const continued = page.waitForResponse(r => r.url().endsWith("/more"));
  await page.locator("#searchMore").click(); await continued;
  assert.deepEqual(more,[{path:"/api/search/ranking/job6/more",body:{after:20},query:""}]);
  assert.equal(searches.length,6);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth === innerWidth));
  await page.locator('[data-mode="text"]').click(); await page.locator("#query").fill("active"); await run();
  const stopped = page.waitForResponse(r => r.url().endsWith("/cancel"));
  await range.selectOption("all"); await stopped;
  assert.deepEqual(cancelled,["/api/search/ranking/job7/cancel"]);
  assert.equal(searches.length,7);
});
