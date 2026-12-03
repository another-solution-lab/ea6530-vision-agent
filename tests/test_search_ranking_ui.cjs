// Local Chrome, the actual web assets, and a loopback API serving a real event clip.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const http = require("node:http");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const oldReview = {job_id:"obsolete", state:"failed", error:"陈旧复核提示"};
const event = (id, extra = {}) => ({
  id, time:1795800000, camera_name:"走廊 " + id, image:"/source.jpg",
  matched_image:"/matched.jpg", alerts:[], ...extra,
});
const candidates = [
  event(34, {clip_rank:5, score:.43, rerank_score:1.625, matched_seek:0.6, match_region:"frame",
    alerts:[{type:"parcel", review:oldReview}]}),
  event(9, {clip_rank:1, score:.85, rerank_score:.950}),
  event(21, {clip_rank:2, score:.82, rerank_score:null}),
];
const answer = (res, data, status = 200) => {
  res.writeHead(status, {"Content-Type":"application/json"}); res.end(JSON.stringify(data));
};
function deferred() {
  let resolve;
  const promise = new Promise(r => {resolve = r;});
  return {promise, resolve};
}

test("one result list moves through real ranking progress and preserves evidence; historical alerts only open their event", async t => {
  const requests = [], errors = [], failedRequests = [], delayed = deferred(), slowStarted = deferred();
  const taskGate = deferred();
  let taskRequests = 0, uploads = 0;
  const cancelled = new Set();
  const stalePoll = deferred(), staleStarted = deferred();
  const ranking = {id:"main",state:"queued",percent:0,order:[9,21,34]};

  const jpg = await fs.readFile(path.join(root, "samples/query-person.jpg"));
  const mp4 = await fs.readFile(path.join(root, "samples/delivery.mp4"));
  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, "http://localhost");
      requests.push(url.pathname + url.search);
      if (url.pathname === "/api/status")
        return answer(res, {events:[event(70)], cameras:[{id:"cam",name:"前门"}], tasks:[], latest_alert_id:1,
          language:{model:"InternVL3.5-1B",description:"设备任务解析"}});
      if (url.pathname === "/api/search") {
        const chunks = [];
        for await (const chunk of req) chunks.push(chunk);
        const body = JSON.parse(Buffer.concat(chunks));
        assert.deepEqual(Object.keys(body), ["text"]);
        if (body.text === "慢查询") {
          slowStarted.resolve(); await delayed.promise;
          return answer(res, {hits:[event(99)],ranking:{id:"late",state:"queued",percent:0}});
        }
        if (body.text === "待切换") return answer(res,{hits:[event(58)],ranking:{id:"old-get",state:"running",percent:17}});
        if (body.text === "繁忙样例") return answer(res,{hits:[event(63)],ranking:{
          id:"busy",state:"unavailable",percent:0,reason:"排序引擎忙，已显示向量检索结果。"}});
        if (body.text === "错误样例") return answer(res, {error:"搜索暂时不可用"}, 503);
        if (body.text === "向量初选") return answer(res,{hits:[event(78)],ranking:{
          id:null,method:"clip_preview",state:"unavailable",percent:0,reason:"模型筛选暂不可用，当前显示本批向量初选。"}});
        if (body.text === "空结果") return answer(res, {hits:[], ranking:{method:"clip", candidate_count:0, returned_count:0}});
        return answer(res, {hits:[candidates[1],candidates[2],candidates[0]], job_id:"ignored", review:oldReview,
          ranking:{id:"main",state:"queued",percent:0,method:"visual_ranking",candidate_count:12,returned_count:3}});
      }
      if (url.pathname.startsWith("/api/search/ranking/")) {
        const id = url.pathname.split("/")[4];
        if (req.method === "POST" && url.pathname.endsWith("/cancel")) {
          cancelled.add(id);return answer(res,{id,state:"cancelled"});
        }
        if (id === "old-get") {
          staleStarted.resolve();await stalePoll.promise;
          return answer(res,{id,state:"completed",percent:100,order:[58]});
        }
        if (id === "image-hot") return answer(res,{id,state:"completed",percent:100,order:[82,81]});
        return answer(res,ranking);
      }
      if (url.pathname === "/api/upload-image") {
        assert.equal(url.search, "");
        assert.equal(req.headers["content-type"], "image/jpeg");
        const chunks = [];
        for await (const chunk of req) chunks.push(chunk);
        assert.deepEqual([...Buffer.concat(chunks).subarray(0,2)], [255,216]);
        if (++uploads === 2) return answer(res, {hits:[event(81),event(82)],
          ranking:{id:"image-hot",state:"completed",percent:100}});
        return answer(res, {hits:[event(7,{clip_rank:1,score:.832,rerank_score:null})],
          ranking:{method:"clip_recall",candidate_count:1,returned_count:1}});
      }
      if (url.pathname === "/api/alerts") return answer(res, {items:[{
        alert_id:1, event_id:34, type:"parcel", time:1795800000, camera_name:"门口", review:oldReview,
      }],has_more:false});
      if (url.pathname === "/api/task") {
        taskRequests++; await taskGate.promise;
        return answer(res, {reply:"任务已创建。",interpretation:{model:"InternVL3.5-1B",executed:true,proposed_tool:"create_task"}});
      }
      if (url.pathname === "/api/event/34")
        return answer(res, event(34,{description:"真实短片播放测试", video:"/clip.mp4",
          alerts:[{type:"parcel",review:oldReview}],evidence:[{image:"/source.jpg"},{image:"/matched.jpg",seek:.6}]}));
      if (url.pathname === "/matched.jpg" || url.pathname === "/source.jpg") {
        res.writeHead(200,{"Content-Type":"image/jpeg"}); return res.end(jpg);
      }
      if (url.pathname === "/clip.mp4") {
        const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
        const first = range ? Number(range[1]) : 0;
        const last = range && range[2] ? Math.min(Number(range[2]),mp4.length-1) : mp4.length-1;
        const headers = {"Content-Type":"video/mp4","Accept-Ranges":"bytes","Content-Length":last-first+1};
        if (range) headers["Content-Range"] = `bytes ${first}-${last}/${mp4.length}`;
        res.writeHead(range ? 206 : 200,headers);
        return res.end(mp4.subarray(first,last+1));
      }
      if (url.pathname.startsWith("/api/")) return answer(res,{},404);
      const filename = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
      const type = {".html":"text/html; charset=utf-8", ".css":"text/css", ".js":"application/javascript"}[path.extname(filename)];
      if (!type || filename.includes("/")) return answer(res,{},404);
      res.writeHead(200, {"Content-Type":type}); res.end(await fs.readFile(path.join(root,"web",filename)));
    } catch (err) { errors.push(String(err)); answer(res,{},500); }
  });
  await new Promise(r => server.listen(0,"127.0.0.1",r));
  t.after(() => {delayed.resolve(); stalePoll.resolve(); taskGate.resolve(); server.closeAllConnections(); server.close();});
  const browser = await chromium.launch({channel:"chrome",headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.on("pageerror",error => errors.push(error.message));
  page.on("requestfailed", request => failedRequests.push(new URL(request.url()).pathname));
  page.setDefaultTimeout(6500);
  await page.goto("http://127.0.0.1:"+server.address().port+"/#search");
  const cards = page.locator("#eventGrid .event-card");
  const submit = async text => {
    await page.locator("#query").fill(text); await page.locator("#searchSubmit").click();
  };
  await cards.first().waitFor();
  await submit("慢查询"); await slowStarted.promise;
  await page.locator("#searchForm").evaluate(form => form.requestSubmit());
  await submit("有人经过");
  await page.locator('#eventGrid [data-event="34"]').waitFor();
  delayed.resolve();
  assert.equal(requests.filter(x => x==="/api/search").length,2);
  const order = () => cards.evaluateAll(ns=>ns.map(n=>n.dataset.event));
  assert.deepEqual(await order(),["9","21","34"]);
  await page.locator("#rankingPercent").getByText("0%", {exact:true}).waitFor();
  await page.evaluate(()=>{window.trackedCard=document.querySelector('.event-card[data-event="34"]');});
  assert.match(await page.locator("#resultsCount").innerText(),/3 条.*12 个候选/);
  assert.equal(await page.locator("#resultsTitle").innerText(),"搜索结果");
  assert.ok(await page.locator("#rankingPercent").evaluate(n=>parseFloat(getComputedStyle(n).fontSize)>=30));
  assert.ok(await page.locator("#rankingStatus").evaluate(p=>p.querySelector("progress").clientWidth >= p.clientWidth*.8));
  Object.assign(ranking,{state:"running",percent:37,order:[34,9,21]});
  await page.getByText("37%",{exact:true}).waitFor();
  assert.equal(await page.locator("#rankingBar").getAttribute("value"),"37");
  assert.deepEqual(await order(),["34","9","21"]);
  assert.ok(await cards.first().evaluate(n=>n===window.trackedCard));
  assert.equal(new URL(await cards.first().locator("img").getAttribute("src")).pathname,"/matched.jpg");
  assert.equal(await cards.first().locator(".chip").textContent(),"疑似送件");
  assert.doesNotMatch(await cards.first().innerText(),/复核|排序|置信度|%|匹配/);
  Object.assign(ranking,{state:"running",percent:65,order:[21,34,9]});
  await page.getByText("65%",{exact:true}).waitFor();
  assert.deepEqual(await order(),["21","34","9"]);
  Object.assign(ranking,{state:"completed",percent:100,order:[9,34,21]});
  await page.getByText("100%",{exact:true}).waitFor();
  assert.deepEqual(await order(),["9","34","21"]);
  assert.ok(await cards.nth(1).evaluate(n=>n===window.trackedCard));
  assert.equal(await page.locator("#rankingLabel").textContent(),"排序完成");
  assert.doesNotMatch(await page.locator("#search").innerText(),/精排范围|复核|核验|置信度/);
  await cards.nth(1).click();
  await page.waitForFunction(()=>{
    const video=document.querySelector("#eventDetail video");
    return video && video.readyState>=2 && Math.abs(video.currentTime-.6)<.1;
  });
  assert.equal(await page.locator("#eventDetail .detail-frames img").count(),2);
  assert.doesNotMatch(await page.locator("#eventDetail").innerText(),/陈旧复核提示/);
  await page.locator("[data-close=eventDialog]").click();
  await submit("待切换");await staleStarted.promise;
  await page.locator("[data-mode=image]").click();
  await page.locator("#reference").setInputFiles({name:"reference.jpg",mimeType:"image/jpeg",buffer:jpg});
  await page.locator("#searchSubmit").click();
  await page.locator('#eventGrid [data-event="7"]').waitFor();
  stalePoll.resolve();
  assert.ok(await page.locator("#rankingStatus").isHidden());
  assert.deepEqual(await order(),["7"]);
  assert.deepEqual([...cancelled].sort(),["old-get"]);
  // The initial fetch is now actively aborted; an unseen late response cannot
  // overwrite the current query and has no known ranking ID to cancel.
  assert.ok(failedRequests.includes("/api/search"));
  assert.match(await page.locator("#resultsCount").innerText(),/CLIP 相似度排序/);
  await page.locator("#searchSubmit").click();
  await page.waitForFunction(()=>document.querySelector("#eventGrid .event-card")?.dataset.event==="82");
  assert.deepEqual(await order(),["82","81"]);
  assert.equal(await page.locator("#rankingPercent").innerText(),"100%");
  await page.locator("#clearSearch").click();
  await page.locator('#eventGrid [data-event="70"]').waitFor();
  assert.equal(await page.locator("#recentLimitControl").isVisible(),true);
  await page.locator("[data-mode=text]").click();
  await submit("空结果");await page.getByText("本次查询没有匹配事件。").waitFor();
  await submit("繁忙样例");await page.getByText("排序暂不可用",{exact:true}).waitFor();
  assert.match(await page.locator("#rankingMessage").innerText(),/排序引擎忙/);
  assert.deepEqual(await order(),["63"]);
  await submit("向量初选");await page.getByText("模型筛选暂不可用，当前显示本批向量初选。").waitFor();
  assert.deepEqual(await order(),["78"]);assert.ok(await page.locator("#rankingBar").isHidden());
  await submit("错误样例");await page.getByText("搜索暂时不可用").waitFor();
  await submit("待切换");
  await page.locator('#eventGrid [data-event="58"]').waitFor();
  await page.locator("a[data-page=tasks]").click();
  const row=page.locator("#taskAlertsList .alert-row");
  await row.getByText("疑似送件").waitFor();
  assert.doesNotMatch(await row.innerText(),/复核|重试/);
  await row.click();await page.getByText("真实短片播放测试").waitFor();
  await page.locator("[data-close=eventDialog]").click();
  await page.locator("#taskText").fill("有人背包进入时提醒我");
  await page.locator("#submitTask").click();
  await page.locator("#taskForm[aria-busy=true]").waitFor();
  assert.equal(await page.locator("#submitTask").isDisabled(),true);
  await page.locator("#taskForm").evaluate(form=>form.requestSubmit());
  assert.equal(taskRequests,1); taskGate.resolve();
  await page.getByText("任务已创建。").waitFor();
  await page.getByText("查看任务解析").click();
  await page.getByText(/本次已调用模型 · InternVL3.5-1B/).waitFor();
  assert.deepEqual(requests.filter(url=>url.startsWith("/api/review")),[]);
  await page.setViewportSize({width:390,height:844});
  await page.locator("a[data-page=search]").click();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
});
