// Headless Chrome, real web assets, synthetic same-origin API. No board required.
const { after, before, test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const site = "http://task-alerts.test";
const web = path.resolve(__dirname, "../web");
const stamp = 1795678000;
const newestFirst = (a, b) => b.time - a.time || b.alert_id - a.alert_id;
let browser;
before(async () => { browser = await chromium.launch({channel: "chrome", headless: true}); });
after(async () => { await browser?.close(); });

function alert(id, time = stamp + Math.floor(id / 3), camera = "office") {
  return {
    alert_id: id, event_id: 1000 + id, time, peak_offset: 11.5,
    camera_id: camera, camera_name: "测试位置-" + id,
    type: "parcel", title: "疑似有人抱纸箱", state: "pending",
  };
}

async function openTasks(t, alerts, viewport = {width: 1400, height: 900}, fixture = {}) {
  const page = await browser.newPage({viewport});
  page.setDefaultTimeout(7000);
  t.after(() => page.close());
  const queries = [], details = [], errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const recent = [
    {id: 4000, time: stamp + 120, camera_name: "近期普通活动", event_type: "motion", alerts: []},
  ];
  if (alerts.length) {
    const linked = alerts[0];
    recent.push({id: linked.event_id, time: linked.time, camera_name: linked.camera_name,
      event_type: "motion", alerts: [linked]});
  }
  await page.route(site + "/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/status") {
      return route.fulfill({json: {
        latest_alert_id: Math.max(0, ...alerts.map((a) => a.alert_id)), events: recent,
        cameras: [{id: "office", name: "前台", online: false}],
        tasks: fixture.tasks || [{camera_id: "office", camera_name: "前台", active: true, status: "running"}],
      }});
    }
    if (url.pathname === "/api/task" && fixture.create)
      return route.fulfill({json:await fixture.create(route.request().postDataJSON())});
    if (url.pathname === "/api/alerts") {
      const q = url.searchParams;
      queries.push(Object.fromEntries(q));
      const limit = Number(q.get("limit") || 100);
      let found;
      if (q.has("after_id")) {
        found = alerts.filter((a) => a.alert_id > Number(q.get("after_id")))
          .sort((a, b) => a.alert_id - b.alert_id);
      } else {
        found = [...alerts].sort(newestFirst);
        if (q.has("before_time") && q.has("before_id")) {
          const time = Number(q.get("before_time")), id = Number(q.get("before_id"));
          found = found.filter((a) => a.time < time || (a.time === time && a.alert_id < id));
        }
      }
      return route.fulfill({json: {items: found.slice(0, limit), has_more: found.length > limit}});
    }
    if (url.pathname.startsWith("/api/event/")) {
      const id = Number(url.pathname.split("/").pop());
      details.push(id);
      const hit = alerts.find((a) => a.event_id === id);
      return route.fulfill({json: {id, camera_name: hit?.camera_name, time: hit?.time,
        description: "这段合成告警的关联证据。", alerts: hit ? [hit] : []}});
    }
    if (url.pathname.startsWith("/api/")) return route.fulfill({json: {items: [], alerts: []}});
    const file = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
    const mime = {".html":"text/html; charset=utf-8", ".js":"application/javascript", ".css":"text/css"}[path.extname(file)];
    return mime ? route.fulfill({contentType: mime, body: await fs.readFile(path.join(web, file))})
      : route.fulfill({status: 404});
  });
  await page.goto(site + "/#tasks");
  await page.waitForFunction(() => document.querySelector("#taskCapacity").textContent.includes(" / "));
  return {page, queries, details, errors, rows: page.locator("#taskAlertsList .alert-row")};
}

async function assertRows(page, rows, expected) {
  await page.waitForFunction((n) => document.querySelectorAll("#taskAlertsList .alert-row").length === n, expected.length);
  const ids = (await rows.allInnerTexts()).map((text) => Number(text.match(/测试位置-(\d+)/)?.[1]));
  assert.deepEqual(ids, expected.map((a) => a.alert_id));
}

test("persisted alerts, live inserts and overlapping history pages use the right order and event", async (t) => {
  const alerts = Array.from({length: 27}, (_, i) => alert(i + 1));
  const {page, rows, queries, details, errors} = await openTasks(t, alerts);
  const initial = [...alerts].sort(newestFirst).slice(0, 20);
  await assertRows(page, rows, initial);
  assert.match(await rows.first().innerText(), /疑似送件|疑似有人抱纸箱/);
  assert.match(await rows.first().innerText(), /\d{2}:\d{2}/);
  assert.ok(queries.some((q) => q.order === "time" && q.limit === "20" && !q.before_id));
  assert.ok(await page.locator("#eventAlerts").isHidden(), "old records did not open a new notification");
  const more = page.locator("#loadMoreAlerts");
  assert.ok(await more.isVisible());

  // A late-written alert for a retired camera belongs in the next history page as well.
  const live = alert(28, stamp + 15);
  live.event_id = 42; // A new alert may attach to an older event.
  const late = alert(29, stamp + 1, "retired");
  alerts.push(live, late);
  await assertRows(page, rows, [...initial, live, late].sort(newestFirst));
  assert.ok(queries.some((q) => q.after_id === "27"));
  const dismiss = page.locator("#dismissAlert");
  if (await dismiss.isVisible()) await dismiss.click();

  await more.click();
  await assertRows(page, rows, [...alerts].sort(newestFirst));
  const cursor = initial.at(-1);
  assert.ok(queries.some((q) => q.before_id === String(cursor.alert_id) && q.before_time === String(cursor.time)));
  assert.ok(await more.isHidden() || await more.isDisabled());
  const row = rows.filter({hasText: /测试位置-28\b/});
  const action = row.locator("button, a").first();
  if (await action.count()) await action.click(); else await row.click();
  await page.getByText("这段合成告警的关联证据。", {exact: true}).waitFor();
  assert.deepEqual(details, [42]);
  assert.match(await page.locator("#eventDetail").innerText(), /测试位置-28/);
  await page.locator('[data-close="eventDialog"]').click();

  await page.locator('a[data-page="search"]').click();
  const cards = page.locator("#eventGrid .event-card");
  await cards.nth(1).waitFor();
  assert.equal(await cards.count(), 2);
  assert.equal(await cards.filter({hasText: "近期普通活动"}).locator(".chip").count(), 0);
  assert.deepEqual(await cards.filter({hasText: "测试位置-1"}).locator(".chip").allTextContents(), ["疑似送件"]);
  assert.deepEqual(errors, []);
});

test("typed task templates and actual executor receipt do not claim success before loading", async t => {
  const task={camera_id:'office',camera_name:'前台',active:true,status:'starting',detection_enabled:true,
    plan:{version:2,kind:'delivery_arrival',condition:'有人送快递进来提醒我',zone:[[0,0],[1,0],[1,1],[0,1]],duration_seconds:1},execution:null};
  const {page,errors}=await openTasks(t,[],{width:390,height:844},{tasks:[task]});
  const row=page.locator('#taskStatus .task-box');
  await row.getByText('准备检测',{exact:true}).waitFor();
  assert.match(await row.innerText(),/不能确认快递员身份或完成交付/);
  await page.getByRole('button',{name:'人员停留',exact:true}).click();
  assert.equal(await page.locator('#taskText').inputValue(),'有人在区域内停留30秒时提醒我');
  task.status='running';task.execution={loaded:true,state:'tracking',detector_calls:1};
  await row.getByText('正在积累证据',{exact:true}).waitFor();
  await row.evaluate(n=>window.originalTask=n);
  task.execution.detector_calls=2;
  await page.waitForTimeout(1800);
  assert.ok(await row.evaluate(n=>n===window.originalTask),'per-frame counters must not replace the task card');
  task.execution.state='uncertain';
  await row.getByText('证据不足，继续观察',{exact:true}).waitFor();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
});

test("visual tasks accept free text and show the actual model plan, output, timing and interruption", async t => {
  const tasks = [], requests = [];
  const plan = {version:1, condition:"有人穿红色上衣经过", negative_condition:"只有红色物品，画面中无人"};
  const raw = "检测|" + plan.condition + "|" + plan.negative_condition;
  const model = "InternVL3.5-1B/flash64-a16w8";
  const semanticAlert = {...alert(1), type:"semantic", title:"疑似" + plan.condition,
    label:plan.condition, condition:plan.condition, negative_condition:plan.negative_condition};
  let unblock;
  const gate = new Promise(resolve => { unblock = resolve; });
  const fixture = {tasks, create:async body => {
    requests.push(body);
    if (requests.length === 1) {
      await gate;
      tasks.push({camera_id:"office",camera_name:"前台",active:true,scenario:"visual_semantic",
        scenario_name:plan.condition, plan, instruction:body.text});
      return {accepted:true, reply:"已创建视觉任务。", task:tasks[0], interpretation:{
        model, executed:true, mode:"ea6530_npu", proposed_tool:"create_visual_task",
        outputs:[raw], inference_ms:1234.5}};
    }
    if (requests.length === 3) return {accepted:false,reply:"已达到任务容量。",interpretation:{
      model,executed:false,mode:"not_run",reason:"capacity_full"}};
    return {accepted:false, reply:"任务尚未创建。", interpretation:{model,executed:false,
      mode:"interrupted", error:"模型已让出资源，请重试。"}};
  }};
  const {page, rows, errors} = await openTasks(t,[semanticAlert],{width:390,height:844},fixture);
  const field = page.getByLabel("任务指令"), submit = page.locator("#submitTask");
  assert.equal(await field.inputValue(),"");
  await rows.first().getByText(semanticAlert.title,{exact:true}).waitFor();
  await page.getByRole("button",{name:"填入示例"}).click();
  assert.equal(await field.inputValue(),"有人穿红色上衣经过时提醒我");
  await submit.click();
  assert.ok(await submit.isDisabled());
  await page.locator("#taskForm").evaluate(f => f.requestSubmit());
  unblock();
  const task = page.locator("#taskStatus .task-box");
  await task.getByText(plan.condition,{exact:true}).waitFor();
  await task.getByText("对照画面 · " + plan.negative_condition).waitFor();
  assert.deepEqual(requests,[{camera_id:"office",text:"有人穿红色上衣经过时提醒我"}]);
  const parsed = page.locator("#chatList details").first();
  await parsed.locator("summary").click();
  await parsed.getByText("本次已调用模型 · " + model).waitFor();
  await parsed.getByText("工具 · create_visual_task").waitFor();
  await parsed.getByText("推理耗时 · 1,234.5 毫秒").waitFor();
  assert.equal(await parsed.locator(".model-answer").textContent(),raw);
  await task.getByRole("button",{name:"删除",exact:true}).click();
  assert.match(await page.locator("#deletePrompt").innerText(), /前台.*有人穿红色上衣经过/);
  await page.locator("#deleteDialog").getByRole("button",{name:"取消"}).click();
  await field.fill("门口有狗时提醒我"); await submit.click();
  const interrupted = page.locator("#chatList details").nth(1);
  await interrupted.locator("summary").click();
  await interrupted.getByText("模型解析已中断 · " + model).waitFor();
  await interrupted.getByText("模型已让出资源，请重试。").waitFor();
  assert.equal(await interrupted.locator(".model-answer").count(),0);
  assert.deepEqual(requests[1],{camera_id:"office",text:"门口有狗时提醒我"});
  await field.fill("车辆驶入时提醒我"); await submit.click();
  await page.getByText("已达到任务容量。").waitFor();
  const skipped = page.locator("#chatList details").nth(2);
  await skipped.locator("summary").click();
  await skipped.getByText("本次未执行模型 · " + model).waitFor();
  assert.equal(await skipped.locator(".model-answer").count(),0);
  await page.locator('a[data-page="search"]').click();
  await page.locator("#eventGrid .chip").getByText(semanticAlert.title,{exact:true}).waitFor();
  assert.deepEqual(errors,[]);
});

async function panelBox(page, child) {
  return page.locator(child).evaluate((el) => {
    const {x, y, width, height} = el.closest(".panel").getBoundingClientRect();
    return {x, y, right: x + width, bottom: y + height};
  });
}

test("zero alerts and one active task remain separate on desktop and single-column mobile", async (t) => {
  const {page, rows, queries, errors} = await openTasks(t, []);
  await page.locator(".task-alerts").getByText(/尚无|暂无|还没有|尚未/).waitFor();
  assert.ok(queries.some((q) => q.order === "time"));
  assert.equal(await rows.count(), 0);
  assert.ok(await page.locator("#eventAlerts").isHidden());
  assert.ok(await page.locator("#loadMoreAlerts").isHidden() || await page.locator("#loadMoreAlerts").isDisabled());
  assert.match(await page.locator("#taskStatus").innerText(), /前台/);

  const panels = () => Promise.all(["#taskForm", "#taskStatus", "#taskAlertsList"].map((s) => panelBox(page, s)));
  const [form, status, history] = await panels();
  assert.ok(Math.abs(form.x - status.x) < 2 && status.y >= form.bottom, "task status is below the form");
  assert.ok(history.x >= form.right && history.x >= status.right && Math.abs(history.y - form.y) < 2,
    "alert history occupies the right column");
  await page.setViewportSize({width: 390, height: 844});
  const mobile = await panels();
  for (const panel of mobile) {
    assert.ok(Math.abs(panel.x - mobile[0].x) < 2 && Math.abs(panel.right - mobile[0].right) < 2);
    assert.ok(panel.x >= 0 && panel.right <= 390, "panels fit the mobile viewport");
  }
  const stacked = [...mobile].sort((a, b) => a.y - b.y);
  assert.ok(stacked[1].y >= stacked[0].bottom && stacked[2].y >= stacked[1].bottom);
  assert.deepEqual(errors, []);
});
