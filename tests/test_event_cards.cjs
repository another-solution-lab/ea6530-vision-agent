// Run with the existing UI-test Playwright installation and a local Chrome.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

test("recent cards separate visual evidence, task alerts and detailed measurements", async () => {
  const base = {
    camera_id: "office", camera_name: "走廊", time: 1795678045, image: "/frame.png", event_type: "motion",
    description: "3 张证据图的首尾间隔为 2 秒，变化像素最多占画面的 13.7%。",
    description_evidence: { observations: 3, labels: [] }, alerts: [],
  };
  const person = { id: "person", label: "人物", support: 2 };
  const visual = { observations: 3, labels: [person, { id: "light", label: "浅色上衣", support: 2 }] };
  const parcel = { type: "parcel", time: base.time, title: "疑似有人抱纸箱" };
  const events = [
    { ...base, id: 1, has_alert: true }, // A flag without a stored alert is insufficient.
    { ...base, id: 2, description_evidence: visual },
    { ...base, id: 3, event_type: "parcel", alerts: [parcel, parcel,
      { type: "zone", task_display_name: "禁区进入", title: "区域告警" },
      { type: "vehicle", task_name: "车道滞留" }] },
    { ...base, id: 4, description_evidence: { observations: 1, labels: [person] } },
    { ...base, id: 5, description_evidence: { observations: 3, labels: [{ ...person, support: 1 }] } },
  ];
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    const web = path.resolve(__dirname, "../web");
    await page.route("http://event-cards.test/**", async (route) => {
      const url = new URL(route.request().url());
      if (url.pathname === "/api/status")
        return route.fulfill({ json: { events, tasks: [{camera_id: "office", active: true, status: "running"}], cameras: [], latest_alert_id: 0 } });
      if (url.pathname.startsWith("/api/event/"))
        return route.fulfill({ json: events.find((e) => e.id === Number(url.pathname.split("/").pop())) });
      if (url.pathname.startsWith("/api/")) return route.fulfill({ json: { items: [], alerts: [] } });
      if (url.pathname === "/frame.png") return route.fulfill({ contentType: "image/png", body: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/FV8AAAAASUVORK5CYII=", "base64") });
      const filename = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
      const type = {".html":"text/html; charset=utf-8", ".js":"application/javascript", ".css":"text/css"}[path.extname(filename)];
      return type ? route.fulfill({ contentType: type, body: await fs.readFile(path.join(web, filename)) })
        : route.fulfill({status:404});
    });
    await page.goto("http://event-cards.test/#search");
    const cards = page.locator("#eventGrid .event-card");
    await cards.nth(4).waitFor();
    assert.equal(await cards.count(), events.length);
    for (const i of [0, 3, 4]) {
      assert.equal(await cards.nth(i).locator(".event-description,.chip").count(), 0);
      assert.match(await cards.nth(i).innerText(), /走廊/);
      assert.doesNotMatch(await cards.nth(i).innerText(), /变化|面积|13\.7%|提醒|疑似/);
      assert.equal(await cards.nth(i).locator(".event-thumb img").count(), 1);
    }
    assert.equal(await cards.nth(1).locator(".event-description").innerText(), "疑似穿浅色上衣的人");
    assert.deepEqual(await cards.nth(2).locator(".chip").allTextContents(), ["疑似送件", "禁区进入", "车道滞留"]);
    await cards.first().click();
    await page.locator("#eventDetail .detail-note").first().waitFor();
    assert.match(await page.locator("#eventDetail").innerText(), /13\.7%/);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
