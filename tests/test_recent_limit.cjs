// Run with the existing Playwright UI-test dependency and a local Chrome.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

test("recent-event limit persists and stays independent of text or image search", async () => {
  const site = "http://recent-limit.test";
  const web = path.resolve(__dirname, "../web");
  const events = Array.from({length: 206}, (_, i) => ({
    id: 206 - i, camera_name: "合成机 " + (206 - i), time: 1795678045 - i,
    event_type: "motion", alerts: [],
  }));
  const searches = [];
  const errors = [];
  const browser = await chromium.launch({channel: "chrome", headless: true});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(6000);
    page.on("pageerror", (e) => errors.push(e.message));
    await page.route(site + "/**", async (route) => {
      const url = new URL(route.request().url());
      if (url.pathname === "/api/status") {
        return route.fulfill({json: {
          events: events.slice(0, 200), cameras: [], tasks: [], latest_alert_id: 0,
        }});
      }
      if (url.pathname === "/api/search" || url.pathname === "/api/upload-image") {
        searches.push(url.pathname);
        const hits = events.slice(url.pathname === "/api/search" ? -7 : -9);
        return route.fulfill({json: {hits, candidates: hits.length}});
      }
      if (url.pathname.startsWith("/api/")) return route.fulfill({json: {items: []}});
      const file = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
      const mime = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css"}[path.extname(file)];
      if (!mime) return route.fulfill({status: 404});
      return route.fulfill({contentType: mime, body: await fs.readFile(path.join(web, file))});
    });
    const limit = page.locator("#recentLimit");
    const limitControl = page.locator("#recentLimitControl");
    const cards = page.locator("#eventGrid .event-card");
    const waitCount = (n) => page.waitForFunction(
      (expected) => document.querySelectorAll("#eventGrid .event-card").length === expected, n);
    await page.goto(site + "/#cameras");
    await page.locator('a[data-page="search"]').click();
    await limit.waitFor();
    await waitCount(20);
    assert.equal(await limit.getAttribute("type"), "number");
    assert.equal(await limit.inputValue(), "20");

    // Staying in the field exercises the debounced change. Enter commits the expansion.
    await limit.fill("3"); await waitCount(3);
    await limit.fill("12"); await limit.press("Enter"); await waitCount(12);
    await limit.fill("2"); await limit.blur(); await waitCount(2);
    assert.match(await cards.first().innerText(), /合成机 206/);

    for (const [value, useEnter] of [["", false], ["1.5", true], ["0", false], ["201", true]]) {
      await limit.fill(value);
      if (useEnter) await limit.press("Enter"); else await limit.blur();
      assert.equal(await limit.inputValue(), "2", "invalid input " + JSON.stringify(value));
      assert.equal(await cards.count(), 2);
    }

    await page.reload(); await waitCount(2);
    assert.equal(await limit.inputValue(), "2");

    // Exercise both valid bounds against the same latest 200 events from the API.
    for (const n of [1, 200, 2]) {
      await limit.fill(String(n)); await limit.press("Enter"); await waitCount(n);
    }

    await page.locator("#query").fill("走廊里的人");
    await page.locator("#searchSubmit").click();
    await waitCount(7);
    assert.ok(await limitControl.isHidden());
    assert.match(await cards.first().innerText(), /合成机 7\b/);
    await page.locator("#clearSearch").click(); await waitCount(2);
    assert.ok(await limitControl.isVisible());

    await page.locator('[data-mode="image"]').click();
    const jpeg = await page.evaluate(() => document.createElement("canvas").toDataURL("image/jpeg").split(",")[1]);
    await page.locator("#reference").setInputFiles({name: "reference.jpg", mimeType: "image/jpeg", buffer: Buffer.from(jpeg, "base64")});
    await page.locator("#searchSubmit").click(); await waitCount(9);
    assert.ok(await limitControl.isHidden());
    await page.locator("#clearSearch").click(); await waitCount(2);

    await page.locator('a[data-page="cameras"]').click();
    await page.locator('a[data-page="search"]').click();
    assert.equal(await limit.inputValue(), "2");
    await page.reload(); await waitCount(2);
    assert.equal(await limit.inputValue(), "2");
    assert.deepEqual(searches, ["/api/search", "/api/upload-image"]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
