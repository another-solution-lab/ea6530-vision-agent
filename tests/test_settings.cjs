// Exercise the real workbench assets and navigation against isolated settings responses.
const {after, before, test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const {chromium} = require("playwright");

const site = "http://settings.test";
const web = path.resolve(__dirname, "../web");
let browser;
before(async () => { browser = await chromium.launch({channel: "chrome", headless: true}); });
after(async () => { await browser?.close(); });

async function openWorkbench(t, viewport = {width: 1360, height: 810}) {
  const page = await browser.newPage({viewport});
  t.after(() => page.close());
  const board = {reads: 0, writes: [], available: true, failRead: false, rejectWrite: false,
    directoryRequests: [], directoryResponse: null, free: 3.5 * 2**30, total: 8 * 2**30, storageError: "", mediaPath: "/mnt/board/media", holdWrite: null};
  const data = () => ({
    release: {version: "Tops Agent 2026-11-26", producer: "Tops Agent Team"},
    storage: {media_path: board.mediaPath, available_bytes: board.free,
      total_bytes: board.total, available: board.available,
      error: board.storageError},
  });
  const errors = [];
  page.on("pageerror", err => errors.push(err.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.route(site + "/**", async route => {
    const {pathname} = new URL(route.request().url());
    if (pathname === "/api/settings/directories") {
      const body = route.request().postDataJSON();
      assert.equal(route.request().method(), "POST");
      assert.equal(route.request().headers()["x-demo"], "1");
      board.directoryRequests.push(body);
      return route.fulfill(await board.directoryResponse(body));
    }
    if (pathname === "/api/settings") {
      if (route.request().method() === "POST") {
        const payload = route.request().postDataJSON();
        board.writes.push(payload);
        if (board.holdWrite) await board.holdWrite;
        if (board.rejectWrite) return route.fulfill({status: 400, json: {error: "目录不可写"}});
        board.mediaPath = payload.media_path;
      } else {
        board.reads++;
        if (board.failRead) return route.fulfill({status: 503, json: {error: "设备无响应"}});
      }
      return route.fulfill({json: data()});
    }
    if (pathname.startsWith("/api/")) return route.fulfill({json: {
      cameras: [], events: [], tasks: [], latest_alert_id: 0, items: [],
    }});
    const name = pathname === "/" ? "index.html" : pathname.slice(1);
    const contentType = {".js": "application/javascript", ".css": "text/css",
      ".html": "text/html; charset=utf-8"}[path.extname(name)];
    return contentType ? route.fulfill({contentType, body: await fs.readFile(path.join(web, name))})
      : route.fulfill({status: 404});
  });
  await page.goto(site + "/");
  await page.locator("#cameras").waitFor();
  return {page, board};
}

test("navigation, live storage data, independent draft and safe retry", async t => {
  const {page, board} = await openWorkbench(t);
  assert.equal(board.reads, 0);
  await page.getByRole("link", {name: "设置", exact: true}).click();
  await page.getByText("Tops Agent 2026-11-26", {exact: true}).waitFor();
  assert.equal(await page.locator("#releaseProducer").innerText(), "Tops Agent Team");
  await page.getByText("制作人", {exact:true}).waitFor();
  await page.getByRole("heading", {name:"事件与告警存储"}).waitFor();
  assert.deepEqual(await page.locator("#settings .settings-layout h2").allTextContents(), ["事件与告警存储","版本信息"]);
  assert.equal(await page.locator("#storageFree").innerText(), "3.5 GiB");
  assert.equal(await page.locator("#storageTotal").innerText(), "共 8 GiB");
  const input = page.getByLabel("媒体保存路径");
  const save = page.getByRole("button", {name: "保存路径", exact: true});
  assert.equal(await input.inputValue(), board.mediaPath);
  assert.ok(await save.isDisabled());
  await input.fill("relative");
  await save.click();
  await page.getByText("请输入以 / 开头的板端绝对路径。").waitFor();
  assert.equal(board.writes.length, 0);
  await input.fill("/mnt/new/活动");
  board.free = 1024**2 / 2;
  await page.getByRole("button", {name: "刷新容量"}).click();
  await page.getByText("512 KiB", {exact: true}).waitFor();
  assert.equal(await input.inputValue(), "/mnt/new/活动");
  assert.equal(await page.locator("#currentMediaPath").innerText(), "/mnt/board/media");

  board.rejectWrite = true;
  let release;
  board.holdWrite = new Promise(resolve => { release = resolve; });
  await save.click();
  await page.getByRole("button", {name:"正在保存…"}).waitFor();
  assert.equal(await input.getAttribute("readonly"), "");
  release();
  await page.getByText(/保存失败.*目录不可写/).waitFor();
  assert.equal(await input.inputValue(), "/mnt/new/活动");
  board.holdWrite = null;
  board.rejectWrite = false;
  await save.click();
  await page.getByText("媒体保存路径已更新。").waitFor();
  assert.ok(await save.isDisabled());
  assert.equal(await page.locator("#currentMediaPath").innerText(), "/mnt/new/活动");
  assert.deepEqual(board.writes, [{media_path:"/mnt/new/活动"}, {media_path:"/mnt/new/活动"}]);
});

test("capacity polling only while settings are visible; unknown capacity and narrow view", async t => {
  const {page, board} = await openWorkbench(t, {width:320, height:720});
  board.available = false;
  board.free = null;
  board.total = null;
  board.storageError = "媒体目录所在分区未挂载";
  await page.clock.install();
  await page.getByRole("link", {name:"设置", exact:true}).click();
  await page.getByText("暂不可用", {exact:true}).waitFor();
  assert.equal(await page.locator("#settingsLoadMessage").innerText(), "媒体目录所在分区未挂载");
  const fits = await page.evaluate(() => {
    const selectors = ["nav a:last-child", "#currentMediaPath", "#mediaPath", "#saveMediaPath", "#releaseProducer"];
    return document.documentElement.scrollWidth === innerWidth && selectors.every(s => {
      const r = document.querySelector(s).getBoundingClientRect();
      return r.left >= 0 && r.right <= innerWidth;
    });
  });
  assert.ok(fits, "the narrow screen fits navigation, both panels and controls");
  await page.locator("#mediaPath").fill("/mnt/typed");
  board.free = 128 * 2**20;
  board.total = 8 * 2**30;
  board.storageError = "媒体目录所在分区只读";
  await page.getByRole("button", {name:"刷新容量"}).click();
  await page.getByText("128 MiB", {exact:true}).waitFor();
  assert.equal(await page.locator("#storageTotal").innerText(), "共 8 GiB");
  assert.equal(await page.locator("#settingsLoadMessage").innerText(), board.storageError);
  board.available = true;
  board.storageError = "";
  board.free = 0;
  await page.clock.fastForward(31000);
  await page.getByText("0 B", {exact:true}).waitFor();
  assert.equal(await page.locator("#settingsLoadMessage").textContent(), "");
  assert.equal(await page.locator("#mediaPath").inputValue(), "/mnt/typed");
  const afterPoll = board.reads;
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {value:true, configurable:true});
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await page.clock.fastForward(62000);
  assert.equal(board.reads, afterPoll);
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith("/api/settings")),
    page.evaluate(() => {
      delete document.hidden;
      document.dispatchEvent(new Event("visibilitychange"));
    }),
  ]);
  await page.getByRole("link", {name:"日志", exact:true}).click();
  await page.locator("#logs").waitFor();
  const afterLeaving = board.reads;
  await page.clock.fastForward(62000);
  assert.equal(board.reads, afterLeaving);
  board.failRead = true;
  await page.getByRole("link", {name:"设置", exact:true}).click();
  await page.getByText(/读取设置失败.*设备无响应/).waitFor();
  assert.equal(await page.locator("#mediaPath").inputValue(), "/mnt/typed");
});

function folder(path, names, next_after = null, selectable = true, serial = "v1") {
  return {json: {path, parent: path === "/" ? null : path.slice(0, path.lastIndexOf("/")) || "/",
    selectable, selection_id: selectable ? serial + ":" + path : null, next_after,
    directories: names.map(name => ({name, path: (path === "/" ? "" : path) + "/" + name}))}};
}

test("folder picker recovers missing roots, paginates, retries, and only saves after confirmation", async t => {
  const {page, board} = await openWorkbench(t, {width:320, height:710});
  board.mediaPath = "/missing/media";
  let failMore = true;
  board.directoryResponse = ({path, after}) => {
    if (path === "/") return folder("/", ["mnt"], null, false);
    if (path === "/mnt" && !after) return folder(path, ["sd-a"], "opaque:next", false);
    if (path === "/mnt" && after === "opaque:next") {
      if (failMore) { failMore = false; return {status:503, json:{error:"连接暂时中断"}}; }
      return folder(path, ["sd-b"], null, false);
    }
    if (path === "/mnt/sd-b") return folder(path, ["告警图片"]);
    if (path === "/mnt/sd-b/告警图片") return folder(path, []);
    return {status:400, json:{error:"所选目录不存在"}};
  };
  await page.getByRole("link", {name:"设置", exact:true}).click();
  await page.locator("#currentMediaPath").getByText("/missing/media").waitFor();
  await page.getByRole("button", {name:"选择路径"}).click();
  const dialog = page.getByRole("dialog", {name:"选择板端文件夹"});
  await dialog.getByText(/所选目录不存在/).waitFor();
  assert.ok(await dialog.getByRole("button", {name:"选择当前目录"}).isDisabled());
  await dialog.getByRole("button", {name:"根目录 /", exact:true}).click();
  await dialog.getByText("此位置不可选作媒体目录。").waitFor();
  assert.ok(await page.locator("#directoryUp").isDisabled());
  await dialog.getByRole("button", {name:"打开 mnt", exact:true}).click();
  await dialog.getByRole("button", {name:"加载更多文件夹"}).click();
  await dialog.getByText(/连接暂时中断/).waitFor();
  await dialog.getByRole("button", {name:"重试"}).click();
  await dialog.getByRole("button", {name:"打开 sd-b", exact:true}).waitFor();
  assert.ok(await dialog.getByRole("button", {name:"打开 sd-a", exact:true}).isVisible());
  assert.deepEqual(board.directoryRequests.filter(r => r.after), [
    {path:"/mnt", after:"opaque:next"}, {path:"/mnt", after:"opaque:next"},
  ]);
  await dialog.getByRole("button", {name:"打开 sd-b", exact:true}).click();
  await dialog.getByRole("button", {name:"打开 告警图片", exact:true}).click();
  await dialog.getByText("此目录没有子目录。").waitFor();
  await dialog.getByRole("button", {name:"上一级", exact:true}).click();
  await dialog.getByRole("button", {name:"打开 告警图片", exact:true}).waitFor();
  const bounds = await dialog.boundingBox();
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 320);
  await dialog.getByRole("button", {name:"选择当前目录"}).click();
  const input = page.locator("#mediaPath");
  assert.equal(await input.inputValue(), "/mnt/sd-b");
  assert.equal(await page.locator("#currentMediaPath").innerText(), "/missing/media");
  assert.equal(board.writes.length, 0);
  await page.getByRole("button", {name:"刷新容量"}).click();
  await page.getByRole("button", {name:"选择路径"}).click();
  await dialog.getByRole("button", {name:"打开 告警图片", exact:true}).waitFor();
  await dialog.getByRole("button", {name:"当前保存位置", exact:true}).click();
  await dialog.getByText(/所选目录不存在/).waitFor();
  await page.keyboard.press("Escape");
  await dialog.waitFor({state:"hidden"});
  assert.equal(await input.inputValue(), "/mnt/sd-b");
  assert.equal(board.writes.length, 0);
  await page.getByRole("button", {name:"保存路径", exact:true}).click();
  await page.getByText("媒体保存路径已更新。").waitFor();
  assert.deepEqual(board.writes, [{media_path:"/mnt/sd-b", selection_id:"v1:/mnt/sd-b"}]);
});

test("cancel preserves the draft and a manual path edit discards a selected filesystem identity", async t => {
  const {page, board} = await openWorkbench(t);
  board.directoryResponse = ({path}) => path === "/" ? folder("/", ["mnt"], null, false) : folder(path, []);
  await page.getByRole("link", {name:"设置", exact:true}).click();
  await page.getByText("Tops Agent Team").waitFor();
  const input = page.locator("#mediaPath");
  await input.fill("/mnt/草稿");
  const open = page.getByRole("button", {name:"选择路径", exact:true});
  const dialog = page.locator("#directoryDialog");
  await open.click();
  await dialog.getByRole("button", {name:"挂载目录 /mnt", exact:true}).click();
  await dialog.getByText("/mnt", {exact:true}).waitFor();
  await dialog.getByRole("button", {name:"当前保存位置"}).click();
  await dialog.getByText(board.mediaPath, {exact:true}).waitFor();
  await dialog.getByRole("button", {name:"取消", exact:true}).click();
  assert.equal(await input.inputValue(), "/mnt/草稿");
  assert.equal(board.writes.length, 0);
  await open.click();
  await dialog.getByRole("button", {name:"选择当前目录"}).click();
  await input.fill("/mnt/手工输入");
  await page.getByRole("button", {name:"保存路径", exact:true}).click();
  await page.getByText("媒体保存路径已更新。").waitFor();
  assert.deepEqual(board.writes, [{media_path:"/mnt/手工输入"}]);
});
