// Run with playwright-core and a locally installed Chrome or Edge.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs/promises");

const root = path.resolve(__dirname, "../docs");
const origin = "https://yunhe12x.github.io/post-training-101/";

async function testRLPD(page) {
  const lab = path.resolve(root, "../labs/rlpd");
  const parts = page.locator("#rlpd [data-part]");
  const symbols = page.locator("#rl-symbols button");
  const lines = page.locator("#rl-code .rl-line");
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {value:{writeText:async value => { window.copied = value; }}});
  });
  for (const [width,lang] of [[1366,"zh"], [820,"en"], [390,"zh"], [320,"en"]]) {
    await page.setViewportSize({width, height:900});
    await page.goto(origin + "?lang=" + lang + "#rlpd");
    await page.evaluate(() => document.fonts.ready);
    const nearNav = () => page.evaluate(() => {
      const top = document.querySelector("#rlpd").getBoundingClientRect().top;
      return Math.abs(top - document.querySelector("#nav").getBoundingClientRect().bottom) < 18;
    });
    assert.ok(await nearNav(), "RLPD deep link must clear the navigation");
    assert.equal(await page.locator("#rl-reading").textContent(), "y = 0.6294");
    await page.locator('[data-setlang="' + (lang === "zh" ? "en" : "zh") + '"]').click();
    assert.ok(await nearNav(), "Language change must preserve RLPD position");
    await page.locator('[data-setlang="' + lang + '"]').click();
    assert.equal(await parts.count(), 6);
    const shown = new Set();
    for (const part of await parts.all()) {
      await part.click();
      for (const button of await symbols.all()) {
        await button.click();
        const href = await page.locator("#rl-file").getAttribute("href");
        const [, file, from, to] = href.match(/labs\/rlpd\/(rlpd\/\w+\.py)#L(\d+)-L(\d+)$/);
        const original = (await fs.readFile(path.join(lab, file), "utf8")).split(/\r?\n/).slice(+from - 1, +to);
        assert.deepEqual(await lines.allTextContents(), original);
        assert.ok(await page.locator("#rl-code .marked").count() > 0);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        shown.add(href);
        if (width === 1366) {
          await page.locator("#rl-copy").click();
          assert.equal(await page.evaluate(() => window.copied), original.join("\n"));
        }
      }
    }
    assert.equal(shown.size, 12);
    await page.locator("#rl-expand").click();
    assert.equal(await page.locator("#rl-expand").getAttribute("aria-expanded"), "true");
    assert.ok(await page.locator("#rlpd pre").evaluate(el => el.scrollHeight <= el.clientHeight + 1));
    await page.locator("#rl-expand").click();
    await page.locator('[data-part="target"]').click();
    const trace = JSON.parse(await fs.readFile(path.join(lab, "examples/hil.json"), "utf8")).trace;
    for (const [i, step] of trace.steps.slice(-3).entries()) {
      await page.locator("#rl-steps button").nth(i).click();
      assert.equal(await page.locator("#rl-reading").textContent(), "y = " + step.target.toFixed(4));
    }
    for (const button of await page.locator("[data-run]").all()) {
      await button.click();
      const name = await button.getAttribute("data-run");
      const data = JSON.parse(await fs.readFile(path.join(lab, "examples", name + ".json"), "utf8"));
      assert.ok((await page.locator("#rl-report").getAttribute("href")).endsWith("/examples/" + name + ".json"));
      for (const key of ["frozen", "fixed", "actor"]) {
        for (const [i, side] of ["left", "right"].entries()) {
          const strip = page.locator(".rl-cases." + key).nth(i);
          assert.equal(await strip.locator("i").count(), 16);
          assert.equal(await strip.locator(".hit").count(), data.evaluation.by_side[side].successes[key]);
        }
      }
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await page.locator(".rl-download").getAttribute("href"), "assets/rlpd-lab.zip");
    console.log("OK",width,lang,"rlpd");
  }
}

async function test() {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || "msedge" });
  try {
    const page = await browser.newPage({ reducedMotion: "reduce" });
    const errors = [];
    page.setDefaultTimeout(6000);
    page.on("pageerror", err => errors.push(err.message));
    // Serve the checked-out site under its real subpath without a network
    // connection. Media playback and external font delivery are out of scope.
    await page.route("**/*", route => {
      const url = route.request().url();
      if (!url.startsWith(origin) || route.request().resourceType() === "media") return route.abort();
      const name = new URL(url).pathname.slice(new URL(origin).pathname.length);
      const file = path.resolve(root, name || "index.html");
      assert.ok(file.startsWith(root + path.sep));
      return route.fulfill({ path: file });
    });

    for (const [width, lang, initial] of [[1366,"zh","robotics"], [768,"en","fleet"], [390,"zh","loop"], [320,"en","anatomy"], [320,"zh","sft-loss"], [1200,"en","rollout"], [390,"zh","multimodal"], [1280,"en","episode"], [375,"en","vla"], [1440,"zh","equation"]]) {
      await page.goto("about:blank");
      await page.setViewportSize({ width, height: 820 });
      await page.goto(origin + "?lang=" + lang + "#" + initial);
      await page.evaluate(() => document.fonts.ready);
      const state = await page.evaluate(() => ({
        lang: document.documentElement.dataset.lang,
        scrollWidth: document.documentElement.scrollWidth,
        position: document.querySelector(location.hash).getBoundingClientRect().top,
        nav: document.querySelector("#nav").getBoundingClientRect().bottom,
        missing: Array.from(document.querySelectorAll('a[href^="#"]')).filter(a => !document.querySelector(a.hash)).map(a => a.hash),
        duplicateIDs: Array.from(document.querySelectorAll("[id]")).filter(el => document.getElementById(el.id) !== el).map(el => el.id),
        chapters: document.querySelectorAll(".chap").length,
        math: document.querySelectorAll(".katex").length
      }));
      assert.equal(state.lang, lang);
      assert.ok(state.scrollWidth <= width, JSON.stringify(state));
      assert.ok(state.position >= state.nav - 1 && state.position <= state.nav + 20, JSON.stringify(state));
      assert.deepEqual(state.missing, []);
      assert.deepEqual(state.duplicateIDs, []);
      assert.equal(state.chapters, 24);
      assert.ok(state.math > 5);
      assert.equal(await page.locator("#vla a").getAttribute("href"), "https://yunhe12x.github.io/systems/inference/vla.html");
      assert.match(await page.locator("#vla").innerText(), /3×.*native.*torch\.compile|未开启.*torch\.compile.*原生推理.*3×/);
      if (initial === "sft-loss" || initial === "rollout" || initial === "vla") {
        await page.locator('[data-setlang="' + (lang === "en" ? "zh" : "en") + '"]').click();
        const top = await page.locator(":target").evaluate(el => el.getBoundingClientRect().top);
        assert.ok(Math.abs(top - state.position) < 2, "Switching languages should keep the active note in view");
        await page.locator('[data-setlang="' + lang + '"]').click();
      }
      for (const [index, destination] of ["#sft-loss", "#rollout", "#episode"].entries()) {
        await page.locator("#objective-choices button").nth(index).click();
        assert.equal(await page.locator("#data-path li").count(), 5);
        assert.equal(await page.locator("#objective-more").getAttribute("href"), destination);
      }
      await page.locator('.note-links a[href="#sft-loss"]').click();
      const targets = page.locator("#mask-rows td:last-child");
      assert.deepEqual(await targets.allTextContents(), ["×","×","4","EOS","×","—"]);
      await page.locator("#mask-choices button").nth(1).click();
      assert.deepEqual(await targets.allTextContents(), ["2+2?","A","4","EOS","×","—"]);
      await page.locator("#mask-choices button").nth(2).click();
      assert.deepEqual(await targets.allTextContents(), ["×","4","EOS","×","×","—"]);
      await page.locator('#sft-loss a[href="#rollout"]').click();
      assert.equal(await page.locator("#sft-loss").isVisible(), false);
      for (const [i, count] of [1,4,5,6].entries()) {
        await page.locator("#lag-choices button").nth(i).click();
        assert.equal(await page.locator("#lag-rows .kept").count(), count);
        assert.ok((await page.locator("#group-result").textContent()).includes(["0/2", "1/2", "1/2", "2/2"][i]));
        if (i === 2) assert.match(await page.locator("#group-result").textContent(), /\[0, 0\]/);
        if (i === 3) assert.match(await page.locator("#group-result").textContent(), /⅔/);
        if (i === 1) assert.match(await page.locator("#lag-result").textContent(), /1408\/4992.*3\/6.*1\/4/);
      }
      await page.locator('#rollout a[href="#episode"]').click();
      assert.equal(await page.locator("#rollout").isVisible(), false);
      assert.equal(await page.locator("#vision-target").textContent(), lang === "zh" ? "会" : "Yes");
      await page.locator("#scene-choices button").nth(1).click();
      assert.match(await page.locator("#scene-control").innerText(), /1\/2.*0\/1/);
      assert.equal(await page.locator("#vision-target").textContent(), lang === "zh" ? "不会" : "No");
      await page.locator("#vision-choices button").nth(1).click();
      assert.match(await page.locator("#vision-pair:visible").textContent(), /No.*Yes|不会.*会/);
      await page.locator("#vision-choices button").nth(2).click();
      assert.match(await page.locator("#vision-check:visible").textContent(), /52 > 33/);
      await page.locator("#scene-choices button").first().click();
      assert.match(await page.locator("#vision-check").textContent(), /0 ≤ 33/);
      const cases = new Set();
      for (const button of await page.locator("#correction-choices button").all()) {
        await button.click();
        cases.add(await page.locator("#correction-title").textContent());
        assert.ok(await page.locator("#correction-question").textContent());
        assert.ok(await page.locator("#correction-check").textContent());
      }
      assert.equal(cases.size, 4);
      for (const demo of ["multimodal", "robotics"]) {
        const derivation = page.locator("#" + demo + " .example-math");
        await derivation.locator("summary").click();
        assert.equal(await derivation.locator(".katex:visible").count(), 2);
        assert.equal(await derivation.locator(".katex-error").count(), 0);
      }
      assert.equal(await page.locator('a[href*="training-101.html#multimodal"], a[href*="training-101.html#embodied"]').count(), 2);
      const version = page.locator("#version-choices button");
      await version.nth(1).click();
      assert.equal(await page.locator("#loaded-version").textContent(), "v1");
      await page.locator('[data-setlang="' + (lang === "en" ? "zh" : "en") + '"]').click();
      assert.equal(await page.locator("#loaded-version").textContent(), "v1");
      assert.equal(await page.locator("#version-status").isVisible(), true);
      await version.nth(0).click();
      assert.equal(await page.locator("#loaded-version").textContent(), "v0");
      for (const [i, row] of [["39.1 s","12.5 s","6.5 s"], ["43.0 s","12.1 s","4.4 s"], ["58.5 s","22.5 s","26.9 s"]].entries()) {
        await page.locator("#fleet-choices button").nth(i).click();
        assert.deepEqual(await page.locator("#fleet-bars b").allTextContents(), row);
      }
      assert.match(await page.locator("#fleet-result").textContent(), /4\.4/);
      await page.locator("#fleet .protocol summary").click();
      await page.locator("#fleet .protocol p").first().waitFor({ state: "visible" });
      const thresholds = page.locator("#pass-choices button");
      const gap = page.locator("#pass-gap");
      const hitColumns = () => page.locator("#pass-table td.first-pass").evaluateAll(cells => cells.map(cell => cell.cellIndex));
      assert.deepEqual(await hitColumns(), [2, 3]);
      assert.match(await gap.innerText(), /2\.55 s/);
      assert.equal(await page.locator("#pass-sum").innerText(), "−1.50 + 4.05 = 2.55 s");
      assert.equal(await gap.getAttribute("data-outcome"), "later");
      await thresholds.nth(0).click();
      assert.deepEqual(await hitColumns(), [2, 2]);
      assert.match(await gap.innerText(), /1\.50 s/);
      assert.equal(await gap.getAttribute("data-outcome"), "earlier");
      await thresholds.nth(2).click();
      assert.deepEqual(await hitColumns(), [2, 4]);
      assert.match(await gap.innerText(), /6\.60 s/);
      assert.match(await page.locator("#budget-gap").innerText(), /14\.50 s/);
      await thresholds.nth(1).click();
      await page.locator("#first-gap").fill("2.45");
      assert.equal(await gap.getAttribute("data-outcome"), "tie");
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      assert.match(await page.locator("#clock-result").textContent(), /40\.2 s.*12\.7 s.*4\.1 s/);
      assert.match(await page.locator("#clock-difference").textContent(), /8\.6/);
      await page.locator("#clock-choices button").nth(1).click();
      assert.match(await page.locator("#clock-result").textContent(), /62\.7 s.*36\.8 s.*18\.9 s/);
      assert.match(await page.locator("#clock-difference").textContent(), /17\.9.*24\.1.*14\.8/);
      assert.equal(await page.locator(".guide-index a").count(), 9);
      for (const [method, first, second] of [
        ["sft", /75%/, /50%/],
        ["dpo", /0\.378$/, /0\.622$/],
        ["ppo", /ψ = 0$/, /ψ = -1\.4$/],
        ["opd", /= 0\.693$/, /= -0\.693$/]
      ]) {
        await page.locator('[data-m="' + method + '"]').click();
        assert.equal(await page.locator("#method-card .katex-error").count(), 0);
        assert.match(await page.locator("#audit-result").textContent(), first);
        await page.locator("#method-audit button").last().click();
        assert.match(await page.locator("#audit-result").textContent(), second);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      }
      await page.locator('[data-setlang="' + lang + '"]').click();
      assert.match(await page.locator("#audit-result").textContent(), /= -0\.693$/);
      await page.locator("#st-t").evaluate(el => { el.value = 96; el.dispatchEvent(new Event("input")); });
      assert.match(await page.locator("#st-txt").textContent(), /28 (s|秒)/);
      const routes = new Set();
      await page.locator('[data-q1="no"]').click();
      assert.ok(await page.locator("[data-q2]").first().isDisabled());
      routes.add(await page.locator("#answer h3").innerText());
      await page.locator('[data-q1="yes"]').click();
      for (const choice of await page.locator("[data-q2]").all()) {
        await choice.click();
        routes.add(await page.locator("#answer h3").innerText());
      }
      assert.equal(routes.size, 3);
      const csv = decodeURIComponent((await page.locator("#fleet-csv").getAttribute("href")).split(",")[1]);
      assert.match(csv, /π0.5,3,0.75,58.5,22.5,26.9,4.2/);
      const links = await page.evaluate(() => Array.from(document.querySelectorAll('a[href], img[src], script[src], source[src], track[src]'), el => el.href || el.src));
      for (const link of links) {
        if (link.startsWith(origin) && !link.includes("#")) await fs.access(path.join(root, link.slice(origin.length)));
      }
      console.log("OK", width, lang, initial);
    }
    await page.goto("about:blank");
    await page.goto(origin + "?lang=zh#pi05");
    await page.locator("#pass-gap").waitFor({state:"visible"});
    assert.ok(await page.locator("#pi05").evaluate(el => el.open));
    await page.locator("#pass-choices button").first().click();
    await page.locator('[data-setlang="en"]').click();
    assert.match(await page.locator("#pass-gap").innerText(), /1\.50 s earlier/);
    await testRLPD(page);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
test().catch(error => { console.error(error); process.exitCode = 1; });
