const { chromium } = require("playwright");
const assert = require("node:assert/strict");
async function check() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const p = await browser.newPage({ reducedMotion: "reduce" });
    const errors = [];
    p.on("pageerror", (err) => errors.push(err.message));
    p.on("request", (r) => {
      if (r.method() === "POST" || r.url().includes("/api/"))
        errors.push(r.url());
    });
    await p.goto(process.env.DEMO_URL || "http://127.0.0.1:8812/");
    await p.waitForSelector("#library li button", { state: "attached" });
    assert.equal(await p.locator("#library li button:enabled").count(), 50);
    for (const [sample, expected] of [
      ["dog", "dog"],
      ["cough", "coughing"],
      ["rain", "rain"],
      ["bells", "church bells"],
    ]) {
      await p.click("[data-sample=" + sample + "]");
      await p.click("#analyze-button");
      await p.waitForSelector("#result-content");
      const label = await p.innerText("#result-label");
      console.log(sample, label, await p.innerText("#confidence"));
      assert.equal(label.toLowerCase(), expected);
      await p.click("#clear-button");
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
check().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
