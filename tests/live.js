"use strict";

const assert = require("node:assert/strict");
const LiveSession = require("../web/live.js");

async function test() {
  const cues = [];
  const failures = [];
  let running = 0;
  let peak = 0;
  let count = 0;
  global.fetch = async (path, { headers, body }) => {
    assert.equal(path, "/transcribe");
    assert.equal(headers["X-Speakers"], "off");
    assert.equal(headers["X-Language"], "auto");
    assert.equal(headers["X-Style"], "clean");
    assert(body instanceof Float32Array);
    assert(body.length <= 192000);
    const index = ++count;
    peak = Math.max(peak, ++running);
    await new Promise((resolve) => setImmediate(resolve));
    running--;
    return { ok: index !== 3, json: async () => ({ text: " 発話" + index }) };
  };
  const session = new LiveSession("auto", "clean", (cue) => cues.push(cue), (ms) => failures.push(ms));
  function feed(n, value) {
    const frame = new Float32Array(320).fill(value);
    for (let i = 0; i < n; ++i) session.push(frame);
  }
  feed(200, 0.001);
  feed(30, 0.1);
  feed(40, 0);
  feed(600, 0.1);
  feed(30, 0.1);
  feed(40, 0);
  feed(5, 0.1);
  await session.flush();
  assert.equal(count, 4);
  assert.equal(peak, 1);
  assert.deepEqual(cues.map((cue) => cue.text), ["発話1", "発話2", "発話4"]);
  assert.deepEqual(cues.map((cue) => cue.start_ms), [3840, 5400, 18800]);
  assert.deepEqual(failures, [17400]);
  assert.equal(cues.at(-1).end_ms, 18900);
}
test().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
