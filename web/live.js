"use strict";

class LiveSession {
  constructor(lang, style, append, report) {
    this.headers = {
      "Content-Type": "application/octet-stream",
      "X-Language": lang,
      "X-Style": style,
      "X-Speakers": "off",
    };
    this.append = append;
    this.report = report;
    this.pending = Promise.resolve();
    this.offset = 0;
    this.floor = 0.002;
    this.buffer = new Float32Array(12 * 16000);
    this.reset();
  }

  reset() {
    this.used = this.speech = this.silence = 0;
  }

  // One frame is 20 ms. Keep 160 ms of leading context for quiet consonants.
  push(frame) {
    // A pause can deliver a partial frame and break the usual 320-sample alignment.
    if (this.used + frame.length > this.buffer.length) {
      const available = this.buffer.length - this.used;
      this.push(frame.subarray(0, available));
      return this.push(frame.subarray(available));
    }
    let power = 0;
    for (const x of frame) power += x * x;
    const rms = Math.sqrt(power / frame.length);
    if (rms > Math.max(0.008, this.floor * 3)) {
      this.speech += frame.length;
      this.silence = 0;
    } else {
      this.floor += 0.03 * (rms - this.floor);
      this.silence += frame.length;
      if (!this.speech && this.used >= 2560) {
        this.buffer.copyWithin(0, this.used - 2240, this.used);
        this.used = 2240;
      }
    }
    this.buffer.set(frame, this.used);
    this.used += frame.length;
    this.offset += frame.length;
    if (this.used === this.buffer.length || (this.speech && this.silence >= 12800)) {
      if (this.speech >= 9600) this.flush();
      else this.reset();
    }
    return rms;
  }

  flush() {
    if (this.speech) {
      const start_ms = (this.offset - this.used) / 16;
      const end_ms = this.offset / 16;
      const body = this.buffer.slice(0, Math.max(320, this.used));
      if (this.used < 320) body.fill(0, this.used);
      this.pending = this.pending.then(async () => {
        const res = await fetch("/transcribe", {
          method: "POST", headers: this.headers, body,
        });
        if (!res.ok) throw Error(String(res.status));
        const result = await res.json();
        if (result.complete === false) throw Error("incomplete");
        const text = result.text.trim();
        if (text) this.append({ start_ms, end_ms, text }, result.timings?.run_ms || 0);
      }).catch(() => this.report(start_ms));
    }
    this.reset();
    return this.pending;
  }
}
if (typeof module !== "undefined") module.exports = LiveSession;
