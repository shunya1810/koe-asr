// The context resamples the microphone to 16 kHz before the mono mix.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(320);
    this.used = 0;
    this.paused = false;
    this.port.onmessage = ({ data }) => {
      this.paused = data !== "resume";
      if (this.used) this.port.postMessage(this.frame.slice(0, this.used));
      this.used = 0;
      this.port.postMessage(data);
    };
  }
  process([channels]) {
    if (!this.paused && channels.length) {
      for (let i = 0; i < channels[0].length; i++) {
        let sum = 0;
        for (const channel of channels) sum += channel[i];
        this.frame[this.used++] = Math.max(-1, Math.min(1, sum / channels.length));
        if (this.used === this.frame.length) {
          this.port.postMessage(this.frame);
          this.used = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
