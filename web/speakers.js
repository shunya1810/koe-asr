// Keep the ASR text as the source of truth. Japanese word rows can omit
// punctuation and characters, so never rebuild a sentence from word labels.
const Transcript = (() => {
  function makeCues(result) {
    const parts = result.segments.length
      ? result.segments
      : [
          {
            text: result.text,
            start_ms: 0,
            end_ms: Math.round(result.audio_seconds * 1000),
          },
        ];
    const split = Array.isArray(result.speaker_turns);
    const turns = (result.speaker_turns || [])
      .slice()
      .sort((a, b) => a.start_ms - b.start_ms);
    const cues = [];
    let word = 0,
      first = 0;
    // Sweep the overlapping activity rows. Assign at most one transcript to
    // a word, even during cross-talk. Avoid inventing a speaker in long gaps.
    function who(from, to, previous) {
      if (!split) return null;
      while (first < turns.length && turns[first].end_ms < from - 350) first++;
      let best = 0,
        score = -351;
      for (
        let i = first;
        i < turns.length && turns[i].start_ms <= to + 350;
        i++
      ) {
        const t = turns[i];
        const amount = Math.min(t.end_ms, to) - Math.max(t.start_ms, from);
        if (amount > score || (amount === score && t.speaker === previous)) {
          score = amount;
          best = t.speaker;
        }
      }
      return best;
    }
    for (const part of parts) {
      if (!part.text || part.end_ms <= part.start_ms) continue;
      let offset = 0,
        cursor = 0,
        start = part.start_ms,
        speaker = null;
      function push(end, until) {
        const cue = {
          start_ms: start,
          end_ms: end,
          text: part.text.slice(offset, until),
        };
        if (split) cue.speaker = speaker;
        cues.push(cue);
        start = end;
        offset = until;
      }
      while (
        word < result.words.length &&
        result.words[word].start_ms < part.start_ms
      )
        word++;
      while (
        word < result.words.length &&
        result.words[word].start_ms < part.end_ms
      ) {
        const w = result.words[word++];
        if (
          !w.text ||
          w.start_ms < start ||
          w.end_ms < w.start_ms ||
          w.end_ms > part.end_ms
        )
          continue;
        const match = part.text.indexOf(w.text, cursor);
        if (match < 0) continue;
        const next = who(w.start_ms, w.end_ms, speaker);
        const gap = part.text.slice(cursor, match);
        // A segment can start in several seconds of silence. Do not count
        // that silence toward the six-second reading limit on its first word.
        if (
          cursor === 0 &&
          w.start_ms - start >= 1000 &&
          w.start_ms < part.end_ms
        )
          start = w.start_ms;
        const elapsed = w.start_ms - start;
        const change = next && speaker && speaker !== next;
        const boundary =
          part.end_ms - part.start_ms > 6000 &&
          part.end_ms - w.start_ms >= 750 &&
          (elapsed >= 6000 || (/[。、！？!?]/.test(gap) && elapsed >= 1500));
        if (
          cursor > offset &&
          match > offset &&
          elapsed > 0 &&
          (change || boundary)
        ) {
          push(w.start_ms, match);
          speaker = next;
        }
        if (speaker === null || speaker === 0) speaker = next;
        cursor = match + w.text.length;
      }
      if (split && speaker === null) speaker = who(start, part.end_ms, 0);
      if (offset < part.text.length) push(part.end_ms, part.text.length);
    }
    if (split) {
      // Sortformer sometimes skips a channel. Present A, B, C, D by the
      // first utterance assigned to each distinct channel in this recording.
      const ids = new Map();
      for (const cue of cues) {
        if (!cue.speaker) continue;
        if (!ids.has(cue.speaker)) ids.set(cue.speaker, ids.size + 1);
        cue.speaker = ids.get(cue.speaker);
      }
    }
    return cues;
  }

  const defaults = ["未判定", "話者A", "話者B", "話者C", "話者D"];

  function label(task, id) {
    return task.names?.[id]?.trim() || defaults[id] || defaults[0];
  }

  function text(task) {
    if (!task.names) return task.cues.map((c) => c.text).join("");
    const lines = [];
    let last;
    for (const cue of task.cues) {
      if (!cue.text.trim()) continue;
      if (cue.speaker !== last) {
        lines.push(label(task, cue.speaker) + "：" + cue.text.trimStart());
        last = cue.speaker;
      } else {
        const n = lines.length - 1;
        const space =
          /[a-z0-9]$/i.test(lines[n]) && /^[a-z0-9]/i.test(cue.text) ? " " : "";
        lines[n] += space + cue.text;
      }
    }
    return lines.join("\n");
  }

  function segments(task) {
    return task.cues.map((c) =>
      task.names ? { ...c, speaker_name: label(task, c.speaker) } : c,
    );
  }
  return { makeCues, defaults, label, text, segments };
})();
if (typeof module !== "undefined") module.exports = Transcript;
