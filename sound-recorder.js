// Sounds page of the Halaqa teacher dashboard (admins only).
//
// Record or upload yourself saying words with a short pause between each.
// The recording is split at the pauses into one clip per word, Whisper
// (running in this browser — nothing is sent anywhere) can check what each
// clip says, and saved clips are uploaded to the "word-audio" storage
// bucket and listed in the word_audio table. The app plays a recorded clip
// in preference to the one built into the app.
//
// Uses globals from teacher-dashboard.html: sb, esc, el, content,
// normWord, hasArabic, STANDARD_TOPICS, customWordsCache.

const WHISPER_LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';
const WHISPER_MODELS = {
  accurate: { id: 'Xenova/whisper-small', label: 'Accurate (about 250 MB to download the first time)' },
  quick: { id: 'Xenova/whisper-base', label: 'Quick (about 80 MB, less accurate for Arabic)' },
};
const CLIP_RATE = 22050;   // saved clips: mono WAV at this rate
const WHISPER_RATE = 16000;
const PAUSES = {
  short: { minSilence: 0.2, label: 'Short pauses' },
  normal: { minSilence: 0.35, label: 'Normal pauses (about half a second)' },
  long: { minSilence: 0.6, label: 'Long pauses (a second or more)' },
};

const snd = {
  audio: null,        // Float32Array, mono at CLIP_RATE
  clips: [],          // [{ start, end }] in samples at CLIP_RATE
  rows: [],           // one per clip: { clip, word, english, heard, skip }
  catalog: null,      // Map normKey -> { word, english, source }
  recorder: null,
  whisper: null,      // { key, pipe }
  ctx: null,
  playing: null,
  prefill: [],        // words passed in from the Reported words page
};

// ---------- Arabic matching ----------
// Looser than normWord: also unifies alef/yaa/taa marbuta and drops "ال"
// and punctuation, so Whisper's spelling can be compared with the card.
function looseKey(t) {
  return String(t || '')
    .replace(/[ً-ْٰـ]/g, '')
    .replace(/[أإآٱ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه').replace(/ؤ/g, 'و').replace(/ئ/g, 'ي')
    .replace(/[^ء-ي\s/]/g, ' ')
    .split(/\s+/).filter(Boolean)
    .map((w) => (w.length > 3 && w.startsWith('ال') ? w.slice(2) : w))
    .join(' ').trim();
}
function cardForms(word) {
  return String(word || '').split('/').map(looseKey).filter(Boolean);
}
function heardMatches(heard, word) {
  const h = looseKey(heard);
  if (!h || !word) return false;
  const hw = h.split(' ');
  return cardForms(word).some((f) => h === f || h.includes(f) || f.split(' ').every((p) => hw.includes(p)));
}

async function loadCatalog() {
  const map = new Map();
  try {
    const res = await fetch('flashcards.json', { cache: 'no-store' });
    (await res.json()).forEach((c) => {
      if (c.word && !map.has(normWord(c.word))) map.set(normWord(c.word), { word: c.word, english: c.english, source: 'app' });
    });
  } catch (e) {}
  const { data } = await sb.from('custom_words').select('word, english').eq('active', true);
  (data || []).forEach((c) => {
    if (c.word && !map.has(normWord(c.word))) map.set(normWord(c.word), { word: c.word, english: c.english, source: 'yours' });
  });
  snd.catalog = map;
}
const findCard = (text) => (snd.catalog && text ? snd.catalog.get(normWord(text)) || null : null);
// Whisper's text rarely matches a card exactly; find the card it most likely is.
function cardFromHeard(heard) {
  if (!snd.catalog || !heard) return null;
  const exact = findCard(heard);
  if (exact) return exact;
  const h = looseKey(heard);
  for (const c of snd.catalog.values()) if (cardForms(c.word).some((f) => f === h)) return c;
  return null;
}

// ---------- Audio helpers ----------
function audioCtx() {
  if (!snd.ctx) snd.ctx = new (window.AudioContext || window.webkitAudioContext)();
  return snd.ctx;
}
async function resample(buffer, rate) {
  const len = Math.ceil(buffer.duration * rate);
  const off = new OfflineAudioContext(1, len, rate);
  const src = off.createBufferSource();
  src.buffer = buffer; // multi-channel is mixed down to mono by the 1-channel context
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}
async function decodeToMono(arrayBuffer) {
  const buf = await audioCtx().decodeAudioData(arrayBuffer);
  return resample(buf, CLIP_RATE);
}

// Split at pauses: 20 ms frames, a frame is speech if it is well above the
// recording's background noise. Gaps shorter than minSilence are joined.
function findClips(x, rate, minSilence) {
  const f = Math.round(rate * 0.02);
  const n = Math.floor(x.length / f);
  const db = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i * f; j < (i + 1) * f; j++) s += x[j] * x[j];
    db[i] = 10 * Math.log10(s / f + 1e-10);
  }
  const sorted = Array.from(db).sort((a, b) => a - b);
  const floor = sorted[Math.floor(n * 0.1)] ?? -80;
  const peak = sorted[Math.floor(n * 0.98)] ?? -20;
  const thr = Math.max(floor + 0.3 * (peak - floor), floor + 8, -55);
  const runs = [];
  let start = null;
  for (let i = 0; i < n; i++) {
    if (db[i] > thr) { if (start === null) start = i; }
    else if (start !== null) { runs.push([start, i]); start = null; }
  }
  if (start !== null) runs.push([start, n]);
  const gap = Math.round(minSilence / 0.02);
  const merged = [];
  runs.forEach((r) => {
    const last = merged[merged.length - 1];
    if (last && r[0] - last[1] < gap) last[1] = r[1]; else merged.push([...r]);
  });
  const minLen = Math.round(0.15 / 0.02);
  const kept = merged.filter((r) => r[1] - r[0] >= minLen);
  const pad = Math.round(0.12 / 0.02);
  return kept.map((r, i) => {
    const prevEnd = i ? kept[i - 1][1] : 0;
    const nextStart = i < kept.length - 1 ? kept[i + 1][0] : n;
    const a = Math.max(r[0] - pad, Math.ceil((prevEnd + r[0]) / 2), 0);
    const b = Math.min(r[1] + pad, Math.floor((r[1] + nextStart) / 2), n);
    return { start: a * f, end: Math.min(b * f, x.length) };
  });
}

// The clip that gets saved: normalised to a steady level with short fades.
function clipSamples(clip) {
  const y = snd.audio.slice(clip.start, clip.end);
  let peak = 0;
  for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
  const gain = peak > 0.01 ? 0.89 / peak : 1;
  const fade = Math.min(Math.round(CLIP_RATE * 0.01), y.length >> 1);
  for (let i = 0; i < y.length; i++) {
    let g = gain;
    if (i < fade) g *= i / fade;
    if (i >= y.length - fade) g *= (y.length - 1 - i) / fade;
    y[i] *= g;
  }
  return y;
}
function wavBlob(samples, rate) {
  const b = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE');
  w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([b], { type: 'audio/wav' });
}
function stopPlaying() {
  if (snd.playing) { try { snd.playing.stop(); } catch (e) {} snd.playing = null; }
}
function playSamples(samples) {
  stopPlaying();
  const ctx = audioCtx();
  if (ctx.state === 'suspended') ctx.resume();
  const buf = ctx.createBuffer(1, samples.length, CLIP_RATE);
  buf.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf; src.connect(ctx.destination); src.start();
  snd.playing = src;
}
async function toWhisperRate(samples) {
  const ctx = audioCtx();
  const buf = ctx.createBuffer(1, samples.length, CLIP_RATE);
  buf.copyToChannel(samples, 0);
  return resample(buf, WHISPER_RATE);
}

// ---------- Page ----------
async function loadSoundsPage() {
  stopPlaying();
  content.innerHTML = '<p class="loading">Loading…</p>';
  const [, saved] = await Promise.all([
    snd.catalog ? null : loadCatalog(),
    sb.from('word_audio').select('word, audio_path, created_at').order('created_at', { ascending: false }),
  ]);
  const savedRows = saved.data || [];
  const prefill = snd.prefill.length ? snd.prefill.join('\n') : '';
  snd.prefill = [];
  content.innerHTML = `
    <div class="panel">
      <h3>Add sounds from a recording</h3>
      <p class="muted" style="margin:0 0 10px">Say each word clearly with a short pause between words, then split the recording into one clip per word.
      You can record here or upload a recording from your phone (WhatsApp voice notes work).
      For a card like <span class="ar" style="font-size:15px">أخت/أخوات</span>, say both forms and join the two clips. New sounds replace the app's built-in ones.</p>
      <div class="words-row">
        <button id="snd-record">● Record</button>
        <label class="snd-upload">Upload a recording<input id="snd-file" type="file" accept="audio/*,video/mp4,.m4a,.opus,.ogg,.mp3,.wav" hidden></label>
        <span id="snd-source" class="muted"></span>
      </div>
      <p style="font-weight:600; margin:16px 0 6px; font-size:14px">The words you say, in order <span class="muted" style="font-weight:400">(optional — leave empty to let Whisper work them out)</span></p>
      <textarea id="snd-list" style="min-height:110px" placeholder="أخت/أخوات&#10;مطار&#10;…">${esc(prefill)}</textarea>
      <p class="muted" style="margin:6px 0 0">Tip: in the app, Settings → Teaching → Words without sound → Share gives you a list to paste here.
        <a href="#" id="snd-reported" class="snd-link">Use words flagged “sound is wrong”</a></p>
      <div class="words-row">
        <select id="snd-pauses">${Object.entries(PAUSES).map(([k, p]) => `<option value="${k}"${k === 'normal' ? ' selected' : ''}>${p.label}</option>`).join('')}</select>
        <button id="snd-split" disabled>Split into words</button>
      </div>
      <div id="snd-results"></div>
    </div>
    <div class="panel">
      <h3>Recorded sounds (${savedRows.length})</h3>
      ${savedRows.length ? `<table>
        <tr><th>Word</th><th>Meaning</th><th>Added</th><th></th></tr>
        ${savedRows.map((r, i) => `<tr>
          <td class="ar">${esc(r.word)}</td><td>${esc((findCard(r.word) || {}).english || '')}</td>
          <td class="muted">${new Date(r.created_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}</td>
          <td style="text-align:right; white-space:nowrap"><button class="snd-play" data-saved="${i}" title="Play">▶</button>
            <button class="link-btn" data-unsave="${i}">Remove</button></td></tr>`).join('')}
      </table>` : '<p class="muted" style="margin:0">No recorded sounds yet.</p>'}
    </div>`;

  el('snd-file').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    await useRecording(await file.arrayBuffer(), file.name);
    e.target.value = '';
  };
  el('snd-record').onclick = toggleRecording;
  el('snd-split').onclick = splitRecording;
  el('snd-pauses').onchange = () => { if (snd.audio) splitRecording(); };
  el('snd-reported').onclick = async (e) => {
    e.preventDefault();
    const { data } = await sb.from('word_reports').select('word').eq('status', 'open').eq('issue', 'sound');
    const words = [...new Set((data || []).map((r) => r.word))];
    if (!words.length) { alert('No open “sound is wrong” reports.'); return; }
    el('snd-list').value = words.join('\n');
  };
  content.querySelectorAll('[data-saved]').forEach((b) => {
    b.onclick = () => {
      stopPlaying();
      const url = sb.storage.from('word-audio').getPublicUrl(savedRows[Number(b.dataset.saved)].audio_path).data.publicUrl;
      new Audio(url).play();
    };
  });
  content.querySelectorAll('[data-unsave]').forEach((b) => {
    b.onclick = async () => {
      const r = savedRows[Number(b.dataset.unsave)];
      if (!confirm(`Remove the recorded sound for ${r.word}? The app goes back to its built-in sound, if it has one.`)) return;
      const { error } = await sb.from('word_audio').delete().eq('word', r.word);
      if (error) { alert('Could not remove: ' + error.message); return; }
      await sb.storage.from('word-audio').remove([r.audio_path]);
      loadSoundsPage();
    };
  });
  if (snd.audio) {
    el('snd-split').disabled = false;
    el('snd-source').textContent = 'Using your last recording.';
    if (snd.rows.length) renderRows();
  }
}

async function useRecording(arrayBuffer, name) {
  el('snd-source').textContent = 'Reading the recording…';
  try {
    snd.audio = await decodeToMono(arrayBuffer);
  } catch (e) {
    snd.audio = null;
    el('snd-source').innerHTML = '<span class="status-bad">This browser couldn\'t read that file. Try an .m4a, .mp3 or .wav, or record here.</span>';
    return;
  }
  snd.rows = [];
  el('snd-results').innerHTML = '';
  el('snd-source').textContent = `${name} · ${(snd.audio.length / CLIP_RATE).toFixed(1)} seconds`;
  el('snd-split').disabled = false;
  splitRecording();
}

async function toggleRecording() {
  const btn = el('snd-record');
  if (snd.recorder) { snd.recorder.stop(); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    alert('The browser didn\'t allow the microphone. Allow it in the address bar and try again.');
    return;
  }
  const chunks = [];
  const rec = new MediaRecorder(stream);
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    snd.recorder = null;
    btn.textContent = '● Record';
    btn.classList.remove('snd-recording');
    const blob = new Blob(chunks, { type: rec.mimeType });
    await useRecording(await blob.arrayBuffer(), 'Recording');
  };
  rec.start();
  snd.recorder = rec;
  btn.textContent = '■ Stop recording';
  btn.classList.add('snd-recording');
  el('snd-source').textContent = 'Recording… say each word, then pause.';
}

function listedWords() {
  return el('snd-list').value.split(/\r?\n/)
    .map((l) => l.replace(/^\s*[\d.)\-•]+\s*/, '').split(/\t| — | - |: /)[0].trim())
    .filter((l) => l && hasArabic(l));
}

function splitRecording() {
  if (!snd.audio) return;
  stopPlaying();
  const clips = findClips(snd.audio, CLIP_RATE, PAUSES[el('snd-pauses').value].minSilence);
  const list = listedWords();
  snd.rows = clips.map((clip, i) => {
    const card = list[i] ? findCard(list[i]) : null;
    return { clip, word: card ? card.word : (list[i] || ''), english: card ? card.english : '', heard: null, skip: false };
  });
  renderRows();
}

function rowStatus(r) {
  if (r.skip) return ['skip', 'Skipped'];
  if (!r.word) return ['none', 'Not saved — pick a word to use it'];
  if (!hasArabic(r.word)) return ['bad', 'Not an Arabic word'];
  const card = findCard(r.word);
  if (!card && !r.english) return ['bad', 'New word — add its meaning'];
  if (r.heard != null && !heardMatches(r.heard, r.word)) return ['skip', 'Whisper heard something else — listen to check'];
  if (!card) return ['new', 'New word'];
  return ['new', r.heard != null ? '✓ Matches' : 'Ready'];
}

function renderRows() {
  const list = listedWords();
  const n = snd.rows.length;
  const ready = snd.rows.filter((r) => !r.skip && !['bad', 'none'].includes(rowStatus(r)[0])).length;
  const anyNew = snd.rows.some((r) => !r.skip && r.word && !findCard(r.word));
  const countNote = list.length && list.length !== n
    ? `<p class="status-skip" style="font-size:13px">You listed ${list.length} word${list.length === 1 ? '' : 's'} but the recording split into ${n} clip${n === 1 ? '' : 's'}. Listen to each clip, then join, skip or change words below — or try a different pause length.</p>` : '';
  el('snd-results').innerHTML = `
    <datalist id="snd-words">${snd.catalog ? [...snd.catalog.values()].map((c) => `<option value="${esc(c.word)}">${esc(c.english)}</option>`).join('') : ''}</datalist>
    <p style="font-size:14px; margin:18px 0 8px"><b>${n} clip${n === 1 ? '' : 's'}</b> found.</p>
    ${countNote}
    ${n ? `<table class="snd-table">
      <tr><th>#</th><th></th><th>Whisper heard</th><th>Card word</th><th>Meaning</th><th>Status</th><th></th></tr>
      ${snd.rows.map((r, i) => {
        const [cls, text] = rowStatus(r);
        const card = findCard(r.word);
        return `<tr class="${r.skip ? 'snd-skipped' : ''}">
          <td class="muted">${i + 1}</td>
          <td><button class="snd-play" data-play="${i}" title="Play">▶</button></td>
          <td class="ar" style="font-size:16px">${r.heard == null ? '<span class="muted" style="font-size:12px">—</span>' : esc(r.heard || '(nothing)')}</td>
          <td><input class="snd-word ar" list="snd-words" data-word="${i}" value="${esc(r.word)}" placeholder="Type or pick a word"></td>
          <td>${card ? `<span class="muted">${esc(card.english)}</span>` : `<input class="snd-eng" data-eng="${i}" value="${esc(r.english)}" placeholder="Meaning (new word)">`}</td>
          <td><span class="status-${cls}">${esc(text)}</span></td>
          <td style="white-space:nowrap">
            ${i < n - 1 ? `<button class="link-btn snd-act" data-join="${i}" title="Join this clip with the next one">Join next</button>` : ''}
            <button class="link-btn snd-act" data-skip="${i}">${r.skip ? 'Use' : 'Skip'}</button></td></tr>`;
      }).join('')}
    </table>
    <div class="words-row">
      <button id="snd-whisper" class="secondary-btn">Check with Whisper</button>
      <select id="snd-model">${Object.entries(WHISPER_MODELS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join('')}</select>
      <span id="snd-whisper-status" class="muted"></span>
    </div>
    ${anyNew ? `<div class="words-row"><span class="muted">New words go in topic:</span>
      <select id="snd-topic">${STANDARD_TOPICS.map((t) => `<option>${esc(t)}</option>`).join('')}
        ${[...new Set(customWordsCache.map((w) => w.topic))].filter((t) => !STANDARD_TOPICS.includes(t)).map((t) => `<option selected>${esc(t)}</option>`).join('')}</select></div>` : ''}
    <div class="words-row"><button id="snd-save" ${ready ? '' : 'disabled'}>Save ${ready} sound${ready === 1 ? '' : 's'} to the app</button>
      <span id="snd-save-status" class="muted"></span></div>` : '<p class="muted">No speech found. Try a louder recording or a shorter pause length.</p>'}`;

  el('snd-results').querySelectorAll('[data-play]').forEach((b) => {
    b.onclick = () => playSamples(clipSamples(snd.rows[Number(b.dataset.play)].clip));
  });
  el('snd-results').querySelectorAll('[data-word]').forEach((inp) => {
    inp.onchange = () => {
      const r = snd.rows[Number(inp.dataset.word)];
      const card = findCard(inp.value);
      r.word = card ? card.word : inp.value.trim();
      renderRows();
    };
  });
  el('snd-results').querySelectorAll('[data-eng]').forEach((inp) => {
    inp.onchange = () => { snd.rows[Number(inp.dataset.eng)].english = inp.value.trim(); renderRows(); };
  });
  el('snd-results').querySelectorAll('[data-join]').forEach((b) => {
    b.onclick = () => {
      const i = Number(b.dataset.join);
      const a = snd.rows[i], c = snd.rows[i + 1];
      a.clip = { start: a.clip.start, end: c.clip.end };
      a.heard = a.heard != null && c.heard != null ? `${a.heard} ${c.heard}`.trim() : null;
      a.word = a.word || c.word; a.english = a.english || c.english;
      snd.rows.splice(i + 1, 1);
      // Listed words after this point move up one clip.
      const list2 = listedWords();
      if (list2.length) for (let k = i + 1; k < snd.rows.length; k++) {
        const w = list2[k]; const card = w ? findCard(w) : null;
        if (snd.rows[k].heard == null || !snd.rows[k].word) { snd.rows[k].word = card ? card.word : (w || ''); snd.rows[k].english = card ? card.english : ''; }
      }
      renderRows();
    };
  });
  el('snd-results').querySelectorAll('[data-skip]').forEach((b) => {
    b.onclick = () => { const r = snd.rows[Number(b.dataset.skip)]; r.skip = !r.skip; renderRows(); };
  });
  const wb = el('snd-whisper');
  if (wb) wb.onclick = runWhisper;
  const sv = el('snd-save');
  if (sv) sv.onclick = saveSounds;
}

async function runWhisper() {
  const btn = el('snd-whisper');
  const status = el('snd-whisper-status');
  const key = el('snd-model').value;
  btn.disabled = true;
  try {
    if (!snd.whisper || snd.whisper.key !== key) {
      status.textContent = 'Loading Whisper…';
      const { pipeline } = await import(WHISPER_LIB);
      const files = {};
      const pipe = await pipeline('automatic-speech-recognition', WHISPER_MODELS[key].id, {
        dtype: 'q8',
        progress_callback: (p) => {
          if (p.status === 'progress' && p.total) {
            files[p.file] = [p.loaded, p.total];
            const [l, t] = Object.values(files).reduce((s, [a, b]) => [s[0] + a, s[1] + b], [0, 0]);
            status.textContent = `Downloading Whisper… ${Math.round((l / t) * 100)}% (only the first time)`;
          }
        },
      });
      snd.whisper = { key, pipe };
    }
    const todo = snd.rows.filter((r) => !r.skip);
    for (let i = 0; i < todo.length; i++) {
      status.textContent = `Listening to clip ${i + 1} of ${todo.length}…`;
      const r = todo[i];
      const out = await snd.whisper.pipe(await toWhisperRate(clipSamples(r.clip)), { language: 'arabic', task: 'transcribe' });
      r.heard = String(out.text || '').replace(/[.,!?؟،]/g, '').trim();
      if (!r.word) {
        const card = cardFromHeard(r.heard);
        r.word = card ? card.word : r.heard;
        r.english = card ? card.english : '';
      }
    }
    renderRows();
    const off = snd.rows.filter((r) => !r.skip && r.word && r.heard != null && !heardMatches(r.heard, r.word)).length;
    el('snd-whisper-status').textContent = off
      ? `Done. ${off} clip${off === 1 ? '' : 's'} may not match — listen to ${off === 1 ? 'it' : 'those'} before saving.`
      : 'Done. Every clip matches its word.';
  } catch (e) {
    console.error(e);
    status.innerHTML = `<span class="status-bad">Whisper couldn't run in this browser (${esc(e.message || e)}). You can still listen to each clip and save.</span>`;
    btn.disabled = false;
  }
}

async function saveSounds() {
  const btn = el('snd-save');
  const status = el('snd-save-status');
  const rows = snd.rows.filter((r) => !r.skip && !['bad', 'none'].includes(rowStatus(r)[0]));
  // Last clip wins if the same word was said twice.
  const byWord = new Map();
  rows.forEach((r) => byWord.set(normWord(r.word), r));
  btn.disabled = true;
  const topicSel = el('snd-topic');
  const { data: existing } = await sb.from('word_audio').select('word, audio_path');
  const oldPaths = new Map((existing || []).map((r) => [r.word, r.audio_path]));
  let done = 0; const failed = [];
  const stamp = new Date().toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
  for (const r of byWord.values()) {
    status.textContent = `Saving ${done + 1} of ${byWord.size}…`;
    try {
      let card = findCard(r.word);
      if (!card) {
        const { error: e1 } = await sb.from('custom_words').insert({ word: r.word, english: r.english, topic: topicSel ? topicSel.value : STANDARD_TOPICS[0] });
        if (e1) throw e1;
        card = { word: r.word, english: r.english, source: 'yours' };
        snd.catalog.set(normWord(r.word), card);
      }
      const path = `${stamp}-${Math.random().toString(36).slice(2, 8)}.wav`;
      const { error: e2 } = await sb.storage.from('word-audio').upload(path, wavBlob(clipSamples(r.clip), CLIP_RATE), { contentType: 'audio/wav' });
      if (e2) throw e2;
      const { error: e3 } = await sb.from('word_audio').upsert({ word: card.word, audio_path: path, created_by: currentUserId, created_at: new Date().toISOString() });
      if (e3) { await sb.storage.from('word-audio').remove([path]); throw e3; }
      const old = oldPaths.get(card.word);
      if (old && old !== path) await sb.storage.from('word-audio').remove([old]);
      done++;
    } catch (e) {
      failed.push(`${r.word}: ${e.message || e}`);
    }
  }
  snd.rows = [];
  await loadSoundsPage();
  el('snd-results').innerHTML = `<p class="status-new" style="font-size:14px">✓ Saved ${done} sound${done === 1 ? '' : 's'}. The app plays ${done === 1 ? 'it' : 'them'} the next time it opens.</p>`
    + (failed.length ? `<p class="status-bad" style="font-size:13px">Not saved: ${failed.map(esc).join('<br>')}</p>` : '');
}
