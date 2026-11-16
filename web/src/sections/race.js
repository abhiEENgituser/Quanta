// Race: the same workload on naive serving and on Quanta, on the real model.
// The server runs the two sides one after the other and records every token's
// time. This module replays both on one clock, so the difference is visible
// word by word. The same replay works from a saved file, with no server.
import { icon } from '../icons.js'
import { $, $$, esc, fmtMs, lines, median } from '../format.js'
import { runRace, recordedRace } from '../api.js'
import { TEMPLATES } from '../templates.js'

// ---- markup ------------------------------------------------------------------

export function html() {
  return `
  <section class="section-block section-anchor" id="race" data-section="Race">
    <div class="section-header">
      <div>
        <div class="section-kicker">Run the workload</div>
        <h2>Race naive serving against Quanta.</h2>
        <p>Each side runs alone on this machine, one after the other. The replay only puts both timelines on one clock; the timings are real.</p>
      </div>
      <span class="outline-tag" id="race-tag">…</span>
    </div>

    <div class="race-layout">
      <div class="panel race-panel">
        <div class="race-toolbar">
          <div class="template-tabs" role="tablist" aria-label="Race templates">
            ${Object.entries(TEMPLATES).map(([id, t]) => `<button class="template-tab" data-template="${id}">${esc(t.title)}</button>`).join('')}
          </div>
        </div>

        <div class="prompt-preview">
          <span class="prompt-label">Selected prompt</span>
          <p id="race-blurb"></p>
          <details class="prompt-edit">
            <summary>Edit the prompt</summary>
            <label>System prompt, shared by every user<textarea id="race-system" rows="5"></textarea></label>
            <label>Questions, one per line (user N gets question N)<textarea id="race-questions" rows="6"></textarea></label>
          </details>
        </div>

        <div class="race-controls">
          <label class="control-field"><span>Users</span>
            <div class="field-control"><input type="range" id="race-users" min="1" max="8" value="8"><output id="race-users-out">8</output><span>at once</span></div>
          </label>
          <label class="toggle-row"><input type="checkbox" id="race-share" checked><span class="toggle-switch"></span><span>Shared system prompt</span></label>
          <button class="run-button" id="race-run">${icon('play', 15)} Run live race</button>
        </div>
        <p class="race-status" id="race-status"></p>

        <p class="verdict" id="race-verdict"></p>

        <div class="race-stage">
          <div class="race-stage-top"><span>Replay timeline</span><span class="timeline-label" id="race-clock">0.0 s</span></div>
          <input class="scrub" id="race-scrub" type="range" min="0" max="1000" value="0" disabled aria-label="Replay position">
          <div class="race-sides" id="race-sides"><div class="race-empty" id="race-empty"></div></div>
        </div>

        <div class="race-actions">
          <button class="outline-button" id="race-play" disabled>${icon('play', 15)}<span>Replay</span></button>
          <button class="outline-button" id="race-save" disabled>${icon('download', 15)}<span>Save race</span></button>
          <span class="race-disclaimer">A saved race replays with no server: put it in <code>web/public/recorded-race.json</code>.</span>
        </div>
      </div>

      <aside class="panel race-check">
        <div class="panel-heading"><div><div class="section-kicker">Integrity check</div><h3>Answer identity</h3></div><span class="check-badge" id="check-badge">—</span></div>
        <div class="check-visual">
          <table class="check-table" id="race-table"><tbody><tr><td colspan="3" class="check-placeholder">Run a race to fill this in.</td></tr></tbody></table>
          <div class="check-result"><span class="empty-icon">${icon('info', 15)}</span><span id="check-text">Both sides are given the same prompts. This checks that they produced the same tokens.</span></div>
        </div>
        <a class="drill-link" href="#proof">Read the caveats ${icon('arrow', 15)}</a>
      </aside>
    </div>
  </section>`
}

// ---- state -------------------------------------------------------------------

// meta says which template and how many users THIS race ran, captured when it
// started: the tab selected later says nothing about the race on screen.
const view = { data: null, meta: null, end: 0, t: 0, playing: false, raf: 0, stamp: 0, rows: { naive: [], quanta: [] } }
let current = 'support'

const SIDES = [
  { lane: 'naive', title: 'Naive serving', desc: 'One request at a time. The full prompt every time. Nothing reused.', dot: 'dot-naive' },
  { lane: 'quanta', title: 'Quanta', desc: 'Continuous batching · one shared KV pool · prefix cache.', dot: 'dot-quanta' },
]

// ---- build and paint ---------------------------------------------------------

// buildSides makes one column per side and one row per user, and keeps the
// elements it will update on every frame.
function buildSides(data) {
  const host = $('#race-sides')
  host.innerHTML = SIDES.map((s) => `
    <div class="race-side ${s.lane}-side" id="side-${s.lane}">
      <div class="side-title"><span class="side-dot ${s.dot}"></span><strong>${s.title}</strong></div>
      <p class="side-desc">${s.desc}</p>
      <div class="side-gauges" id="gauges-${s.lane}"></div>
      <div class="user-list" id="users-${s.lane}"></div>
    </div>`).join('')

  for (const { lane } of SIDES) {
    const side = data[lane]
    const list = $(`#users-${lane}`)
    list.innerHTML = side.users.map((u, i) => `
      <div class="user-row" id="${lane}-u${i}">
        <div class="user-head"><span>User ${i + 1}</span><span class="user-meta">${u.prompt_tokens} prompt tokens</span><span class="user-state"></span></div>
        <div class="race-track"><i class="seg-wait"></i><i class="seg-run"></i></div>
        <div class="user-text" title="Click to expand"></div>
      </div>`).join('')
    view.rows[lane] = side.users.map((_, i) => {
      const el = $(`#${lane}-u${i}`)
      el.addEventListener('click', () => el.classList.toggle('is-open'))
      return {
        el, wait: $('.seg-wait', el), run: $('.seg-run', el), text: $('.user-text', el), state: $('.user-state', el), shown: null,
      }
    })
  }
}

// paintSide draws one side at time t (milliseconds since the race began).
function paintSide(lane, side, t) {
  let tokens = 0
  let answered = 0
  side.users.forEach((u, i) => {
    const ref = view.rows[lane][i]
    let text = ''
    let seen = 0
    for (const k of u.stream) {
      if (k.ms > t) break
      text += k.text
      seen++
    }
    tokens += seen
    if (ref.shown !== text) {
      ref.text.textContent = text
      ref.shown = text
    }

    // Every state is set, never just added: the scrubber can jump anywhere.
    const finished = u.tokens > 0 && t >= u.done_ms
    const writing = u.tokens > 0 && t >= u.first_ms && !finished
    if (finished) answered++
    ref.el.classList.toggle('is-writing', writing)
    ref.el.classList.toggle('is-done', finished)
    ref.state.textContent =
      u.tokens === 0 ? 'no answer'
        : finished ? `done in ${fmtMs(u.done_ms)}${u.finish === 'length' ? ' · cut at cap' : ''}`
          : writing ? `first word ${fmtMs(u.first_ms)}`
            : 'waiting for first word'

    // The track is a shared time axis: grey while waiting, coloured while
    // writing. Both sides use the same axis, so shorter means sooner.
    const wait = Math.min(t, u.first_ms)
    const run = Math.max(0, Math.min(t, u.done_ms) - u.first_ms)
    ref.wait.style.width = (wait / view.end) * 100 + '%'
    ref.run.style.width = (u.tokens > 0 ? (run / view.end) * 100 : 0) + '%'
  })

  // Rates run over the side's own time: a finished side keeps its final rate
  // while the other one finishes.
  const elapsed = Math.min(Math.max(t, 0), side.wall_ms)
  const rate = elapsed > 0 ? Math.round((tokens * 1000) / elapsed) : 0
  $(`#gauges-${lane}`).innerHTML =
    `<span><b>${fmtMs(elapsed)}</b> elapsed</span><span><b>${answered} / ${side.users.length}</b> answered</span><span><b>${rate}</b> tok/s</span>`
}

function paint(t) {
  const d = view.data
  paintSide('naive', d.naive, t)
  paintSide('quanta', d.quanta, t)
  $('#race-clock').textContent = (Math.min(t, view.end) / 1000).toFixed(1) + ' s'
  $('#race-scrub').value = String(Math.round((Math.min(t, view.end) / view.end) * 1000))
}

// ---- replay clock ------------------------------------------------------------

function syncPlayButton() {
  const label = view.playing ? 'Pause' : view.t >= view.end ? 'Replay' : 'Play'
  $('#race-play').innerHTML = `${icon(view.playing ? 'pause' : 'play', 15)}<span>${label}</span>`
}

function frame(now) {
  if (!view.playing) return
  view.t = Math.min(view.t + Math.max(now - view.stamp, 0), view.end)
  view.stamp = now
  paint(view.t)
  if (view.t >= view.end) view.playing = false
  syncPlayButton()
  if (view.playing) view.raf = requestAnimationFrame(frame)
}

function play(from) {
  cancelAnimationFrame(view.raf)
  if (from !== undefined) view.t = from
  if (view.t >= view.end) view.t = 0
  view.playing = true
  view.stamp = performance.now()
  syncPlayButton()
  view.raf = requestAnimationFrame(frame)
}

function pause() {
  view.playing = false
  cancelAnimationFrame(view.raf)
  syncPlayButton()
}

// ---- summary -----------------------------------------------------------------

function summarize(d) {
  const n = d.naive.users.length
  const first = (side) => median(side.users.map((u) => u.first_ms))
  const total = (side) => side.users.reduce((a, u) => a + u.tokens, 0)
  const tps = (side) => (total(side) * 1000) / side.wall_ms
  const ratio = d.naive.wall_ms / d.quanta.wall_ms
  const speed = ratio >= 1 ? `${ratio.toFixed(1)}× sooner` : `${(1 / ratio).toFixed(1)}× later`

  let text =
    `Quanta answered all ${n} in ${fmtMs(d.quanta.wall_ms)}; naive took ${fmtMs(d.naive.wall_ms)}, ${speed}. ` +
    `Median time to first word: ${fmtMs(first(d.quanta))} vs ${fmtMs(first(d.naive))}.`
  if (d.quanta.prefix.HitTokens === 0) text += ' Nothing was shared in this prompt, so the gain is batching alone.'
  $('#race-verdict').textContent = text

  const p = d.quanta.prefix
  const pct = p.PromptTokens ? Math.round((100 * p.HitTokens) / p.PromptTokens) : 0
  // Naive prefills every prompt in full; Quanta prefills what the cache did not
  // supply. Prefill costs time too, which is why "answer tokens / s" (answers
  // over the whole run) rises with the cache without the model decoding faster.
  // Same denominator as the percentage above: the scheduler's own count, which
  // also includes prompts looked up again after a preemption.
  const promptTokens = d.naive.users.reduce((n, u) => n + u.prompt_tokens, 0)
  const prefilled = p.Lookups ? p.PromptTokens - p.HitTokens : promptTokens
  const row = (label, a, b) => `<tr><td>${label}</td><td>${a}</td><td>${b}</td></tr>`
  $('#race-table').innerHTML =
    `<thead><tr><th></th><th>Naive</th><th>Quanta</th></tr></thead><tbody>` +
    row('All answers done', fmtMs(d.naive.wall_ms), fmtMs(d.quanta.wall_ms)) +
    row('Median first word', fmtMs(first(d.naive)), fmtMs(first(d.quanta))) +
    row('Answer tokens / s', tps(d.naive).toFixed(0), tps(d.quanta).toFixed(0)) +
    row('Prompt tokens prefilled', promptTokens.toLocaleString(), prefilled.toLocaleString()) +
    row('Prompt from cache', 'off', pct + '%') +
    row('Preempted', '—', d.quanta.preemption.Preempted) +
    `</tbody>`

  const c = d.check
  const same = c.same === c.users
  $('#check-badge').textContent = `${c.same} of ${c.users} match`
  $('#check-badge').classList.toggle('is-bad', !same)
  if (same) {
    $('#check-text').textContent = `All ${c.users} answers match token for token on both sides.`
  } else {
    // Every split, with how far into the answer it happens. A late split is
    // the same answer with one word changed; an early one is a different answer.
    const where = c.diverge
      .map((dv) => `user ${dv.user + 1} at token ${dv.token} of ${d.quanta.users[dv.user].tokens}`)
      .join(', ')
    $('#check-text').textContent =
      `Exact token match is strict: one flipped token marks the whole answer as split. Splits: ${where}. ` +
      'Batched decoding and a cache hit’s partial prefill use different matrix shapes than the one-at-a-time run, so a near-tie can round the other way. Same model, not the same bits.'
  }
}

// ---- loading a race ----------------------------------------------------------

// load shows a race, from a live run or from a saved file.
export function load(data, { autoplay = true, meta = null } = {}) {
  view.data = data
  view.meta = meta
  view.end = Math.max(data.naive.wall_ms, data.quanta.wall_ms, 1)
  view.t = 0
  buildSides(data)
  summarize(data)
  $('#race-scrub').disabled = false
  $('#race-play').disabled = false
  $('#race-save').disabled = false
  paint(0)
  document.dispatchEvent(new CustomEvent('race:done', { detail: data }))
  if (autoplay) play(0)
  else syncPlayButton()
}

function save() {
  const meta = view.meta || { template: 'race', title: 'Race', users: view.data.naive.users.length }
  const blob = new Blob([JSON.stringify({ meta, ...view.data }, null, 1)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `quanta-race-${meta.template}.json`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

// ---- wiring ------------------------------------------------------------------

function pick(id) {
  current = id
  const t = TEMPLATES[id]
  $$('.template-tab').forEach((b) => b.classList.toggle('is-active', b.dataset.template === id))
  $('#race-blurb').textContent = t.blurb
  $('#race-system').value = t.system
  $('#race-questions').value = t.questions.join('\n')
  syncShare()
}

// With no system prompt there is nothing to share. Follows what is in the
// box, not the template picked: a prompt typed into Trivia must be shareable.
function syncShare() {
  $('#race-share').disabled = $('#race-system').value.trim() === ''
}

export async function init({ backend }) {
  const status = (text, bad = false) => {
    $('#race-status').textContent = text
    $('#race-status').classList.toggle('is-error', bad)
  }
  $$('.template-tab').forEach((b) => b.addEventListener('click', () => pick(b.dataset.template)))
  pick('support')
  $('#race-system').addEventListener('input', syncShare)

  $('#race-users').addEventListener('input', () => ($('#race-users-out').textContent = $('#race-users').value))
  $('#race-play').addEventListener('click', () => (view.playing ? pause() : play()))
  $('#race-save').addEventListener('click', save)
  $('#race-scrub').addEventListener('input', () => {
    pause()
    view.t = (Number($('#race-scrub').value) / 1000) * view.end
    paint(view.t)
    syncPlayButton()
  })

  // No server behind this page: use a saved race if there is one.
  if (!backend) {
    $('#race-run').disabled = true
    $('#race-empty').textContent = ''
    const saved = await recordedRace()
    if (saved) {
      $('#race-tag').textContent = 'Recorded replay'
      if (saved.meta) $('#race-blurb').textContent = `Recorded: ${saved.meta.title}, ${saved.meta.users} users.`
      status('This copy has no live engine. Showing a recorded race: each side really ran alone on the model.')
      load(saved, { autoplay: false, meta: saved.meta || null })
    } else {
      $('#race-tag').textContent = 'No data'
      $('#race-empty').textContent = 'This copy has no live engine and no recorded race attached.'
    }
    return
  }

  $('#race-tag').textContent = 'Live engine'
  $('#race-empty').textContent = 'Pick a template and run the race. It takes about a minute: naive first, then Quanta.'
  $('#race-run').addEventListener('click', async () => {
    const questions = lines($('#race-questions').value)
    if (!questions.length) return status('Add at least one question.', true)

    const users = Number($('#race-users').value)
    // Questions cycle when there are fewer than users, so two users can send
    // the same prompt, and the cache will hit even with sharing off.
    const repeats = questions.length < users ? ` ${users - questions.length} users repeat a question, so they share a full prompt.` : ''
    // Which race this is, fixed now: the tab clicked while it runs is not it.
    const meta = { template: current, title: TEMPLATES[current].title, users }

    pause()
    $('#race-run').disabled = true
    document.dispatchEvent(new CustomEvent('race:busy', { detail: true }))
    status('Racing on the real model. Naive goes first, then Quanta. Each gets the whole machine, so leave the page alone until it finishes.')
    try {
      const data = await runRace({
        system: $('#race-system').value.trim(),
        questions,
        users,
        share_system: $('#race-share').checked && !$('#race-share').disabled,
      })
      const shared = data.shared_tokens
        ? `${data.shared_tokens} system tokens, shared by every user`
        : 'no shared system prompt, so nothing can be shared'
      status(`${shared}. Answers are capped at ${data.max_tokens} tokens.${repeats}`)
      load(data, { meta })
    } catch (e) {
      status('The race did not run: ' + e.message, true)
    } finally {
      $('#race-run').disabled = false
      document.dispatchEvent(new CustomEvent('race:busy', { detail: false }))
    }
  })
}
