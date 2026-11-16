// Overview: the claim, the headline numbers, and the live simulator.
import { icon } from '../icons.js'
import { $, $$, esc, fmtMs, repoLink } from '../format.js'
import { runSim } from '../api.js'

// ---- markup ------------------------------------------------------------------

export function html({ backend, cards }) {
  const status = backend ? 'Live engine connected' : 'Static copy · recorded data'
  return `
  <section class="hero section-anchor" id="overview" data-section="Overview">
    <div class="hero-copy">
      <div class="eyebrow-row"><span class="status-badge"><span class="live-dot"></span>${status}</span><span class="model-badge">Qwen2.5-0.5B-Instruct · Q4_K_M · CPU</span></div>
      <h1>Make every token count.</h1>
      <p>Smarter scheduling, shared KV and a prefix cache, measured against naive serving on the same model and the same machine.</p>
      <div class="hero-actions"><a class="primary-button" href="#simulation">Explore the simulator ${icon('arrow', 16)}</a><a class="text-button" href="#race">Watch a live race ${icon('arrow', 16)}</a></div>
    </div>
    <div class="hero-orbit" aria-hidden="true"><div class="orbit-ring ring-one"></div><div class="orbit-ring ring-two"></div><div class="orbit-core">Q</div><span class="orbit-node node-one"></span><span class="orbit-node node-two"></span><span class="orbit-node node-three"></span></div>
  </section>

  <section class="metric-grid" aria-label="Headline results">${cards.map(cardHtml).join('')}</section>

  <div class="overview-grid">
    <section class="panel impact-panel">
      <div class="panel-heading">
        <div><div class="section-kicker">What each feature buys</div><h2>${icon('race', 20)} Feature impact</h2></div>
        <span class="simulated-pill">Simulated</span>
      </div>
      <div class="impact-toolbar">
        <div class="segmented-control" id="metric-switch" aria-label="Metric">
          <button class="segmented-button is-active" data-metric="throughput">Throughput</button>
          <button class="segmented-button" data-metric="wait">First-word wait</button>
          <button class="segmented-button" data-metric="itl">Inter-token</button>
        </div>
        <div class="legend"><span><i class="legend-dot dot-neutral"></i>Naive</span><span><i class="legend-dot dot-blue"></i>+ Batching</span><span><i class="legend-dot dot-green"></i>+ KV</span><span><i class="legend-dot dot-yellow"></i>+ Cache</span></div>
      </div>
      <div class="waterfall" id="waterfall" aria-live="polite"></div>
      <p class="impact-summary" id="impact-summary"></p>
      <div class="expert-block"><div class="table-wrap"><table class="sim-table" id="sim-table"></table></div></div>
    </section>

    <section class="panel controls-panel section-anchor" id="simulation" data-section="Simulation">
      <div class="panel-heading">
        <div><div class="section-kicker">Change the workload</div><h2>${icon('sliders', 20)} Parameters</h2></div>
        <span class="expert-only formula-chip">6 inputs</span>
      </div>
      <div class="preset-row" id="presets">
        <button class="chip" data-preset="default">Reset</button>
        <button class="chip" data-preset="tight">Tight memory</button>
        <button class="chip" data-preset="shared">Long shared prompt</button>
        <button class="chip" data-preset="none">Nothing shared</button>
      </div>
      <div class="control-grid" id="controls">${CONTROLS.map(controlHtml).join('')}</div>
      <div class="run-status" id="simulation-status"><span class="status-dot"></span><span id="sim-status-text">Starting…</span></div>
      <p class="control-note simple-only">The simulator runs a thousand requests through the same scheduler code the real engine uses. It is deterministic: same sliders, same numbers.</p>
      <p class="control-note expert-block">Cost model: docs/costmodel.md (R² 0.999 against the real engine). Seed 1, 1,000 requests, 2 cache holders, watermark of a quarter of the pool. Ranges stay inside what the model was fitted on.</p>
    </section>
  </div>`
}

function cardHtml(c) {
  return `
  <a class="metric-card metric-${esc(c.tone)}" href="${repoLink(c.source)}" target="_blank" rel="noreferrer">
    <div class="metric-top"><span class="metric-icon">${icon(c.icon, 17)}</span><span class="metric-label">${esc(c.title)}</span><span class="metric-state ${esc(c.badge)}">${esc(c.badge)}</span></div>
    <div class="metric-value">${esc(c.value)}</div>
    <div class="metric-caption">${esc(c.label)}</div>
    <div class="metric-source expert-block">${esc(c.source)}</div>
  </a>`
}

// ---- parameters --------------------------------------------------------------

// Ranges stay inside what the cost model was fitted on (see Validate in
// internal/demo/sim.go, which enforces the same limits on the server).
const CONTROLS = [
  { key: 'prompt_tokens', label: 'Prompt length', min: 32, max: 512, step: 32, unit: 'tokens' },
  { key: 'shared_prefix', label: 'Shared prefix', min: 0, max: 480, step: 16, unit: 'tokens' },
  { key: 'out_max', label: 'Output length', min: 32, max: 256, step: 32, unit: 'tokens' },
  { key: 'rate', label: 'Arrival rate', min: 0.1, max: 1, step: 0.05, unit: 'req/s' },
  { key: 'pool', label: 'KV pool', min: 512, max: 2048, step: 256, unit: 'tokens' },
  { key: 'slots', label: 'Slots', min: 1, max: 8, step: 1, unit: 'seqs' },
]

const DEFAULTS = { prompt_tokens: 128, shared_prefix: 96, out_max: 256, rate: 0.5, pool: 1024, slots: 8 }

const PRESETS = {
  default: DEFAULTS,
  tight: { ...DEFAULTS, pool: 512 },
  shared: { ...DEFAULTS, prompt_tokens: 320, shared_prefix: 256, out_max: 128, pool: 1536 },
  none: { ...DEFAULTS, shared_prefix: 0 },
}

function controlHtml(c) {
  return `
  <label class="control-field"><span>${c.label}</span>
    <div class="field-control">
      <input type="range" id="ctl-${c.key}" data-key="${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${DEFAULTS[c.key]}">
      <output id="out-${c.key}">${DEFAULTS[c.key]}</output><span>${c.unit}</span>
    </div>
  </label>`
}

// ---- results -----------------------------------------------------------------

// Each metric: which column, which way is better, how to print it. First-word
// wait is capped at the simulator's 60 s window; a capped value means "never
// caught up", and the page says so instead of printing a number that is not one.
const WINDOW_MS = 60000
const METRICS = {
  throughput: { key: 'throughput_tps', better: 'higher', show: (v) => v.toFixed(1) + ' tok/s', noun: 'throughput' },
  wait: { key: 'ttft_p99_ms', better: 'lower', show: (v) => (v >= WINDOW_MS ? '> 60 s' : fmtMs(v)), noun: 'p99 wait for a first word' },
  itl: { key: 'itl_p99_ms', better: 'lower', show: (v) => fmtMs(v), noun: 'p99 time between tokens' },
}
const BARS = ['bar-neutral', 'bar-blue', 'bar-green', 'bar-yellow']

let metric = 'throughput'
let last = null // the latest simulator reply

function renderResults() {
  if (!last) return
  const m = METRICS[metric]
  const vals = last.stages.map((s) => s.row[m.key])
  const max = Math.max(...vals)

  $('#waterfall').innerHTML =
    `<div class="stage-list">` +
    last.stages
      .map((s, i) => {
        const v = vals[i]
        const h = max > 0 ? Math.max((v / max) * 82, 1) : 1
        return `
        <div class="stage-card">
          <div class="stage-plot"><div class="stage-bar ${BARS[i]}" style="height:${h}%"><span class="stage-val">${m.show(v)}</span></div></div>
          <strong>${esc(s.name)}</strong>
          ${i === 0 ? '<span class="stage-delta">baseline</span>' : deltaHtml(m, vals[i - 1], v)}
        </div>`
      })
      .join('') +
    `</div>`

  $('#impact-summary').textContent = summary(m, last.stages, vals)
  renderTable()
}

// deltaHtml is the change from the rung below, coloured by whether it helped.
function deltaHtml(m, prev, v) {
  if (prev >= WINDOW_MS && v >= WINDOW_MS) return '<span class="stage-delta">still overloaded</span>'
  if (!prev) return '<span class="stage-delta">—</span>'
  const pct = ((v - prev) / prev) * 100
  const helped = m.better === 'higher' ? pct > 0 : pct < 0
  if (Math.abs(pct) < 0.5) return '<span class="stage-delta">no change</span>'
  return `<span class="stage-delta ${helped ? 'good' : 'bad'}">${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(0)}%</span>`
}

function summary(m, stages, vals) {
  const first = vals[0]
  const final = vals[vals.length - 1]
  if (first >= WINDOW_MS && final >= WINDOW_MS) return 'At this arrival rate every setup is overloaded: waits grow past the 60 s window. Lower the rate or add memory.'
  if (first >= WINDOW_MS) return `Naive serving is overloaded here (waits past 60 s). With everything on, the ${m.noun} is ${m.show(final)}.`
  const ratio = m.better === 'higher' ? final / first : first / final
  const word = m.better === 'higher' ? 'higher' : 'lower'
  if (Math.abs(ratio - 1) < 0.02) return `All four setups land on the same ${m.noun} here. This load does not need the extra features.`
  return ratio >= 1
    ? `With everything on, ${m.noun} is ${m.show(final)} against ${m.show(first)} for naive serving: ${ratio.toFixed(1)}× ${word}.`
    : `With everything on, ${m.noun} is ${m.show(final)} against ${m.show(first)} for naive serving: ${(1 / ratio).toFixed(1)}× worse here.`
}

// The Expert table: every column the simulator reports, per rung.
function renderTable() {
  const cols = [
    ['throughput_tps', 'tok/s', (v) => v.toFixed(1)],
    ['ttft_p50_ms', 'wait p50', (v) => METRICS.wait.show(v)],
    ['ttft_p99_ms', 'wait p99', (v) => METRICS.wait.show(v)],
    ['itl_p99_ms', 'tok gap p99', (v) => fmtMs(v)],
    ['kv_reserved_pct', 'KV reserved', (v) => v.toFixed(0) + '%'],
    ['preempt_per_1k', 'preempt /1k', (v) => v.toFixed(0)],
    ['hit_pct', 'cache hit', (v) => v.toFixed(0) + '%'],
  ]
  $('#sim-table').innerHTML =
    `<thead><tr><th></th>${cols.map((c) => `<th>${c[1]}</th>`).join('')}</tr></thead><tbody>` +
    last.stages.map((s) => `<tr><th>${esc(s.name)}</th>${cols.map((c) => `<td>${c[2](s.row[c[0]])}</td>`).join('')}</tr>`).join('') +
    `</tbody>`
}

// ---- wiring ------------------------------------------------------------------

export function init({ backend }) {
  const params = { ...DEFAULTS }
  let timer = 0
  let controller = null
  let raceRunning = false

  const status = (text, bad = false) => {
    $('#sim-status-text').textContent = text
    $('#simulation-status').classList.toggle('is-error', bad)
  }

  if (!backend || !backend.sim) {
    $$('#controls input').forEach((i) => (i.disabled = true))
    $$('#presets button').forEach((b) => (b.disabled = true))
    status('The simulator needs the Go demo server. This copy of the page has none.', true)
    $('#waterfall').innerHTML = '<div class="empty-result">No simulator in this copy. Run <code>quanta-demo</code> to use it.</div>'
    return
  }

  const run = async () => {
    if (raceRunning) return status('Paused while a race runs: both need the CPU.')
    controller?.abort()
    controller = new AbortController()
    status('Simulating…')
    try {
      last = await runSim(params, controller.signal)
      renderResults()
      status(`Simulated · ${last.requests.toLocaleString()} requests · seed ${last.seed}`)
    } catch (e) {
      if (e.name !== 'AbortError') status(e.message, true)
    }
  }
  const schedule = () => {
    clearTimeout(timer)
    timer = setTimeout(run, 250)
  }

  const set = (key, value) => {
    params[key] = value
    $(`#ctl-${key}`).value = value
    $(`#out-${key}`).textContent = value
  }

  $$('#controls input').forEach((input) =>
    input.addEventListener('input', () => {
      set(input.dataset.key, Number(input.value))
      // The shared prefix must stay shorter than the prompt: a hit leaves at
      // least one token to prefill.
      if (params.shared_prefix >= params.prompt_tokens) set('shared_prefix', Math.max(params.prompt_tokens - 16, 0))
      schedule()
    }),
  )
  $$('#presets button').forEach((b) =>
    b.addEventListener('click', () => {
      Object.entries(PRESETS[b.dataset.preset]).forEach(([k, v]) => set(k, v))
      schedule()
    }),
  )
  $$('#metric-switch button').forEach((b) =>
    b.addEventListener('click', () => {
      metric = b.dataset.metric
      $$('#metric-switch button').forEach((x) => x.classList.toggle('is-active', x === b))
      renderResults()
    }),
  )

  // A race needs the whole machine for its timings; the simulator waits.
  document.addEventListener('race:busy', (e) => {
    raceRunning = e.detail
    if (raceRunning) {
      // Drop any run in flight or waiting: it would compete with the race.
      clearTimeout(timer)
      controller?.abort()
      status('Paused while a race runs: both need the CPU.')
    } else {
      schedule()
    }
  })

  run()
}
