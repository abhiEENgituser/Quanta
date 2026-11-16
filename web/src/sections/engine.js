// Engine: what the scheduler and the KV manager did during the last race.
// Everything here is computed from the race's own data. The one thing the
// race does not record is a per-event timeline (admit, fork, preempt, evict
// in order); that needs a trace hook in the scheduler, and the page says so
// instead of drawing a made-up one.
import { icon } from '../icons.js'
import { $, $$, repoLink } from '../format.js'

// The demo engine's pool: 2048 tokens in 16-token blocks (demo.Ctx in
// internal/demo/race.go).
const BLOCK = 16
const POOL_BLOCKS = 128

const CHAPTERS = {
  admit: {
    panel: '.engine-lanes',
    text: 'A request joins the batch the moment a slot and memory are free. Its prompt is prefilled, then it decodes one token per step alongside everyone else.',
  },
  share: {
    panel: '.kv-panel',
    text: 'Requests with the same prompt prefix point at the same KV blocks (reference-counted, copied with seq_cp), so a shared system prompt is stored and prefilled once.',
  },
  preempt: {
    panel: '.event-panel',
    text: 'When memory runs out mid-generation, the newest request is evicted and recomputed later. Growth goes oldest-first, so the oldest request always makes progress.',
  },
  evict: {
    panel: '.event-panel',
    text: 'Cached prefixes kept by spare holder sequences are dropped first, least recently used, before any request waits or is preempted.',
  },
}

export function html() {
  return `
  <section class="section-block section-anchor" id="engine" data-section="Engine">
    <div class="section-header">
      <div>
        <div class="section-kicker">One click deeper</div>
        <h2>Inside the engine.</h2>
        <p>Follow a request from admission to decode, then see what the KV manager keeps alive. Filled in from the last race.</p>
      </div>
      <div class="chapter-actions">
        ${Object.keys(CHAPTERS).map((k, i) => `<button class="chapter-button${i === 0 ? ' is-active' : ''}" data-chapter="${k}">${k[0].toUpperCase() + k.slice(1)}</button>`).join('')}
      </div>
    </div>
    <p class="chapter-caption" id="chapter-caption">${CHAPTERS.admit.text}</p>

    <div class="engine-grid">
      <div class="panel engine-lanes chapter-focus">
        <div class="panel-heading">
          <div><div class="section-kicker">Scheduler</div><h3>Request lanes</h3></div>
          <div class="segmented-control" id="lane-side" aria-label="Side">
            <button class="segmented-button is-active" data-lane="quanta">Quanta</button>
            <button class="segmented-button" data-lane="naive">Naive</button>
          </div>
        </div>
        <div class="lane-list" id="lane-list"><div class="empty-result"><span class="empty-icon">${icon('info', 16)}</span><span>Run a race to see each request’s lane.</span></div></div>
        <div class="lane-legend"><span><i class="legend-dot dot-queued"></i>Waiting (queue + prefill)</span><span><i class="legend-dot dot-decode"></i>Decoding</span></div>
      </div>

      <div class="panel kv-panel">
        <div class="panel-heading">
          <div><div class="section-kicker">KV manager</div><h3>Block residency</h3></div>
          <span class="engine-state">Computed from the race</span>
        </div>
        <div class="kv-grid" id="kv-grid">${'<span class="kv-block"></span>'.repeat(POOL_BLOCKS)}</div>
        <div class="kv-summary"><span><i class="legend-dot dot-prefill"></i><span id="kv-legend">Shared blocks, stored once</span></span><strong id="kv-ref">Refcount —</strong></div>
        <div class="kv-note" id="kv-note">Blocks the prompts occupy in the ${POOL_BLOCKS}-block pool, from this race’s own prompt sizes.</div>
      </div>

      <div class="panel event-panel">
        <div class="panel-heading">
          <div><div class="section-kicker">Observability</div><h3>Scheduler counters</h3></div>
          <span class="engine-state">Quanta side</span>
        </div>
        <div class="event-list" id="event-list"><div class="kv-note">Run a race to see the counters.</div></div>
        <p class="kv-note">The order of these events needs a scheduler trace hook, which is not built yet.</p>
        <a class="drill-link" href="${repoLink('docs/phase4.md')}" target="_blank" rel="noreferrer">Open the Phase 4 write-up ${icon('arrow', 15)}</a>
      </div>
    </div>
  </section>`
}

const blocks = (tokens) => Math.ceil(tokens / BLOCK)

function renderLanes(data, which) {
  const side = data[which]
  // One axis for both sides, so switching between them keeps the lengths comparable.
  const end = Math.max(data.naive.wall_ms, data.quanta.wall_ms, 1)
  $('#lane-list').innerHTML = side.users
    .map((u, i) => {
      const wait = (u.first_ms / end) * 100
      const run = u.tokens > 0 ? ((u.done_ms - u.first_ms) / end) * 100 : 0
      return `<div class="lane-row"><span>U${i + 1}</span><div class="lane-track"><i class="lane-queued" style="width:${wait}%"></i><i class="lane-decode" style="width:${run}%"></i></div></div>`
    })
    .join('')
}

function renderBlocks(data) {
  const users = data.quanta.users
  const shared = Math.floor((data.shared_tokens || 0) / BLOCK) // whole blocks only
  const without = users.reduce((n, u) => n + blocks(u.prompt_tokens), 0)
  const withSharing = shared + users.reduce((n, u) => n + blocks(Math.max(u.prompt_tokens - shared * BLOCK, 0)), 0)

  const cells = $$('#kv-grid .kv-block')
  cells.forEach((c, i) => {
    c.classList.toggle('shared', i < shared)
    c.classList.toggle('private', i >= shared && i < withSharing)
  })
  $('#kv-legend').textContent = shared ? `${shared} shared blocks, stored once` : 'No shared blocks'
  $('#kv-ref').textContent = shared ? `Refcount up to ${users.length}` : 'Refcount —'
  $('#kv-note').textContent =
    `Prompts alone take ${withSharing} of ${POOL_BLOCKS} blocks with sharing, against ${without} without it` +
    (without > POOL_BLOCKS ? ' (more than the pool holds).' : '.')
}

function renderEvents(data) {
  const p = data.quanta.prefix
  const pre = data.quanta.preemption
  const rows = [
    ['event-green', `${p.Lookups} admissions`, 'requests the scheduler let into the batch'],
    ['event-blue', `${p.Hits} prefix hits`, `${p.HitTokens} prompt tokens skipped by forking cached blocks`],
    ['event-yellow', `${pre.Preempted} preemptions`, `${pre.RecomputedTokens} tokens recomputed`],
    ['event-coral', `${p.Evicted} cached prefixes evicted`, 'holder sequences, least recently used first'],
  ]
  $('#event-list').innerHTML = rows
    .map(([tone, title, note]) => `<div class="event-row"><span class="event-dot ${tone}"></span><div><strong>${title}</strong><small>${note}</small></div></div>`)
    .join('')
}

export function init() {
  let data = null
  let which = 'quanta'

  document.addEventListener('race:done', (e) => {
    data = e.detail
    renderLanes(data, which)
    renderBlocks(data)
    renderEvents(data)
  })

  $$('#lane-side button').forEach((b) =>
    b.addEventListener('click', () => {
      which = b.dataset.lane
      $$('#lane-side button').forEach((x) => x.classList.toggle('is-active', x === b))
      if (data) renderLanes(data, which)
    }),
  )

  $$('.chapter-button').forEach((b) =>
    b.addEventListener('click', () => {
      const chapter = CHAPTERS[b.dataset.chapter]
      $$('.chapter-button').forEach((x) => x.classList.toggle('is-active', x === b))
      $$('.engine-grid .panel').forEach((p) => p.classList.remove('chapter-focus'))
      $(chapter.panel).classList.add('chapter-focus')
      $('#chapter-caption').textContent = chapter.text
    }),
  )
}
