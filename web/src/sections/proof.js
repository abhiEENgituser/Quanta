// Proof and architecture: where every number comes from, where Quanta does not
// win, and which file implements each box. No JavaScript behaviour needed:
// it is all links.
import { icon } from '../icons.js'
import { esc, repoLink } from '../format.js'

const LIMITS = [
  {
    title: 'A burst delays the first word',
    text: 'When many users arrive at once, each admission’s prefill runs before the next decode step, so the others wait for it. Steady arrivals were measured separately (see the first-word card).',
    link: 'docs/phase4.md',
  },
  {
    title: 'No shared prompt, no cache gain',
    text: 'The prefix cache needs a prefix to share. The Trivia template shows it: batching helps, the cache adds nothing.',
    link: 'docs/memory.md',
  },
  {
    title: 'Recompute is not bit-exact',
    text: 'A preempted request is recomputed through a different kernel path, so its text can split from the original at a near-tie. Fork, prefix hit and swap are bit-exact.',
    link: 'docs/memory.md',
  },
  {
    title: 'The simulator is a model',
    text: 'It is fitted to this machine and checked against the real engine. It prices a cache hit about a quarter too high; docs/costmodel.md shows where else it is off.',
    link: 'docs/costmodel.md',
  },
]

// The boxes of the system, in request order, with the code behind each.
const ARCHITECTURE = [
  { name: 'Clients', owner: 'ours', path: 'cmd/quanta-bench/' },
  { name: 'API', owner: 'ours', path: 'internal/api/' },
  { name: 'Scheduler', owner: 'ours', path: 'internal/sched/' },
  { name: 'KV manager', owner: 'ours', path: 'internal/kv/' },
  { name: 'Shim', owner: 'ours', path: 'shim/src/main.cpp' },
  { name: 'llama.cpp', owner: 'llama', href: 'https://github.com/ggml-org/llama.cpp' },
]

export function html({ cards }) {
  const proof = cards
    .map(
      (c) => `
      <div class="proof-row">
        <div class="proof-icon ${c.badge === 'measured' ? 'green-icon' : 'yellow-icon'}">${icon(c.badge === 'measured' ? 'check' : 'info', 19)}</div>
        <div><h3>${esc(c.title)}: ${esc(c.value)}</h3><p>${esc(c.badge)} · ${esc(c.source)}</p></div>
        <a href="${repoLink(c.source)}" target="_blank" rel="noreferrer" aria-label="Open ${esc(c.source)}">${icon('external', 16)}</a>
      </div>`,
    )
    .join('')

  const limits = LIMITS.map(
    (l) => `
      <div class="proof-row">
        <div class="proof-icon yellow-icon">${icon('info', 19)}</div>
        <div><h3>${esc(l.title)}</h3><p>${esc(l.text)}</p></div>
        <a href="${repoLink(l.link)}" target="_blank" rel="noreferrer" aria-label="Open ${esc(l.link)}">${icon('arrow', 16)}</a>
      </div>`,
  ).join('')

  const nodes = ARCHITECTURE.map((n) => {
    const href = n.href || repoLink(n.path)
    const small = n.owner === 'ours' ? 'ours' : 'dependency'
    return `<a class="architecture-node ${n.owner === 'ours' ? 'ours-node' : 'llama-node'}" href="${href}" target="_blank" rel="noreferrer"><span>${n.name}</span><small>${small}</small></a>`
  }).join('<span class="flow-arrow">→</span>')

  return `
  <div class="proof-layout section-anchor" id="proof" data-section="Docs">
    <section class="panel proof-panel">
      <div class="section-kicker">Show your work</div>
      <h2>Proof, not promises.</h2>
      <p class="proof-lede">Every figure on this page cites a committed file, the live engine or the simulator. Click one to open its source.</p>
      <h3 class="proof-group">Results</h3>${proof}
      <h3 class="proof-group">Where Quanta does not win</h3>${limits}
    </section>

    <section class="panel architecture-panel">
      <div class="panel-heading">
        <div><div class="section-kicker">System map</div><h2>${icon('layers', 20)} Architecture</h2></div>
        <div class="ownership-legend"><span><i class="ownership-dot ours"></i>Ours</span><span><i class="ownership-dot llama"></i>llama.cpp</span></div>
      </div>
      <div class="architecture-flow">${nodes}</div>
      <div class="architecture-note">Each box links to its code. llama.cpp does the matrix maths; everything above it, deciding which request runs, where its memory lives and what is reused, is ours.</div>
      <div class="architecture-note expert-block">The scheduler sees the engine only through <a class="inline-link" href="${repoLink('internal/engine/backend.go')}" target="_blank" rel="noreferrer">engine.Backend</a>. That one interface is why the simulator and the real engine run the same scheduler code.</div>
    </section>
  </div>`
}
