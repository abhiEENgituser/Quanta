// The frame around the sections: sidebar, topbar, theme, Simple/Expert, and
// presenter mode. Sections themselves live in their own modules.
import { icon } from './icons.js'
import { $, $$, REPO, remember } from './format.js'
import { NOTES } from './notes.js'

export function shellHtml(content) {
  return `
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <span class="brand-mark">${icon('logo', 23)}</span>
        <span>Quanta</span>
      </div>
      <div class="sidebar-label">Control plane</div>
      <nav class="nav-list" aria-label="Main navigation">
        <a class="nav-item is-active" href="#overview" data-target="overview">${icon('overview')}<span>Overview</span></a>
        <a class="nav-item" href="#race" data-target="race">${icon('race')}<span>Race</span></a>
        <a class="nav-item" href="#engine" data-target="engine">${icon('engine')}<span>Engine</span></a>
        <a class="nav-item" href="#proof" data-target="proof">${icon('docs')}<span>Docs</span></a>
      </nav>
      <div class="sidebar-bottom">
        <div class="sidebar-note"><span class="live-dot" id="conn-dot"></span><span id="conn-text">Checking engine…</span></div>
        <a class="repo-link" href="${REPO}" target="_blank" rel="noreferrer"><span>View repository</span>${icon('external', 15)}</a>
      </div>
    </aside>

    <main class="main-content">
      <header class="topbar">
        <div class="breadcrumbs"><span>Quanta</span><span class="crumb-divider">/</span><span id="current-section">Overview</span></div>
        <div class="topbar-actions">
          <div class="segmented-control mode-control" aria-label="Display mode">
            <button class="segmented-button is-active" data-mode="simple">Simple</button>
            <button class="segmented-button" data-mode="expert">Expert</button>
          </div>
          <button class="icon-button theme-button" id="theme-toggle" aria-label="Switch theme"></button>
          <button class="outline-button presenter-button" id="presenter-toggle">${icon('play', 15)}<span>Presenter mode</span></button>
        </div>
      </header>
      <div class="content-wrap">${content}</div>
    </main>

    <aside class="presenter-drawer" id="presenter-drawer" aria-hidden="true">
      <div class="drawer-top">
        <div><span class="section-kicker">Presenter mode</span><h2 id="notes-title">Walk the story.</h2></div>
        <button class="icon-button" id="presenter-close" aria-label="Close presenter mode">×</button>
      </div>
      <div id="notes-body"></div>
      <div class="keyboard-hint">${icon('keyboard', 18)} <span>Arrow keys move between sections. Esc closes.</span></div>
    </aside>
    <div class="drawer-scrim" id="drawer-scrim"></div>
  </div>`
}

// setBackend shows what the server behind the page can do.
export function setBackend(backend) {
  const dot = $('#conn-dot')
  const text = $('#conn-text')
  if (backend) {
    text.textContent = backend.sim ? 'Live engine + simulator' : 'Live engine'
  } else {
    dot.classList.add('is-off')
    text.textContent = 'Static copy: recorded data'
  }
}

export function initShell() {
  initTheme()
  initMode()
  initSections()
  initPresenter()
}

function initTheme() {
  const button = $('#theme-toggle')
  const apply = (theme) => {
    document.documentElement.dataset.theme = theme
    // The icon shows the theme a click switches to.
    button.innerHTML = icon(theme === 'light' ? 'moon' : 'sun')
    remember('quanta-theme', theme)
  }
  const stored = remember('quanta-theme')
  apply(stored || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'))
  button.addEventListener('click', () => apply(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'))
}

function initMode() {
  const apply = (mode) => {
    $$('[data-mode]').forEach((b) => b.classList.toggle('is-active', b.dataset.mode === mode))
    document.body.classList.toggle('expert-mode', mode === 'expert')
    remember('quanta-mode', mode)
  }
  apply(remember('quanta-mode') === 'expert' ? 'expert' : 'simple')
  $$('[data-mode]').forEach((b) => b.addEventListener('click', () => apply(b.dataset.mode)))
}

// Sections are every [data-section] element, in page order. The one nearest
// the top of the screen is "current": it names the breadcrumb, lights the
// nav, and picks the presenter notes.
const order = []
let cursor = 0

function setCurrent(id) {
  const section = $(`#${id}`)
  if (!section) return
  cursor = Math.max(0, order.indexOf(id))
  $('#current-section').textContent = section.dataset.section
  // The simulator sits inside the Overview page, so Overview stays lit.
  $$('.nav-item').forEach((item) => item.classList.toggle('is-active', item.dataset.target === (id === 'simulation' ? 'overview' : id)))
  renderNotes(id)
}

function initSections() {
  const sections = $$('[data-section]')
  order.push(...sections.map((s) => s.id))
  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0]
      if (visible) setCurrent(visible.target.id)
    },
    { rootMargin: '-20% 0px -65% 0px', threshold: [0.1, 0.4, 0.8] },
  )
  sections.forEach((s) => observer.observe(s))
  $$('.nav-item').forEach((item) => item.addEventListener('click', () => setCurrent(item.dataset.target)))
  renderNotes(order[0])
}

function renderNotes(id) {
  const notes = NOTES[id]
  if (!notes) return
  $('#notes-title').textContent = notes.title
  $('#notes-body').innerHTML = notes.points
    .map((p, i) => `<div class="presenter-note"><span class="note-number">0${i + 1}</span><div><p>${p}</p></div></div>`)
    .join('')
}

function initPresenter() {
  const drawer = $('#presenter-drawer')
  const scrim = $('#drawer-scrim')
  const toggle = (open) => {
    drawer.classList.toggle('is-open', open)
    scrim.classList.toggle('is-visible', open)
    drawer.setAttribute('aria-hidden', String(!open))
    document.body.classList.toggle('presenter-open', open)
  }
  $('#presenter-toggle').addEventListener('click', () => toggle(true))
  $('#presenter-close').addEventListener('click', () => toggle(false))
  scrim.addEventListener('click', () => toggle(false))

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') toggle(false)
    if (!document.body.classList.contains('presenter-open')) return
    if (event.target.matches('input, textarea, select')) return // arrows belong to the control
    const forward = ['ArrowDown', 'ArrowRight'].includes(event.key)
    const back = ['ArrowUp', 'ArrowLeft'].includes(event.key)
    if (!forward && !back) return
    event.preventDefault()
    cursor = Math.min(Math.max(cursor + (forward ? 1 : -1), 0), order.length - 1)
    $(`#${order[cursor]}`).scrollIntoView({ behavior: 'smooth', block: 'start' })
  })
}
