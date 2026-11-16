export const REPO = 'https://github.com/abhiEENgituser/Quanta/'

// A link to a file (or, with a trailing slash, a folder) in the repository.
export function repoLink(path) {
  return REPO + (path.endsWith('/') ? 'tree/main/' : 'blob/main/') + path
}

export function fmtMs(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms) + ' ms'
}

export function median(xs) {
  if (!xs.length) return 0
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

// Escapes text for use inside an HTML template string.
export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c])
}

export function lines(text) {
  return text.split('\n').map((s) => s.trim()).filter(Boolean)
}

// Short helpers so section modules read like markup, not DOM calls.
export const $ = (selector, root = document) => root.querySelector(selector)
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)]

// Storage can be missing or blocked (private windows); the page must not care.
export function remember(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key)
    localStorage.setItem(key, value)
  } catch {
    return null
  }
}
