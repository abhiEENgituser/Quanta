// Everything the page asks of the outside world. Paths are relative, so the
// page works at the server's root, behind the dev proxy, or under a sub-path.

async function post(path, body, signal) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) throw new Error((await res.text()).trim() || res.statusText)
  return res.json()
}

// What the server behind this page can do: { race, sim }. null when there is
// no server at all (a static copy of the page).
export async function health() {
  try {
    const res = await fetch('api/health', { signal: AbortSignal.timeout(1500) })
    return res.ok ? await res.json() : null
  } catch {
    return null
  }
}

export const runRace = (body) => post('api/race', body)
export const runSim = (params, signal) => post('api/sim', params, signal)

// The headline cards, each citing the committed result it comes from.
export async function headline() {
  const res = await fetch('headline.json')
  if (!res.ok) throw new Error('headline.json: ' + res.status)
  return (await res.json()).cards
}

// A race saved earlier (web/public/recorded-race.json), for a page with no
// server. null if there is none.
export async function recordedRace() {
  try {
    const res = await fetch('recorded-race.json')
    return res.ok ? await res.json() : null
  } catch {
    return null
  }
}
