// Boot: ask what the server can do, load the headline cards, assemble the
// page from its sections, then wire each section.
import './styles/base.css'
import './styles/app.css'
import { health, headline } from './api.js'
import { shellHtml, initShell, setBackend } from './shell.js'
import * as overview from './sections/overview.js'
import * as race from './sections/race.js'
import * as engine from './sections/engine.js'
import * as proof from './sections/proof.js'

async function boot() {
  const app = document.querySelector('#app')

  // Both fail soft: a static copy has no server, and the page still renders.
  const [backend, cards] = await Promise.all([health(), headline().catch(() => [])])
  const ctx = { backend, cards }

  app.innerHTML = shellHtml([overview.html(ctx), race.html(ctx), engine.html(ctx), proof.html(ctx)].join(''))
  setBackend(backend)
  initShell()
  overview.init(ctx)
  race.init(ctx)
  engine.init(ctx)
}

boot()
