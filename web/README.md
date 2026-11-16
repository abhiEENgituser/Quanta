# Quanta web

The demo page: headline results, a live simulator, a live race on the real
model, a look inside the engine, and the proof. Plain JavaScript modules built
with Vite. No framework.

## Run it

```
# once, and after any change to the page: builds the server, the simulator and the page
make demo-build

# from the repo root: the shim, then the demo server (see cmd/quanta-demo/main.go)
taskset -c 0-2 ./shim/build/quanta_shim -m models/qwen2.5-0.5b-q4km.gguf -s /tmp/quanta-demo.sock -t 3 -q 12 -c 2048 -U
taskset -c 3 ./bench/bin/quanta-demo -socket /tmp/quanta-demo.sock
```

Open http://127.0.0.1:8090. While editing the page, `npm run dev` in `web/`
serves it with hot reload and forwards `/api` to the demo server on 8090.

## Layout

```
web/
  index.html            one page, one script
  vite.config.js        dev proxy for /api, relative base for hosting
  public/
    headline.json       the headline cards: value, source file, measured|simulated
    recorded-race.json  (optional) a saved race, for a copy with no server
  src/
    main.js             boot: ask the server what it can do, build, wire
    shell.js            sidebar, topbar, theme, Simple/Expert, presenter mode
    notes.js            speaker notes, one set per section
    api.js              every fetch the page makes
    templates.js        the race's prompt templates
    format.js icons.js  small helpers
    sections/
      overview.js       hero, headline cards, simulator (waterfall + sliders)
      race.js           the live race and its replay
      engine.js         lanes, KV blocks and counters from the last race
      proof.js          sources, limits, architecture
    styles/
      base.css          the design: tokens, layout, components
      app.css           what the wiring adds on top
```

## What talks to what

| Page | Server | Source |
|---|---|---|
| headline cards | static file | `public/headline.json`, each card cites a committed result |
| simulator | `POST /api/sim` | `quanta-sim`, four runs per change, deterministic |
| race | `POST /api/race` | the real model: naive first, then Quanta, each alone |
| status | `GET /api/health` | which of the above this server can do |

With no server (a static copy), the simulator is off and the race replays
`public/recorded-race.json`. To make one: run a race, press **Save race**,
move the file there, and rebuild.

## Rules the page keeps

- No invented numbers. A figure comes from a committed file, the live engine
  or the simulator, and says which.
- The baseline is "naive serving", never "llama.cpp".
- Each race side ran alone; the replay only puts them on one clock.
- The answer-identity check is shown as returned, including when answers split.
