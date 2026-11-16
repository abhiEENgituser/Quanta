// Speaker notes, one set per section. The presenter drawer shows the notes of
// the section on screen. Nothing here is a number: every figure on the page
// cites its own source, and a note that quoted one would go stale.

export const NOTES = {
  overview: {
    title: 'The claim',
    points: [
      'Same model, same CPU, served two ways. Everything here is about the serving layer, not the model.',
      'Click a card: each one names the committed file it comes from. “Measured” is the real engine; “simulated” is our simulator, calibrated on the real engine.',
      'If asked how far to trust the simulator: it is validated against the real engine, and docs/costmodel.md shows where it is off.',
    ],
  },
  simulation: {
    title: 'What each feature buys',
    points: [
      'Move one slider at a time. Read the bars left to right: each adds one feature to the one before.',
      'Try the presets. A tight pool shows why memory policy matters; “nothing shared” shows the prefix cache buying nothing.',
      'Under a roomy pool the memory policy changes little. That is a real result, and worth saying before anyone finds it.',
    ],
  },
  race: {
    title: 'The live race',
    points: [
      'Pick a template and run it. The model is real; each side ran alone on this machine, one after the other. The replay only puts them on one clock.',
      'Point at the answer check. If the answers split, say why: batched and one-at-a-time decoding round floats differently, so a near-tie can flip. Same model, not the same bits.',
      'Be upfront about the burst: all users arrive at once, so each admission’s prefill delays the first word of the others. Steady arrivals look different.',
    ],
  },
  engine: {
    title: 'Inside the engine',
    points: [
      'The lanes come from the last race: a request waits, then decodes one token per step alongside the others.',
      'The block panel is computed from the race’s own prompt sizes: how many KV blocks the prompts need with sharing and without.',
      'Use the chapters to walk the four mechanisms: admit, share, preempt, evict. The per-event timeline needs a scheduler trace hook that is not built yet. Say so.',
    ],
  },
  proof: {
    title: 'Proof and limits',
    points: [
      'Every figure links to a committed file. The write-up is docs/phase4.md.',
      'Lead with the limits: the burst first-word wait, no gain when nothing is shared, and recompute is not bit-exact.',
      'The architecture strip is colour-coded by ownership: our code, and llama.cpp underneath. Every box links to the code.',
    ],
  },
}
