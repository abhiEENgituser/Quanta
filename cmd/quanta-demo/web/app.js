// The demo page. It does three things: shows the headline numbers, sends one
// race to the server, and replays the recorded token times on one clock.
// No framework, no build step.

const REPO = "https://github.com/abhiEENgituser/Quanta/";

// Each template is a shared system prompt plus questions. Users get the
// questions in turn. The trivia template has no system prompt on purpose: it
// is the case where nothing can be shared and only batching helps.
const TEMPLATES = {
  support: {
    title: "Store support bot",
    blurb: "A long policy every customer shares. The prefix cache's best case.",
    system: `You are the support assistant for Northwind Outfitters, an online shop for hiking and camping gear. Answer in at most three sentences, politely and directly, using only the policy below. If the policy does not cover a question, say so and suggest support@northwind.example. Never promise a refund or a date that the policy does not give.

Returns: items can be returned within 30 days of delivery. They must be unused, in original packaging, with tags attached. Opened consumables (food, fuel, water filters) cannot be returned unless defective. Sale items are final sale. Return shipping is free for defective items; otherwise it costs $6.95, taken from the refund. Refunds go back to the original payment method within 5 to 7 business days after the warehouse receives the return.

Exchanges: size and colour exchanges are free within 30 days. The new item ships after the original is scanned at the warehouse.

Shipping: standard shipping takes 3 to 5 business days and is free on orders over $50. Express takes 1 to 2 business days and costs $14.95. We ship to the United States and Canada. An order can be changed or cancelled within one hour of being placed; after that it ships as placed.

Warranty: tents, packs and sleeping bags have a lifetime warranty against defects in materials and workmanship. Stoves and electronics have a two-year warranty. Damage from misuse, fire or normal wear is not covered.`,
    questions: [
      "I bought a sleeping bag 12 days ago and it is unopened. Can I return it?",
      "Can I return a water filter I already used?",
      "How long does shipping take to Canada?",
      "My stove stopped igniting after a month. What are my options?",
      "I ordered a tent in medium but I need large. Can I exchange it?",
      "Is express shipping worth it for a $30 order?",
      "I placed an order three hours ago. Can I still change the address?",
      "Does the warranty cover a tent that was left in a fire?",
    ],
  },
  tutor: {
    title: "Python tutor",
    blurb: "A short shared persona and a few rules.",
    system: "You are a patient Python tutor. Explain the idea in plain English first, then show one short code example. Keep the whole answer under 120 words. Use modern Python 3.12 idioms. If a question is not about Python, say so in one sentence and steer back to Python.",
    questions: [
      "What is the difference between a list and a tuple?",
      "How do I read a file line by line?",
      "Why does my for loop skip the last element?",
      "What does a generator do?",
      "How do I sort a dictionary by its values?",
      "What is a virtual environment for?",
      "When should I use a dataclass?",
      "How do I catch an exception and keep going?",
    ],
  },
  travel: {
    title: "Travel guide",
    blurb: "Shared facts about one city, then a question per traveller.",
    system: "You are a travel guide for Lisbon. Facts you may use: tram 28 runs through Alfama and Graça; the city is built on seven hills; the best pastéis de nata are eaten warm from a bakery such as Manteigaria; trains to Sintra leave from Rossio station and take about 40 minutes; the best months are April to June and September to October. Be warm and concise: at most four sentences.",
    questions: [
      "I have one day in Lisbon. What should I see?",
      "Is tram 28 worth the queue?",
      "How do I get to Sintra?",
      "Where can I get a good pastel de nata?",
      "Is Lisbon walkable?",
      "What should I wear in October?",
      "Is it safe to walk around at night?",
      "What is one local food to try besides custard tarts?",
    ],
  },
  trivia: {
    title: "Quick trivia",
    blurb: "No shared prompt at all. Nothing can be cached, so only batching helps. The honest case.",
    system: "",
    questions: [
      "What is the capital of Australia?",
      "How many bones are in the adult human body?",
      "Which planet has the most known moons?",
      "Who wrote Pride and Prejudice?",
      "What gas do plants take in from the air?",
      "In which year did the Berlin Wall fall?",
      "What is the smallest prime number?",
      "Which is the largest ocean on Earth?",
    ],
  },
  custom: {
    title: "Your own",
    blurb: "Edit the prompt below and race it. Give users a shared system prompt to see the cache work.",
    system: "You are a helpful assistant. Answer in two sentences.",
    questions: [
      "What is a KV cache in one sentence?",
      "Why does batching help a server?",
      "What is time to first token?",
    ],
  },
};

const $ = (id) => document.getElementById(id);
let last = null; // the most recent race, for Replay
let raf = 0;

function fmtMs(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms";
}
function lines(text) {
  return text.split("\n").map((s) => s.trim()).filter(Boolean);
}
function median(xs) {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function status(text) {
  $("status").textContent = text;
}

// ---- headline: every figure cites the committed result it comes from --------

async function loadHeadline() {
  const box = $("headline");
  try {
    const h = await (await fetch("headline.json")).json();
    for (const c of h.cards) {
      const a = document.createElement("a");
      a.className = "card";
      a.target = "_blank";
      a.rel = "noopener";
      // A trailing slash means a folder: link the tree, not a file.
      const kind = c.source.endsWith("/") ? "tree/main/" : "blob/main/";
      a.href = REPO + kind + c.source;

      const v = document.createElement("div");
      v.className = "value";
      v.textContent = c.value;
      const t = document.createElement("div");
      t.className = "text";
      t.textContent = c.label;
      const m = document.createElement("div");
      m.className = "meta";
      const b = document.createElement("span");
      b.className = "badge " + c.badge;
      b.textContent = c.badge === "measured" ? "● measured, real engine" : "● simulated";
      const src = document.createElement("span");
      src.textContent = "  " + c.source;
      m.append(b, src);

      a.append(v, t, m);
      box.append(a);
    }
  } catch (e) {
    box.textContent = "Headline numbers could not be loaded: " + e.message;
  }
}

// ---- setup -------------------------------------------------------------------

function pick(id) {
  const t = TEMPLATES[id];
  for (const b of document.querySelectorAll(".tab")) {
    b.classList.toggle("on", b.dataset.id === id);
  }
  $("blurb").textContent = t.blurb;
  $("system").value = t.system;
  $("questions").value = t.questions.join("\n");
}

function renderTabs() {
  const box = $("templates");
  for (const [id, t] of Object.entries(TEMPLATES)) {
    const b = document.createElement("button");
    b.className = "tab";
    b.dataset.id = id;
    b.textContent = t.title;
    b.onclick = () => pick(id);
    box.append(b);
  }
}

function setBusy(busy) {
  $("run").disabled = busy;
  $("run").textContent = busy ? "Racing…" : "Run the race";
}

async function run() {
  const questions = lines($("questions").value);
  if (!questions.length) {
    status("Add at least one question.");
    return;
  }
  const users = Number($("users").value);
  const share = $("share").checked;
  setBusy(true);
  status("Racing on the real model. Naive goes first, then Quanta. Each side gets the whole machine, so this takes a little while.");
  try {
    const res = await fetch("/api/race", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system: $("system").value.trim(),
        questions,
        users,
        share_system: share,
      }),
    });
    if (!res.ok) throw new Error((await res.text()).trim());
    last = await res.json();
  } catch (e) {
    status("The race did not run: " + e.message);
    setBusy(false);
    return;
  }
  setBusy(false);
  const sys = last.shared_tokens
    ? `${last.shared_tokens} system tokens, shared by every user`
    : "no shared system prompt, so nothing can be shared";
  status(`${sys}. Answers are capped at ${last.max_tokens} tokens.`);
  show(last);
}

// ---- race view ---------------------------------------------------------------

function show(d) {
  $("race").hidden = false;
  build("naive", d.naive);
  build("quanta", d.quanta);
  verdict(d);
  checkLine(d);
  replay(d);
  $("race").scrollIntoView({ behavior: "smooth", block: "start" });
}

// build makes one card per user. The text is filled in by paint() on each frame.
function build(lane, side) {
  const grid = $(lane + "-users");
  grid.innerHTML = "";
  side.users.forEach((u, i) => {
    const card = document.createElement("div");
    card.className = "user";
    card.id = `${lane}-u${i}`;

    const head = document.createElement("div");
    head.className = "head";
    const who = document.createElement("span");
    who.textContent = `User ${i + 1} · ${u.prompt_tokens} prompt tokens`;
    const state = document.createElement("span");
    state.className = "state";
    head.append(who, state);

    const text = document.createElement("div");
    text.className = "text";
    card.append(head, text);
    grid.append(card);
  });

  if (side.name === "naive") {
    $("naive-cache").textContent = "off";
  } else {
    const p = side.prefix;
    const pct = p.PromptTokens ? Math.round((100 * p.HitTokens) / p.PromptTokens) : 0;
    $("quanta-cache").textContent = `${pct}% of prompt`;
  }
  $(lane + "-done").textContent = `0 / ${side.users.length}`;
}

// paint draws one side at time t (ms since the race began).
function paint(lane, side, t) {
  let tokens = 0;
  let answered = 0;
  side.users.forEach((u, i) => {
    let text = "";
    let seen = 0;
    for (const k of u.stream) {
      if (k.ms > t) break;
      text += k.text;
      seen++;
    }
    tokens += seen;

    const card = $(`${lane}-u${i}`);
    card.querySelector(".text").textContent = text;

    // Replay can jump back to zero, so every state is set, never just added.
    const finished = u.tokens > 0 && t >= u.done_ms;
    const writing = u.tokens > 0 && t >= u.first_ms && !finished;
    let state;
    if (u.tokens === 0) {
      state = "no answer";
    } else if (finished) {
      answered++;
      state = `done in ${fmtMs(u.done_ms)}` + (u.finish === "length" ? " · cut at cap" : "");
    } else if (writing) {
      state = `first word ${fmtMs(u.first_ms)}`;
    } else {
      state = "waiting for first word";
    }
    card.classList.toggle("writing", writing);
    card.classList.toggle("done", finished);
    card.querySelector(".state").textContent = state;
  });

  const elapsed = Math.min(Math.max(t, 0), side.wall_ms);
  $(lane + "-time").textContent = fmtMs(elapsed);
  $(lane + "-done").textContent = `${answered} / ${side.users.length}`;
  // Rate over the side's own time: a finished side keeps its final rate while the other finishes.
  $(lane + "-tokens").textContent = elapsed > 0 ? `${Math.round((tokens * 1000) / elapsed)}/s` : "0/s";
}

function replay(d) {
  cancelAnimationFrame(raf);
  const start = performance.now();
  const end = Math.max(d.naive.wall_ms, d.quanta.wall_ms);
  const frame = (now) => {
    const t = Math.max(0, now - start);
    paint("naive", d.naive, t);
    paint("quanta", d.quanta, t);
    if (t < end + 300) raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);
}

// verdict states the result in one line. Where nothing was shared, it says so.
function verdict(d) {
  const n = d.naive.users.length;
  const ratio = d.naive.wall_ms / d.quanta.wall_ms;
  const speed = ratio >= 1 ? `${ratio.toFixed(1)}× sooner` : `${(1 / ratio).toFixed(1)}× later`;
  const first = (side) => median(side.users.map((u) => u.first_ms));
  let text =
    `Quanta answered all ${n} in ${fmtMs(d.quanta.wall_ms)}; naive took ${fmtMs(d.naive.wall_ms)}, ` +
    `${speed}. Median time to first word: ${fmtMs(first(d.quanta))} vs ${fmtMs(first(d.naive))}.`;
  if (d.quanta.prefix.HitTokens === 0) {
    text += " Nothing was shared in this prompt, so the gain is batching alone.";
  }
  $("verdict").textContent = text;
}

// checkLine is the answer-identity test: did both setups say the same thing?
function checkLine(d) {
  const c = d.check;
  if (c.same === c.users) {
    $("check").textContent = `✓ All ${c.users} answers match token for token on both sides.`;
    return;
  }
  const dv = c.diverge[0];
  $("check").textContent =
    `${c.same} of ${c.users} answers match. User ${dv.user + 1} splits at token ${dv.token}: ` +
    "batched and one-at-a-time decoding round floats differently, so a near-tie can flip. " +
    "Same model, not the same bits.";
}

// ---- start -------------------------------------------------------------------

renderTabs();
pick("support");
loadHeadline();

$("users").addEventListener("input", () => {
  $("usersOut").textContent = $("users").value;
});
$("run").addEventListener("click", run);
$("replay").addEventListener("click", () => {
  if (last) replay(last);
});
