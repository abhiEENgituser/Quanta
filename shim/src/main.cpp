#include "llama.h"
#include <nlohmann/json.hpp>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using json = nlohmann::json;
using namespace std;
// Safety cap: prevents malicious/corrupt length prefixes from exhausting memory
static const uint32_t MAX_FRAME = 8u * 1024 * 1024;

// ---------------------------------------------------------------------------
// 1. Network Helpers
// Sockets can return partial data on read/write. We loop until ALL bytes arrive.
// Frame format: [4-byte payload size] + [JSON payload string]
// ---------------------------------------------------------------------------
static bool rw_exact(int fd, void* buf, size_t n, bool is_write) {
    char* p = static_cast<char*>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = is_write ? write(fd, p + done, n - done) : read(fd, p + done, n - done);
        if (r == 0) return false;      // Socket closed by peer
        if (r < 0) {
            if (errno == EINTR) continue; // Retry if interrupted by OS signal
            return false;
        }
        done += r;
    }
    return true;
}

// Reads the 4-byte size header first, then reads the exact JSON body
static bool read_frame(int fd, string& body) {
    uint32_t len = 0;
    if (!rw_exact(fd, &len, 4, false) || len > MAX_FRAME) return false;
    body.resize(len);
    return len == 0 || rw_exact(fd, &body[0], len, false);
}

// Sends the 4-byte size header first, then sends the JSON text
static bool write_frame(int fd, const string& body) {
    uint32_t len = static_cast<uint32_t>(body.size());
    return rw_exact(fd, &len, 4, true) && (len == 0 || rw_exact(fd, (void*)body.data(), len, true));
}

// Base64 helper: LLM token pieces can be raw partial UTF-8 bytes that break JSON strings
static string base64_encode(const uint8_t* data, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t a = data[i], b = (i + 1 < len) ? data[i + 1] : 0, c = (i + 2 < len) ? data[i + 2] : 0;
        uint32_t triple = (a << 16) | (b << 8) | c;
        out.push_back(tbl[(triple >> 18) & 0x3f]);
        out.push_back(tbl[(triple >> 12) & 0x3f]);
        out.push_back((i + 1 < len) ? tbl[(triple >> 6) & 0x3f] : '=');
        out.push_back((i + 2 < len) ? tbl[triple & 0x3f] : '=');
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. Engine State
// Tracks position and the next token to emit for each independent sequence
// ---------------------------------------------------------------------------
struct seq_state {
    llama_pos   next_pos    = 0;     // Next token position index in the KV cache
    llama_token pending     = -1;    // Already sampled token waiting to be returned
    bool        has_pending = false; 
    bool        prefilled   = false; // Has this sequence ingested its prompt?
};

// A swapped-out sequence: its KV as llama.cpp serialises it, plus the state llama.cpp doesn't
// keep for us (position, the already-sampled token waiting to be returned)
struct swapped {
    vector<uint8_t> kv;
    seq_state       st;
    llama_pos       tokens = 0; // positions the KV covers, for the caller's accounting
};

struct engine {
    llama_model*                      model  = nullptr;
    const llama_vocab*                vocab  = nullptr;
    llama_context*                    ctx    = nullptr;
    llama_sampler*                    smpl   = nullptr;
    llama_batch                       batch  = {};
    int                               n_ctx  = 2048; // Total context length across all sequences
    int                               n_seqs = 1;    // Max concurrent conversation streams
    bool                              ignore_eos = false; // Benchmarking: never finish, output length = max_tokens
    bool                              unified    = false; // One KV pool shared by all seqs (-U); fork needs it
    unordered_map<llama_seq_id, seq_state> seqs; // Per-stream state tracker
    unordered_map<int64_t, swapped>        swaps; // Swapped-out sequences, by handle
    int64_t                                next_handle = 1;
};

static int64_t micros_since(chrono::steady_clock::time_point t0) {
    return chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - t0).count();
}

static json err_json(const string& msg) { return {{"ok", false}, {"error", msg}}; }

// llama_decode failure: pass the raw code through. 1 = no KV slot (recoverable by freeing
// memory), negative = fatal. Go needs the difference; the message alone can't tell it.
static json decode_err(const string& msg, int32_t rc) {
    json err = err_json(msg);
    err["decode_rc"] = rc;
    return err;
}

// Converts an integer token ID back into human-readable raw text bytes
static bool get_token_piece(const engine& eng, llama_token tok, string& out) {
    char buf[256];
    int32_t n = llama_token_to_piece(eng.vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) return false;
    out.assign(buf, n);
    return true;
}

// ---------------------------------------------------------------------------
// 3. Command Handlers
// ---------------------------------------------------------------------------

// "tokenize": converts plain text string -> vector of token IDs without touching KV memory
static json handle_tokenize(const engine& eng, const json& req) {
    // Empty text is valid (returns [] or just BOS); only a missing or non-string field is an error
    if (!req.contains("text")) return err_json("text missing");
    string text = req["text"].get<string>(); // throws on non-string -> caught in dispatch -> ok:false
    bool add_special = req.value("add_special", true);

    vector<llama_token> toks(text.size() + 16);
    int32_t n = llama_tokenize(eng.vocab, text.c_str(), text.size(), toks.data(), toks.size(), add_special, true);
    if (n < 0) { // Buffer was too small, resize to needed capacity (-n) and retry
        toks.resize(-n);
        n = llama_tokenize(eng.vocab, text.c_str(), text.size(), toks.data(), toks.size(), add_special, true);
    }
    toks.resize(n);
    return {{"ok", true}, {"tokens", toks}};
}

// "prefill": ingest all prompt tokens into the KV cache for a single sequence
static json handle_prefill(engine& eng, const json& req) {
    llama_seq_id seq = req.value("seq", -1);
    if (seq < 0 || seq >= eng.n_seqs) return err_json("seq out of range");

    vector<llama_token> toks = req.value("tokens", vector<llama_token>{});
    if (toks.empty()) return err_json("tokens empty");

    llama_pos start_pos = req.value("start_pos", 0);
    if (start_pos < 0) return err_json("start_pos must be >= 0"); // llama.cpp won't check it for us
    // Per-SEQUENCE capacity n_ctx_seq: n_ctx/-q when split; all of n_ctx when unified, where a pool
    // shared with other seqs can still run out first — that surfaces as decode rc 1, writing nothing
    if (start_pos + (llama_pos)toks.size() > (llama_pos)llama_n_ctx_seq(eng.ctx)) return err_json("exceeds per-seq ctx");

    // Build the prefill batch
    eng.batch.n_tokens = toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        eng.batch.token[i]     = toks[i];
        eng.batch.pos[i]       = start_pos + i;
        eng.batch.n_seq_id[i]  = 1;
        eng.batch.seq_id[i][0] = seq;
        eng.batch.logits[i]    = false; // Don't calculate probabilities for past tokens
    }
    eng.batch.logits[toks.size() - 1] = true; // ONLY compute logits for the final prompt token

    // Run forward pass to fill KV cache
    int32_t rc = llama_decode(eng.ctx, eng.batch);
    if (rc != 0) return decode_err("llama_decode failed during prefill", rc);

    // IMPORTANT: Sample IMMEDIATELY. Next decode call for ANY sequence wipes out these logits!
    seq_state& st = eng.seqs[seq];
    st.next_pos    = start_pos + toks.size();
    st.prefilled   = true;
    st.pending     = llama_sampler_sample(eng.smpl, eng.ctx, toks.size() - 1);
    st.has_pending = true;
    return {{"ok", true}};
}

// "step": advance active sequences by 1 token in parallel
static json handle_step(engine& eng, const json& req) {
    vector<llama_seq_id> active = req.value("active", vector<llama_seq_id>{});
    if (active.empty()) return err_json("active list is empty");

    // Validate everything before mutating anything: prompt prefilled, token ready, room left
    for (llama_seq_id seq : active) {
        if (!eng.seqs.count(seq) || !eng.seqs[seq].has_pending)
            return err_json("seq not prefilled or missing pending token: " + to_string(seq));
        if (eng.seqs[seq].next_pos >= (llama_pos)llama_n_ctx_seq(eng.ctx))
            return err_json("seq would exceed per-seq ctx: " + to_string(seq));
    }

    // Snapshot for rollback: STEP A consumes pending tokens before the decode can fail. On rc 1
    // (no KV slot) llama.cpp has written nothing, so restoring this makes the whole step a no-op
    // the caller can retry after freeing memory
    vector<pair<llama_seq_id, seq_state>> saved;
    for (llama_seq_id seq : active) saved.push_back({seq, eng.seqs[seq]});

    json out_tokens = json::array();
    eng.batch.n_tokens = 0;
    vector<pair<llama_seq_id, int32_t>> owners;

    // STEP A: Emit the previously sampled tokens to the caller
    // And pack non-finished tokens into the next combined batch
    for (llama_seq_id seq : active) {
        seq_state& st = eng.seqs[seq];
        llama_token tok = st.pending;
        st.has_pending = false;

        string bytes;
        get_token_piece(eng, tok, bytes);
        // End-of-generation reached? With -E the EOG token is fed back like any other: decode cost
        // doesn't depend on what the token says, and a fixed output length is what a benchmark needs
        bool finished = !eng.ignore_eos && llama_vocab_is_eog(eng.vocab, tok);

        out_tokens.push_back({
            {"seq", seq}, {"id", tok},
            {"piece_b64", base64_encode((const uint8_t*)bytes.data(), bytes.size())},
            {"finished", finished}
        });

        if (finished) continue; // If sequence stopped, do not queue it for next decode

        // Assign a slot in the unified multi-sequence batch
        int32_t slot = eng.batch.n_tokens++;
        eng.batch.token[slot]     = tok;
        eng.batch.pos[slot]       = st.next_pos++;
        eng.batch.n_seq_id[slot]  = 1;
        eng.batch.seq_id[slot][0] = seq;
        eng.batch.logits[slot]    = true; // We need logits to predict the next word
        owners.push_back({seq, slot});
    }

    // STEP B: Run forward pass for all active tokens together, then sample next tokens
    if (eng.batch.n_tokens > 0) {
        int32_t rc = llama_decode(eng.ctx, eng.batch);
        if (rc != 0) {
            for (auto& [seq, st] : saved) eng.seqs[seq] = st;
            return decode_err("llama_decode failed during step", rc);
        }

        // Sample each sequence's NEXT token from its specific slot while logits are fresh
        for (auto& [seq, slot] : owners) {
            eng.seqs[seq].pending     = llama_sampler_sample(eng.smpl, eng.ctx, slot);
            eng.seqs[seq].has_pending = true;
        }
    }

    return {{"ok", true}, {"tokens", out_tokens}};
}

// "evict": delete a sequence's KV memory when a conversation finishes or is reset
static json handle_evict(engine& eng, const json& req) {
    llama_seq_id seq = req.value("seq", -1);
    if (seq < 0 || seq >= eng.n_seqs) return err_json("invalid seq");
    llama_pos p0 = req.value("p0", 0), p1 = req.value("p1", -1);

    // Free KV cache range [p0, p1) for this sequence ID
    bool removed = llama_memory_seq_rm(llama_get_memory(eng.ctx), seq, p0, p1);
    if (removed && p0 <= 0 && p1 < 0) eng.seqs.erase(seq); // Erase tracking if entirely cleared
    return {{"ok", true}, {"removed", removed}};
}

// "pos_range": what the KV cache ACTUALLY holds for a sequence (-1/-1 = empty).
// Go keeps its own accounting; this is how it checks that accounting against reality.
static json handle_pos_range(engine& eng, const json& req) {
    llama_seq_id seq = req.value("seq", -1);
    if (seq < 0 || seq >= eng.n_seqs) return err_json("invalid seq");

    llama_memory_t mem = llama_get_memory(eng.ctx);
    return {{"ok", true}, {"min", llama_memory_seq_pos_min(mem, seq)}, {"max", llama_memory_seq_pos_max(mem, seq)}};
}

// "fork": dst shares src's cached positions [0, n) — prefix sharing. In a unified cache seq_cp
// just tags the existing cells with dst's id: no data moves, both read the same K/V. In a split
// cache it copies whole streams and ASSERTS (aborts the process) on a partial range, so refuse
static json handle_fork(engine& eng, const json& req) {
    if (!eng.unified) return err_json("fork needs a unified KV cache (start the shim with -U)");
    llama_seq_id src = req.value("src", -1), dst = req.value("dst", -1);
    if (src < 0 || src >= eng.n_seqs || dst < 0 || dst >= eng.n_seqs) return err_json("seq out of range");
    if (src == dst) return err_json("src == dst");
    llama_pos n = req.value("n", 0);

    // Only a prefix: K/V at position p is valid only after exactly the tokens before p
    llama_memory_t mem = llama_get_memory(eng.ctx);
    if (llama_memory_seq_pos_min(mem, src) != 0 || n < 1 || n > llama_memory_seq_pos_max(mem, src) + 1)
        return err_json("n must be within src's cached prefix");
    if (llama_memory_seq_pos_max(mem, dst) != -1) return err_json("dst not empty (evict first)");

    llama_memory_seq_cp(mem, src, dst, 0, n);
    // Cached but no logits: dst must prefill at least one more token (start_pos n) before a step
    seq_state st;
    st.next_pos = n;
    eng.seqs[dst] = st;
    return {{"ok", true}};
}

// "swap_out": copy a sequence's KV into a shim-side buffer and free its cells. The bytes never
// cross the socket (a few MB would swamp the timing): the caller gets a handle to swap back in
static json handle_swap_out(engine& eng, const json& req) {
    auto t0 = chrono::steady_clock::now();
    llama_seq_id seq = req.value("seq", -1);
    if (seq < 0 || seq >= eng.n_seqs) return err_json("invalid seq");
    auto it = eng.seqs.find(seq);
    if (it == eng.seqs.end() || !it->second.has_pending) return err_json("seq not prefilled: " + to_string(seq));

    llama_memory_t mem = llama_get_memory(eng.ctx);
    if (llama_memory_seq_pos_min(mem, seq) != 0) return err_json("swap needs the sequence's cache to start at position 0");

    swapped sw;
    sw.st     = it->second;
    sw.tokens = llama_memory_seq_pos_max(mem, seq) + 1;
    sw.kv.resize(llama_state_seq_get_size(eng.ctx, seq));
    size_t n = llama_state_seq_get_data(eng.ctx, sw.kv.data(), sw.kv.size(), seq);
    if (n != sw.kv.size()) return err_json("llama_state_seq_get_data wrote " + to_string(n) + " of " + to_string(sw.kv.size()));

    llama_memory_seq_rm(mem, seq, 0, -1); // The cells are free from here on
    eng.seqs.erase(seq);

    int64_t h = eng.next_handle++;
    json out = {{"ok", true}, {"handle", h}, {"bytes", sw.kv.size()}, {"tokens", sw.tokens}};
    eng.swaps[h] = move(sw);
    out["us"] = micros_since(t0);
    return out;
}

// "swap_in": restore a swapped-out sequence into an EMPTY seq id (any id: cells are re-placed
// wherever llama.cpp finds room). Failure keeps the handle, so it can be retried after freeing memory
static json handle_swap_in(engine& eng, const json& req) {
    auto t0 = chrono::steady_clock::now();
    llama_seq_id seq = req.value("seq", -1);
    if (seq < 0 || seq >= eng.n_seqs) return err_json("invalid seq");
    auto it = eng.swaps.find(req.value("handle", (int64_t)-1));
    if (it == eng.swaps.end()) return err_json("unknown swap handle");
    llama_memory_t mem = llama_get_memory(eng.ctx);
    if (llama_memory_seq_pos_max(mem, seq) != -1) return err_json("seq not empty (evict first)");

    swapped& sw = it->second;
    if (llama_state_seq_set_data(eng.ctx, sw.kv.data(), sw.kv.size(), seq) == 0)
        return err_json("llama_state_seq_set_data failed (no room, or a bad buffer)");

    eng.seqs[seq] = sw.st; // Position and the pending token: the next step emits what was due
    json out = {{"ok", true}, {"bytes", sw.kv.size()}, {"tokens", sw.tokens}};
    eng.swaps.erase(it);
    out["us"] = micros_since(t0);
    return out;
}

// "swap_drop": forget a swapped-out sequence (its request was cancelled) and free the buffer
static json handle_swap_drop(engine& eng, const json& req) {
    return {{"ok", true}, {"dropped", eng.swaps.erase(req.value("handle", (int64_t)-1)) > 0}};
}

// "info": the engine's actual shape, as llama.cpp configured it (n_ctx is padded up from -c)
static json handle_info(engine& eng) {
    return {{"ok", true}, {"n_ctx", llama_n_ctx(eng.ctx)}, {"n_ctx_seq", llama_n_ctx_seq(eng.ctx)},
            {"n_seq_max", eng.n_seqs}, {"unified", eng.unified}};
}

// Route JSON request to proper handler function based on the "op" field
static json dispatch(engine& eng, const string& body) {
    try {
        json req = json::parse(body);
        string op = req.value("op", "");
        if (op == "tokenize")  return handle_tokenize(eng, req);
        if (op == "prefill")   return handle_prefill(eng, req);
        if (op == "step")      return handle_step(eng, req);
        if (op == "evict")     return handle_evict(eng, req);
        if (op == "pos_range") return handle_pos_range(eng, req);
        if (op == "fork")      return handle_fork(eng, req);
        if (op == "swap_out")  return handle_swap_out(eng, req);
        if (op == "swap_in")   return handle_swap_in(eng, req);
        if (op == "swap_drop") return handle_swap_drop(eng, req);
        if (op == "info")      return handle_info(eng);
        if (op == "echo")     { req["ok"] = true; return req; }
        return err_json("unknown op: " + op);
    } catch (const exception& e) {
        return err_json(e.what());
    }
}

// ---------------------------------------------------------------------------
// 4. Server Entry Point (CLI args, model setup, and socket listen loop)
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    string model_path, sock_path = "/tmp/quanta.sock";
    int n_ctx = 2048, n_seqs = 1, n_threads = 0; // 0 threads = llama.cpp default (4)
    bool ignore_eos = false, unified = false;

    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-s" && i + 1 < argc) sock_path = argv[++i];
        else if (a == "-c" && i + 1 < argc) n_ctx = stoi(argv[++i]);
        else if (a == "-q" && i + 1 < argc) n_seqs = stoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) n_threads = stoi(argv[++i]);
        else if (a == "-E") ignore_eos = true;
        else if (a == "-U") unified = true;
        else { fprintf(stderr, "unknown or incomplete flag: %s\n", a.c_str()); return 1; } // never ignore a flag silently
    }
    if (model_path.empty() || n_ctx <= 0 || n_seqs < 1 || n_threads < 0) {
        fprintf(stderr, "usage: quanta_shim -m model.gguf [-s sock] [-c n_ctx] [-q n_seqs] [-t threads] [-E ignore eos] [-U unified kv]\n");
        return 1;
    }

    // Ignore SIGPIPE so the server doesn't crash if the client abruptly disconnects
    signal(SIGPIPE, SIG_IGN);
    llama_backend_init();

    // Initialize model, context, greedy sampler, and pre-allocated batch
    engine eng;
    eng.n_ctx = n_ctx;
    eng.n_seqs = n_seqs;
    eng.ignore_eos = ignore_eos;
    eng.unified = unified;
    eng.model = llama_model_load_from_file(model_path.c_str(), llama_model_default_params());
    if (!eng.model) return 1;

    eng.vocab = llama_model_get_vocab(eng.model);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_seq_max = n_seqs;   // Up to n_seqs concurrent sequences...
    cparams.kv_unified = unified; // ...each with its own n_ctx/n_seqs partition, or all sharing one n_ctx pool
    if (n_threads > 0) {
        cparams.n_threads       = n_threads; // decode pool (one token per sequence)
        cparams.n_threads_batch = n_threads; // prefill pool (many tokens at once)
    }
    eng.ctx = llama_init_from_model(eng.model, cparams);
    if (!eng.ctx) return 1;

    eng.smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(eng.smpl, llama_sampler_init_greedy());
    eng.batch = llama_batch_init(n_ctx, 0, 1);

    // Bind and listen on local Unix domain socket
    sockaddr_un addr{};
    // sun_path is 108 bytes: strncpy would silently truncate a longer path and bind somewhere else
    if (sock_path.size() >= sizeof(addr.sun_path)) { fprintf(stderr, "socket path too long (max %zu): %s\n", sizeof(addr.sun_path) - 1, sock_path.c_str()); return 1; }
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    unlink(sock_path.c_str()); // Remove leftover socket file if program crashed earlier

    // Any failure here must exit loudly: an unbound socket makes accept() fail forever (100% CPU spin)
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0)                                             { perror("socket"); return 1; }
    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind");   return 1; }
    if (listen(srv, 1) < 0)                                  { perror("listen"); return 1; } // Single-client queue

    fprintf(stderr, "quanta_shim: listening on %s (threads=%d, seqs=%d, n_ctx=%d, n_ctx_seq=%u, ignore_eos=%d, unified=%d)\n",
            sock_path.c_str(), cparams.n_threads, n_seqs, n_ctx, llama_n_ctx_seq(eng.ctx), ignore_eos, unified);

    // Accept loop: process one client request at a time synchronously
    while (true) {
        int conn = accept(srv, nullptr, nullptr);
        if (conn < 0) continue;
        string body;
        while (read_frame(conn, body)) {
            if (!write_frame(conn, dispatch(eng, body).dump())) break;
        }
        close(conn);
    }

    unlink(sock_path.c_str());
    return 0;
}