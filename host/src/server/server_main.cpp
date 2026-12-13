// TritFabric — tritfabric_server.exe: OpenAI-compatible HTTP server on the TritFabric engine.
//
//   tritfabric_server [--model <gguf>] [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--alias NAME]
//                     [--n-ctx 65536] [--threads 6] [--threads-prefill 12] [--chunk 512] [--spec-ngram K]
//                     [--reasoning-effort off|low|high|xhigh] [--temp T] [--top-p P] [--top-k K] [--loop-guard N]
//                     [--cache-dir DIR] [--cache-max-gb G] [--cache-min-tokens N] [--cache-save-new N]
//                     [--ram-checkpoints N] [--no-prefault] [--no-lock-weights] [--no-warm-ple] [--fast-math]
//                     [--priority high|normal] [--log-file PATH] [--dump-dir DIR]
//                     [--mmproj <gguf>] [--image-max-tokens N] [--image-min-tokens N] [--image-cache-mb M]
//                     [--fpga | --fpga-mock ...]            (the tritfabric CLI's --fpga* options)
//
// Endpoints: POST /v1/chat/completions (streaming or not, tools, reasoning_content, image_url content parts
// with --mmproj), GET /v1/models, GET /health, GET /stats, POST /admin/shutdown (loopback only).
//
// One model, one sequence: the engine holds a single conversation state (full Q8 KV + f32 GDN state), so
// requests are served one at a time in arrival order. What makes that workable for a chat / agent client
// is prefix reuse, in three layers (a request recomputes only what none of them covers):
//
//   1. live state     the new prompt extends the tokens the engine already holds: only the tail is prefilled;
//   2. RAM checkpoints the KV / indexer caches are append-only, so the sequence can be cut back for free, but
//                     the recurrent state (GDN, conv, PLE history: 63 MiB) cannot be un-applied. A copy of it
//                     is kept at the end of each of the last --ram-checkpoints prompts; a request that
//                     shares the prompt but not the generated turn (reasoning dropped by the client, a
//                     regenerated or edited answer) rewinds to it;
//   3. disk snapshots PrefixCache (prefix_cache.hpp): the end of the system block (effort + tools + system
//                     prompt) of every setup seen, the conversation the engine leaves when another one
//                     arrives, and a branch point where a prompt parts from a cached one after a long shared
//                     opening (it can only be written while the prefill passes it: the recurrent state exists
//                     at no other time). Bounded by --cache-max-gb, least recently used entries are deleted
//                     first.
//
// Decoding samples from the model's own distribution (temperature / top-k / top-p, defaults per reasoning effort in
// sampling.hpp; temperature 0 = greedy) and keeps the WP-1.5 n-gram speculation: K drafts are
// verified in one B = K + 1 batch with B = 1 numerics per row, a draft is kept when the token chosen from
// its row equals it, so the output distribution is exactly that of token-by-token decoding. A response that
// circles (one block of tokens written over and over), or whose reasoning copies a previous agent turn, is stopped
// by the loop guard (loop_guard.hpp), which never touches the logits.
#include <windows.h>
#include <io.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chat_template.hpp"
#include "http.hpp"
#include "json.hpp"
#include "loop_guard.hpp"
#include "prefix_cache.hpp"
#include "sampling.hpp"
#include "vision_service.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/fpga_session.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/speculative.hpp"
#include "tritfabric/tokenizer.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "runs/oracle"
#endif

using namespace tritfabric;
using namespace tritfabric::srv;
namespace fs = std::filesystem;

namespace {

constexpr const char* kDefaultModel = "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf";
constexpr size_t NV = static_cast<size_t>(cfg::N_VOCAB);
// a disk snapshot is restored only when it saves at least this many tokens over what RAM offers
constexpr int32_t kDiskMargin = 256;
// A branch-point snapshot is written at the last multiple of this many tokens inside the shared opening, not at
// the exact token where two prompts part: prompts that part within a few tokens of each other (a working
// directory, a date) then share one point, at the price of recomputing less than this many tokens after it.
constexpr int32_t kBranchGrid = 256;

struct Options {
    std::string model = kDefaultModel;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;
    std::string alias = "aitherzeal-35b";
    int n_ctx = 65536;
    int threads = 6;
    int threads_prefill = 12;
    int chunk = 512;
    int spec_k = 3;
    Effort effort = Effort::High;
    double temp = -1, top_p = -1;  // < 0: the default of the request's effort (sampling.hpp)
    int top_k = -1;
    double presence_penalty = 0, frequency_penalty = 0;
    int loop_guard = kLoopAnswerTokens;  // loop_guard.hpp; 0 = off
    std::string cache_dir = "runs/server-cache";
    double cache_gb = 8.0;
    int cache_min_tokens = 1024;  // shortest prefix worth a disk snapshot
    int cache_save_new = 4096;    // a prompt that needed this many new tokens is saved right after its prefill
    int ram_checkpoints = 3;
    bool prefault = true;
    bool warm_ple = true;
    bool lock_weights = true;
    bool fast_math = false;
    bool high_priority = true;
    std::string log_file;
    std::string dump_dir;
    // image input (vision_service.hpp): the model's vision projector; empty = a text-only server
    std::string mmproj;
    int image_min_tokens = 16, image_max_tokens = 1024;
    int image_cache_mb = 128;
    fpga::FpgaCliOptions fpga;
};

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void logf(const char* fmt, ...) {
    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    std::strftime(stamp, sizeof(stamp), "%H:%M:%S", &tm);
    std::printf("[%s] ", stamp);
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
}

void usage() {
    std::fprintf(stderr,
                 "usage: tritfabric_server [--model <gguf>] [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--alias NAME]\n"
                 "                         [--n-ctx 65536] [--threads 6] [--threads-prefill 12] [--chunk 512] [--spec-ngram K=3]\n"
                 "                         [--reasoning-effort off|low|high|xhigh] [--temp T] [--top-p P] [--top-k K] [--loop-guard N=1024]\n"
                 "                         [--cache-dir DIR] [--cache-max-gb G=8] [--cache-min-tokens N=1024] [--cache-save-new N=4096]\n"
                 "                         [--ram-checkpoints N=3] [--no-prefault] [--no-lock-weights] [--no-warm-ple] [--fast-math]\n"
                 "                         [--priority high|normal] [--log-file PATH] [--dump-dir DIR]\n"
                 "                         [--mmproj <gguf>] [--image-max-tokens N=1024] [--image-min-tokens N=16] [--image-cache-mb M=128]\n"
                 "                         [--fpga | --fpga-mock | --fpga-mock-dsp ...]\n"
                 "  --host:             listen address (127.0.0.1 = this machine only; 0.0.0.0 = every interface, set --api-key)\n"
                 "  --api-key:          require 'Authorization: Bearer KEY' on every endpoint except /health\n"
                 "  --alias:            model id reported by /v1/models (requests may name any model; a ':off', ':low', ':high'\n"
                 "                      or ':xhigh' suffix selects the reasoning effort)\n"
                 "  --threads / --threads-prefill / --priority: decode threads (6 = one per physical core of the i7-5820K), prefill\n"
                 "                      threads (12) and the process priority class (high). Measured on the dev box, which runs other\n"
                 "                      services: 6 threads at high priority decode at ~21 tok/s and leave 6 logical CPUs to everything\n"
                 "                      else; 12 decode threads add ~10 %% at high priority and collapse to ~5 tok/s at normal priority\n"
                 "                      (a preempted thread stalls the spin-barrier pool); prefill runs 2.5x faster on 12 threads\n"
                 "  --n-ctx:            context window in tokens (multiple of 4; 65536 keeps 0.77 GiB of Q8 KV, 131072 1.54 GiB)\n"
                 "  --spec-ngram K:     lossless n-gram speculation with up to K drafts per step (0 = off)\n"
                 "  --reasoning-effort: effort of requests that do not ask for one (default high)\n"
                 "  --temp/--top-p/--top-k: sampling of requests that do not set their own, for every reasoning effort (--temp 0 =\n"
                 "                      greedy). Default: thinking efforts temp 0.6 with the GGUF's top-p / top-k (0.95 / 20), effort\n"
                 "                      off temp 0.7 top-p 0.8. The GGUF's own temp 1.0 is the BF16 base model's value and costs this\n"
                 "                      ternary model accuracy (docs/server.md)\n"
                 "  --presence-penalty P / --frequency-penalty F: OpenAI penalties of requests that do not set their own (default 0 = off):\n"
                 "                      a token generated earlier in the response loses P once and F per occurrence from its logit\n"
                 "  --loop-guard N:     ends a response that circles: once its last N tokens are one block of tokens repeated back to back (at\n"
                 "                      least 4 times), an answer or tool call stops there with finish_reason length; a reasoning block is\n"
                 "                      closed after N / 4 such tokens, or with a note after 48 tokens copied from a previous agent turn,\n"
                 "                      and the model goes on to its answer. 0 = off; a request's \"loop_guard\" field overrides it\n"
                 "  --cache-max-gb:     disk budget of the prefix snapshot cache; least recently used entries are deleted\n"
                 "                      first (0 = no disk cache)\n"
                 "  --cache-min-tokens: shortest prefix that is worth a disk snapshot; also how far ahead of the restored prefix the\n"
                 "                      point where a prompt parts from a cached one must be to get a snapshot of its own\n"
                 "  --cache-save-new:   a prompt that needed at least N newly computed tokens is saved right after its prefill\n"
                 "  --ram-checkpoints:  recurrent-state checkpoints kept in RAM (63 MiB each; 0 = none)\n"
                 "  --no-prefault:      do not read the hot weights (trunk, lm_head, routed experts: ~10.4 GiB) into memory at startup\n"
                 "  --no-lock-weights:  read them but do not pin them in RAM (VirtualLock)\n"
                 "  --no-warm-ple:      do not read the 13 GiB PLE n-gram table into the OS file cache in the background after\n"
                 "                      startup (without it every new n-gram costs 16 disk seeks: ~3 tok/s from an HDD). Skipped\n"
                 "                      automatically when the machine's RAM cannot hold the whole model file\n"
                 "  --log-file PATH:    append stdout / stderr to PATH (for a server started without a console)\n"
                 "  --dump-dir DIR:     debugging: write every request body (<id>.request.json) and the raw generated text with\n"
                 "                      its control tokens (<id>.output.txt) to DIR. Prompts are stored in clear text\n"
                 "  --mmproj PATH:      image input: the model's vision projector (mmproj-Qwen4-35B-A3B-Q8_0.gguf or -F16.gguf). Requests\n"
                 "                      may then carry image_url content parts (data: URLs). Nothing of it is loaded before the first\n"
                 "                      image; without the option images are refused with a 400\n"
                 "  --image-max-tokens: an image larger than N tokens (one per 32 x 32 pixels) is scaled down to N. 1024 keeps a\n"
                 "                      1280 x 800 screenshot at full size (~15 s for the vision tower plus ~11 s of prefill on the dev\n"
                 "                      box); the projector's own limit is 4096\n"
                 "  --image-min-tokens: a smaller image is scaled up to N tokens (default and minimum 16)\n"
                 "  --image-cache-mb:   embeddings of recently encoded images kept in RAM (2 MiB per 256 tokens; 0 = only the last)\n");
    std::fprintf(stderr, "%s", fpga::fpga_options_usage());
}

bool parse_int(const char* s, int& out) {
    char* e = nullptr;
    const long v = std::strtol(s, &e, 10);
    if (!s[0] || *e) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_double(const char* s, double& out) {
    char* e = nullptr;
    const double v = std::strtod(s, &e);
    if (!s[0] || *e) return false;
    out = v;
    return true;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        try {
            if (fpga::parse_fpga_option(argc, argv, i, o.fpga)) continue;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return false;
        }
        bool ok = true;
        if (a == "--model" && (v = next())) o.model = v;
        else if (a == "--host" && (v = next())) o.host = v;
        else if (a == "--port" && (v = next())) ok = parse_int(v, o.port);
        else if (a == "--api-key" && (v = next())) o.api_key = v;
        else if (a == "--alias" && (v = next())) o.alias = v;
        else if (a == "--n-ctx" && (v = next())) ok = parse_int(v, o.n_ctx);
        else if (a == "--threads" && (v = next())) ok = parse_int(v, o.threads);
        else if (a == "--threads-prefill" && (v = next())) ok = parse_int(v, o.threads_prefill);
        else if (a == "--chunk" && (v = next())) ok = parse_int(v, o.chunk);
        else if (a == "--spec-ngram" && (v = next())) ok = parse_int(v, o.spec_k);
        else if (a == "--reasoning-effort" && (v = next())) ok = parse_effort(v, o.effort);
        else if (a == "--temp" && (v = next())) ok = parse_double(v, o.temp);
        else if (a == "--top-p" && (v = next())) ok = parse_double(v, o.top_p);
        else if (a == "--top-k" && (v = next())) ok = parse_int(v, o.top_k);
        else if (a == "--presence-penalty" && (v = next())) ok = parse_double(v, o.presence_penalty);
        else if (a == "--frequency-penalty" && (v = next())) ok = parse_double(v, o.frequency_penalty);
        else if (a == "--loop-guard" && (v = next())) ok = parse_int(v, o.loop_guard);
        else if (a == "--cache-dir" && (v = next())) o.cache_dir = v;
        else if (a == "--cache-max-gb" && (v = next())) ok = parse_double(v, o.cache_gb);
        else if (a == "--cache-min-tokens" && (v = next())) ok = parse_int(v, o.cache_min_tokens);
        else if (a == "--cache-save-new" && (v = next())) ok = parse_int(v, o.cache_save_new);
        else if (a == "--ram-checkpoints" && (v = next())) ok = parse_int(v, o.ram_checkpoints);
        else if (a == "--no-prefault") o.prefault = false;
        else if (a == "--no-warm-ple") o.warm_ple = false;
        else if (a == "--no-lock-weights") o.lock_weights = false;
        else if (a == "--fast-math") o.fast_math = true;
        else if (a == "--priority" && (v = next())) o.high_priority = std::string(v) == "high";
        else if (a == "--log-file" && (v = next())) o.log_file = v;
        else if (a == "--dump-dir" && (v = next())) o.dump_dir = v;
        else if (a == "--mmproj" && (v = next())) o.mmproj = v;
        else if (a == "--image-max-tokens" && (v = next())) ok = parse_int(v, o.image_max_tokens);
        else if (a == "--image-min-tokens" && (v = next())) ok = parse_int(v, o.image_min_tokens);
        else if (a == "--image-cache-mb" && (v = next())) ok = parse_int(v, o.image_cache_mb);
        else if (a == "-h" || a == "--help") return false;
        else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", a.c_str());
            return false;
        }
        if (!ok) {
            std::fprintf(stderr, "bad value for %s: %s\n", a.c_str(), v ? v : "");
            return false;
        }
    }
    if (o.threads_prefill <= 0) o.threads_prefill = o.threads;
    o.threads_prefill = std::min(o.threads_prefill, 64);
    if (o.n_ctx < 256 || o.n_ctx % 4 != 0 || o.threads < 1 || o.chunk < 1 || o.spec_k < 0 || o.spec_k > 15 || o.port < 1 || o.port > 65535 ||
        o.cache_gb < 0 || o.cache_min_tokens < 1 || o.cache_save_new < 1 || o.ram_checkpoints < 0 || o.ram_checkpoints > 64 || o.loop_guard < 0) {
        std::fprintf(stderr, "invalid numeric option (n-ctx: multiple of 4, >= 256; spec-ngram K in 0..15; port 1..65535; loop-guard >= 0)\n");
        return false;
    }
    if (o.fpga.any_given && !o.fpga.active()) {
        std::fprintf(stderr, "--fpga-* options need --fpga (live board) or --fpga-mock\n");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Stop strings: releases answer text only once it can no longer be the start of a stop string
// ---------------------------------------------------------------------------------------------

class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const std::string& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return max_len_ > 0; }
    // Appends text; out receives what may be shown. Returns true when a stop string was reached.
    bool push(std::string_view text, std::string& out) {
        held_ += text;
        size_t hit = std::string::npos;
        for (const std::string& s : stops_)
            if (!s.empty()) hit = std::min(hit, held_.find(s));
        if (hit != std::string::npos) {
            out.append(held_, 0, hit);
            held_.clear();
            return true;
        }
        size_t cut = held_.size() > max_len_ - 1 ? held_.size() - (max_len_ - 1) : 0;
        while (cut > 0 && cut < held_.size() && (static_cast<unsigned char>(held_[cut]) & 0xC0) == 0x80) --cut;
        out.append(held_, 0, cut);
        held_.erase(0, cut);
        return false;
    }
    void finish(std::string& out) {
        out += held_;
        held_.clear();
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    std::string held_;
};

// ---------------------------------------------------------------------------------------------
// Engine session: model + engine + prefix reuse + decode loop (one request at a time)
// ---------------------------------------------------------------------------------------------

struct Cancelled {};  // thrown out of prefill when the client went away

struct PrefillReport {
    const char* source = "none";  // where the reused prefix came from: live | ram | disk | none
    int32_t reused = 0;           // prompt tokens not recomputed
    int32_t computed = 0;
    double ms = 0;                // restore + prefill
    double restore_ms = 0;
    int saved = 0;                // disk snapshots written by this request
    // images whose cells this request had to compute (an image inside the reused prefix costs nothing)
    int images = 0, images_encoded = 0;  // of them, run through the vision tower now (the rest: cached embeddings)
    int32_t image_tokens = 0;
    double vision_ms = 0;         // decode + resize + tower, part of ms
};

struct GenReport {
    int n_emitted = 0;
    double ms = 0;
    int steps_b1 = 0, steps_verify = 0;
    int64_t drafted = 0, accepted = 0;
    const char* finish = "stop";  // stop | length | cancelled
    // loop guard (loop_guard.hpp): generated tokens at which it closed a circling reasoning block / ended the response (0 = it did not)
    int loop_closed_at = 0, loop_stopped_at = 0;
    int loop_copy_at = 0;         // ... at which it closed a reasoning block that copies a previous turn
    std::string profile;          // the three most expensive op buckets, ms per engine step
};

class Session {
public:
    explicit Session(const Options& o);
    ~Session();
    // Reads the PLE n-gram table into the OS file cache on a background thread (see --no-warm-ple).
    void start_warmup();

    const Tokenizer& tok() const { return *tok_; }
    const Options& opt() const { return o_; }
    const SamplerParams& default_sampling(Effort e) const { return sampling_.of(e); }
    std::timed_mutex& mutex() { return mu_; }
    bool fpga() const { return fsess_ != nullptr; }
    VisionService* vision() { return vision_.get(); }  // nullptr: a text-only server
    std::string describe() const;

    // Brings the engine to the end of prompt, reusing every prefix it can. alive() is polled between prefill
    // pieces (false -> Cancelled); progress(done, total) after each piece. images: the request's pictures, in the
    // order of prompt.images' index (encoded only if their cells have to be computed).
    void prepare(const RenderedPrompt& prompt, std::span<const RequestImage> images, const std::function<bool()>& alive,
                 const std::function<void(int32_t, int32_t)>& progress, PrefillReport& rep);
    // Decodes from the prepared state. on_token returns false to stop (the token then counts as not emitted).
    // guard sees every emitted token and may close the reasoning block or end the response (loop_guard.hpp).
    GenReport generate(const SamplerParams& sp, uint64_t seed, int max_tokens, LoopGuard& guard, const std::function<bool(int32_t)>& on_token);
    // After any exception from prepare() / generate(): back to a defined empty state.
    void recover();
    // Shutdown: writes the conversation the engine holds to the disk cache (if it is worth it).
    void park(const char* why);

    double sample_temp() { return fsess_ ? fsess_->sample_temp() : 0.0; }
    PrefixCache::Stats cache_stats() const { return cache_->stats(); }
    int32_t n_past() const { return eng_->n_past(); }
    size_t ram_checkpoints() const { return ckpts_.size(); }

private:
    struct Checkpoint {
        int32_t pos = 0;
        std::vector<float> recurrent;
        std::vector<float> logits;
    };
    // the token ids the engine holds (image cells read as the image pad token)
    std::span<const int32_t> raw() const { return {eng_->state().tokens(), static_cast<size_t>(eng_->n_past())}; }
    // the same sequence as prefix-matching keys (StateCache::sequence_keys): the token ids themselves unless the
    // sequence holds images. The span is valid until the next call.
    std::span<const int32_t> live() const {
        if (!eng_->state().has_images()) return raw();
        eng_->state().sequence_keys(keys_);
        return keys_;
    }
    void restore(const Checkpoint& c);
    void checkpoint_here();
    void preload_hot_weights();
    void prefill(const RenderedPrompt& prompt, std::span<const RequestImage> images, int32_t to, const std::function<bool()>& alive,
                 const std::function<void(int32_t, int32_t)>& progress, int32_t total_from, PrefillReport& rep);
    bool save_disk(PrefixCache::Kind kind, const char* what);

    Options o_;
    std::unique_ptr<Qwen4Model> model_;
    std::unique_ptr<Tokenizer> tok_;
    std::unique_ptr<fpga::FpgaSession> fsess_;  // must outlive the engine
    std::unique_ptr<Qwen4Engine> eng_;
    std::unique_ptr<PrefixCache> cache_;
    std::unique_ptr<VisionService> vision_;  // --mmproj
    mutable std::vector<int32_t> keys_;      // live() of a sequence with images
    std::unique_ptr<spec::NgramDrafter> drafter_;
    std::vector<Checkpoint> ckpts_;  // ascending positions, all prefixes of the live sequence
    std::vector<float> logits_;      // logits row of position logits_pos_ - 1
    int32_t logits_pos_ = -1;        // n_past the row belongs to (-1 = none)
    SamplingDefaults sampling_;
    std::vector<uint8_t> penalty_exempt_;  // per token id: never penalized (Sampler)
    std::string model_path_;
    std::timed_mutex mu_;
    std::thread warm_thr_;
    std::atomic<bool> warm_stop_{false};
};

Session::Session(const Options& o) : o_(o) {
    model_path_ = o.model;
    if (model_path_ == kDefaultModel && !fs::exists(model_path_)) model_path_ = TRITFABRIC_MODEL_GGUF;
    double t0 = now_ms();
    model_ = std::make_unique<Qwen4Model>(model_path_);
    const uint64_t model_hash = model_fingerprint(*model_->gguf);
    tok_ = std::make_unique<Tokenizer>(*model_->gguf);
    const double load_ms = now_ms() - t0;

    SamplerParams gguf_sampling;
    gguf_sampling.temp = static_cast<double>(model_->gguf->get_f32("general.sampling.temp").value_or(1.0f));
    gguf_sampling.top_p = static_cast<double>(model_->gguf->get_f32("general.sampling.top_p").value_or(0.95f));
    gguf_sampling.top_k = model_->gguf->get_i32("general.sampling.top_k").value_or(20);
    sampling_ = make_sampling_defaults(gguf_sampling, o.temp, o.top_p, o.top_k);
    sampling_.thinking.presence_penalty = sampling_.off.presence_penalty = std::clamp(o.presence_penalty, -2.0, 2.0);
    sampling_.thinking.frequency_penalty = sampling_.off.frequency_penalty = std::clamp(o.frequency_penalty, -2.0, 2.0);
    // penalties never touch the template's control and tag tokens (anything that is not a normal vocabulary token)
    penalty_exempt_.resize(static_cast<size_t>(tok_->n_vocab()));
    for (int32_t i = 0; i < tok_->n_vocab(); ++i) penalty_exempt_[static_cast<size_t>(i)] = tok_->token_type(i) != 1;

    if (o.fpga.active()) {
        const double tf = now_ms();
        const fs::path hot = o.fpga.hotness.empty() ? fpga::default_hotness_path(TRITFABRIC_ORACLE_ROOT) : o.fpga.hotness;
        fpga::FpgaCliOptions fo = o.fpga;
        fo.fast_math = o.fast_math;
        fsess_ = std::make_unique<fpga::FpgaSession>(fo, *model_, model_path_, hot, std::max(o.threads, o.threads_prefill));
        logf("FPGA ready in %.0f ms: %s", now_ms() - tf, fsess_->describe().c_str());
    }

    EngineOptions eo;
    eo.max_ctx = o.n_ctx;
    eo.max_chunk = o.chunk;
    eo.max_logit_rows = 1;
    eo.max_verify = o.spec_k > 0 ? o.spec_k + 1 : 0;
    eo.n_threads = std::max(o.threads, o.threads_prefill);
    eo.fast_math = o.fast_math;
    eo.accel = fsess_ ? fsess_->accel() : nullptr;
    t0 = now_ms();
    eng_ = std::make_unique<Qwen4Engine>(*model_, eo);
    if (fsess_) fsess_->backend().set_pool(&eng_->pool());
    eng_->pool().set_active(o.threads);
    logf("model %s: mapped + tokenizer in %.0f ms, engine %.0f ms (state %.0f MiB incl. full Q8 KV %.0f MiB at n_ctx %d)",
         model_path_.c_str(), load_ms, now_ms() - t0, static_cast<double>(eng_->state_bytes()) / 1048576.0,
         static_cast<double>(eng_->state().kv_bytes()) / 1048576.0, o.n_ctx);

    if (o.prefault) preload_hot_weights();

    const uint64_t max_bytes = static_cast<uint64_t>(o.cache_gb * 1024.0 * 1024.0 * 1024.0);
    cache_ = std::make_unique<PrefixCache>(o.cache_dir, max_bytes, model_hash);
    if (cache_->enabled()) {
        const PrefixCache::Stats cs = cache_->stats();
        logf("prefix cache %s: %zu snapshots, %.2f of %.2f GiB", fs::absolute(cache_->dir()).string().c_str(), cs.entries,
             static_cast<double>(cs.bytes) / (1ull << 30), static_cast<double>(cs.max_bytes) / (1ull << 30));
    } else {
        logf("prefix cache: disk snapshots disabled (--cache-max-gb 0)");
    }
    drafter_ = std::make_unique<spec::NgramDrafter>(std::max(o.n_ctx, 64));

    if (!o.mmproj.empty()) {
        VisionOptions vo;
        vo.mmproj = o.mmproj;
        vo.limits.min_tokens = o.image_min_tokens;
        vo.limits.max_tokens = o.image_max_tokens;
        vo.cache_bytes = static_cast<size_t>(std::max(o.image_cache_mb, 0)) << 20;
        vision_ = std::make_unique<VisionService>(std::move(vo));
        logf("image input: %s", vision_->describe().c_str());
    } else {
        logf("image input: off (no --mmproj): image content parts are refused");
    }
}

// Every tensor except the PLE n-gram table (trunk, lm_head, embeddings, routed experts: ~10.4 GiB) is read by
// every token. Brings them into memory with large sequential reads and pins them there: left to demand paging,
// a cold start reads them through 12 threads' page faults (7 MB/s from an HDD, measured), and later file-cache
// pressure (the PLE table, snapshots) would evict them again.
void Session::preload_hot_weights() {
    const double t0 = now_ms();
    const TensorView* ple = model_->w.per_layer_token_embd;
    struct Range {
        uint8_t* p;
        size_t n;
    };
    std::vector<Range> ranges;  // file order, adjacent tensors merged
    uint64_t total = 0;
    for (const TensorView& t : model_->gguf->tensors()) {
        if (&t == ple || t.nbytes == 0) continue;
        auto* base = static_cast<uint8_t*>(const_cast<void*>(t.data));
        if (!ranges.empty() && ranges.back().p + ranges.back().n + 4096 >= base && base >= ranges.back().p)
            ranges.back().n = static_cast<size_t>(base - ranges.back().p) + static_cast<size_t>(t.nbytes);
        else
            ranges.push_back(Range{base, static_cast<size_t>(t.nbytes)});
        total += t.nbytes;
    }
    const size_t step = size_t{64} << 20;
    for (const Range& r : ranges)
        for (size_t off = 0; off < r.n; off += step) {
            WIN32_MEMORY_RANGE_ENTRY e{r.p + off, std::min(step, r.n - off)};
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
        }
    const double read_ms = now_ms() - t0;

    bool locked = o_.lock_weights;
    if (locked) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        SIZE_T ws_min = 0, ws_max = 0;
        DWORD flags = 0;
        GetProcessWorkingSetSizeEx(GetCurrentProcess(), &ws_min, &ws_max, &flags);
        const SIZE_T want_min = static_cast<SIZE_T>(total) + (SIZE_T{1} << 30);
        locked = ms.ullTotalPhys > total + (uint64_t{12} << 30) &&
                 SetProcessWorkingSetSizeEx(GetCurrentProcess(), want_min, std::max<SIZE_T>(ws_max, want_min + (SIZE_T{16} << 30)),
                                            QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE) != 0;
        for (size_t i = 0; locked && i < ranges.size(); ++i) locked = VirtualLock(ranges[i].p, ranges[i].n) != 0;
        if (!locked)
            for (const Range& r : ranges) VirtualUnlock(r.p, r.n);
    }
    if (!locked) {  // not pinned: at least map the pages into the working set
        std::vector<Range> pieces;
        for (const Range& r : ranges)
            for (size_t off = 0; off < r.n; off += size_t{4} << 20) pieces.push_back(Range{r.p + off, std::min<size_t>(size_t{4} << 20, r.n - off)});
        std::vector<uint64_t> sink(static_cast<size_t>(eng_->pool().n_threads()) * 8, 0);
        eng_->pool().parallel_for(static_cast<int64_t>(pieces.size()), [&](int64_t b0, int64_t e0, int tid) {
            uint64_t acc = 0;
            for (int64_t i = b0; i < e0; ++i)
                for (size_t off = 0; off < pieces[static_cast<size_t>(i)].n; off += 4096)
                    acc += static_cast<const volatile uint8_t*>(pieces[static_cast<size_t>(i)].p)[off];
            sink[static_cast<size_t>(tid) * 8] += acc;
        });
    }
    logf("hot weights (everything but the PLE table): %.2f GiB in memory in %.1f s (read %.1f s), %s", static_cast<double>(total) / (1ull << 30),
         (now_ms() - t0) / 1000.0, read_ms / 1000.0, locked ? "pinned in RAM" : "not pinned (--no-lock-weights, or too little RAM / quota)");
}

Session::~Session() {
    warm_stop_.store(true);
    if (warm_thr_.joinable()) warm_thr_.join();
}

void Session::start_warmup() {
    const TensorView* ple = model_->w.per_layer_token_embd;
    if (!o_.warm_ple || !ple || ple->nbytes == 0) return;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    if (ms.ullTotalPhys < model_->gguf->file_size() + (uint64_t{6} << 30)) {
        logf("PLE warm-up skipped: %.0f GiB of RAM cannot hold the %.1f GiB table next to the rest of the model",
             static_cast<double>(ms.ullTotalPhys) / (1ull << 30), static_cast<double>(ple->nbytes) / (1ull << 30));
        return;
    }
    warm_thr_ = std::thread([this, ple] {
        // sequential read-ahead of the mapped table: afterwards an n-gram row is a soft fault, not a disk seek
        const double t0 = now_ms();
        const size_t total = static_cast<size_t>(ple->nbytes);
        const size_t step = size_t{64} << 20;
        auto* base = static_cast<uint8_t*>(const_cast<void*>(static_cast<const void*>(ple->data)));
        size_t done = 0;
        while (done < total && !warm_stop_.load()) {
            // one chunk at a time and only while no request runs: a request's own row reads must not queue
            // behind this sequential stream on the same disk
            std::unique_lock<std::timed_mutex> idle(mu_, std::try_to_lock);
            if (!idle.owns_lock()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            WIN32_MEMORY_RANGE_ENTRY e{base + done, std::min(step, total - done)};
            if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0)) break;
            done += e.NumberOfBytes;
        }
        if (!warm_stop_.load())
            logf("PLE n-gram table: %.1f of %.1f GiB read into the file cache in %.0f s", static_cast<double>(done) / (1ull << 30),
                 static_cast<double>(total) / (1ull << 30), (now_ms() - t0) / 1000.0);
    });
}

std::string Session::describe() const {
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "%s, n_ctx %d, threads %d decode / %d prefill, %s priority, spec K=%d, sampling temp %.2f top-p %.2f top-k %d (effort off: temp %.2f "
                  "top-p %.2f top-k %d), effort %s",
                  fsess_ ? "Host + FPGA 1768" : "host-only", o_.n_ctx, o_.threads, o_.threads_prefill, o_.high_priority ? "high" : "normal", o_.spec_k,
                  sampling_.thinking.temp, sampling_.thinking.top_p, sampling_.thinking.top_k, sampling_.off.temp, sampling_.off.top_p, sampling_.off.top_k,
                  effort_name(o_.effort));
    std::string d = buf;
    d += o_.loop_guard > 0 ? ", loop guard " + std::to_string(std::max(o_.loop_guard, kLoopMinTokens)) + " tokens" : std::string(", loop guard off");
    if (sampling_.thinking.penalized()) {
        std::snprintf(buf, sizeof(buf), ", presence penalty %.2f, frequency penalty %.2f", sampling_.thinking.presence_penalty, sampling_.thinking.frequency_penalty);
        d += buf;
    }
    return d;
}

void Session::recover() {
    try {
        if (fsess_ && fsess_->phase() != fpga::FpgaSession::Phase::Decode) fsess_->enter(fpga::FpgaSession::Phase::Decode, *eng_);
    } catch (const std::exception& e) {
        logf("recover: switching the FPGA back to the decode map failed: %s", e.what());
    }
    eng_->reset();
    eng_->pool().set_active(o_.threads);
    ckpts_.clear();
    logits_pos_ = -1;
}

void Session::restore(const Checkpoint& c) {
    eng_->state().load_recurrent(c.recurrent.data());
    eng_->state().rewind_to(c.pos);
    logits_ = c.logits;
    logits_pos_ = c.pos;
    while (!ckpts_.empty() && ckpts_.back().pos > c.pos) ckpts_.pop_back();
}

void Session::checkpoint_here() {
    if (o_.ram_checkpoints <= 0 || logits_pos_ != eng_->n_past()) return;
    const int32_t pos = eng_->n_past();
    for (const Checkpoint& c : ckpts_)
        if (c.pos == pos) return;
    Checkpoint c;
    if (ckpts_.size() >= static_cast<size_t>(o_.ram_checkpoints)) {  // recycle the oldest one's buffers
        c = std::move(ckpts_.front());
        ckpts_.erase(ckpts_.begin());
    }
    c.pos = pos;
    c.recurrent.resize(StateCache::kRecurrentFloats);
    eng_->state().save_recurrent(c.recurrent.data());
    c.logits = logits_;
    ckpts_.push_back(std::move(c));
}

// Writes the state the engine is at (which must have its logits row) to the disk cache. Never throws.
bool Session::save_disk(PrefixCache::Kind kind, const char* what) {
    if (!cache_->enabled() || logits_pos_ != eng_->n_past() || eng_->n_past() < o_.cache_min_tokens) return false;
    if (cache_->contains(live())) return false;
    try {
        const SnapshotIoStats st = cache_->save(eng_->state(), live(), logits_, kind);
        const PrefixCache::Stats cs = cache_->stats();
        logf("cache: saved %s snapshot, %d tokens, %.0f MB in %.0f ms (cache now %zu snapshots, %.2f of %.2f GiB, %llu evicted so far)",
             what, eng_->n_past(), static_cast<double>(st.file_bytes) / 1e6, st.ms, cs.entries,
             static_cast<double>(cs.bytes) / (1ull << 30), static_cast<double>(cs.max_bytes) / (1ull << 30),
             static_cast<unsigned long long>(cs.evictions));
        return true;
    } catch (const std::exception& e) {
        logf("cache: saving the %s snapshot failed: %s", what, e.what());
        return false;
    }
}

void Session::park(const char* why) {
    if (ckpts_.empty() || !cache_->enabled()) return;
    const Checkpoint& last = ckpts_.back();
    if (last.pos < o_.cache_min_tokens || cache_->contains(live().first(static_cast<size_t>(last.pos)))) return;
    logf("cache: parking the current conversation at %d tokens (%s)", last.pos, why);
    restore(last);
    save_disk(PrefixCache::Kind::Conversation, "conversation");
}

void Session::prefill(const RenderedPrompt& rp, std::span<const RequestImage> images, int32_t to, const std::function<bool()>& alive,
                      const std::function<void(int32_t, int32_t)>& progress, int32_t total_from, PrefillReport& rep) {
    const std::vector<int32_t>& prompt = rp.tokens;
    // pieces of a few chunks: the client can be told about progress, and a disconnect costs at most one piece
    const int32_t piece = std::max(o_.chunk, 512) * 2;
    while (eng_->n_past() < to) {
        const int32_t pos = eng_->n_past();
        int32_t n = 0;
        std::span<const float> lg;
        if (const PromptImage* im = rp.image_at(pos)) {
            // an image: its embeddings (the vision tower's, or a cached copy) feed all of its cells in one go
            n = im->n_cells();
            if (pos + n > to || !vision_ || static_cast<size_t>(im->index) >= images.size())
                throw std::logic_error("prefill: an image of the prompt cannot be placed");
            const RequestImage& ri = images[static_cast<size_t>(im->index)];
            const VisionService::Encoded enc = vision_->embeddings(ri, eng_->pool(), alive ? &alive : nullptr);
            if (!enc.rows) throw Cancelled{};
            rep.images += 1;
            rep.image_tokens += n;
            if (!enc.cached) {
                rep.images_encoded += 1;
                rep.vision_ms += enc.ms;
                logf("vision: %d x %d px -> %d x %d px, %d x %d = %d tokens, tower %s", ri.width, ri.height, ri.geo.width, ri.geo.height, im->nx, im->ny, n,
                     enc.stats.summary().c_str());
            }
            lg = eng_->forward_image(*enc.rows, im->nx, im->ny, im->id);
        } else {
            n = std::min(piece, std::min(to, rp.next_image(pos)) - pos);
            lg = eng_->forward(std::span<const int32_t>(prompt.data() + pos, static_cast<size_t>(n)), pos);
        }
        logits_pos_ = -1;
        if (pos + n == to) {
            logits_.assign(lg.begin(), lg.end());
            logits_pos_ = to;
        }
        if (progress) progress(pos + n - total_from, static_cast<int32_t>(prompt.size()) - total_from);
        if (eng_->n_past() < to && alive && !alive()) throw Cancelled{};
    }
}

void Session::prepare(const RenderedPrompt& rp, std::span<const RequestImage> images, const std::function<bool()>& alive,
                      const std::function<void(int32_t, int32_t)>& progress, PrefillReport& rep) {
    const double t0 = now_ms();
    const std::vector<int32_t>& prompt = rp.tokens;
    const int32_t system_end = rp.system_end;
    const int32_t P = static_cast<int32_t>(prompt.size());
    const int32_t n = eng_->n_past();
    int32_t lcp = 0;
    {
        const std::span<const int32_t> lv = live();
        while (lcp < n && lcp < P && lv[static_cast<size_t>(lcp)] == prompt[static_cast<size_t>(lcp)]) ++lcp;
    }
    lcp = rp.snap(lcp);  // an image is reused or computed whole

    // ---- what can be reused
    enum class Src { None, Live, Ram, Disk } src = Src::None;
    int32_t pos = 0;
    const Checkpoint* ck = nullptr;
    const auto pick_memory = [&] {
        src = Src::None;
        pos = 0;
        ck = nullptr;
        if (eng_->n_past() == n && n > 0 && lcp == n && (n < P || logits_pos_ == P)) {
            src = Src::Live;
            pos = n;
            return;
        }
        for (const Checkpoint& c : ckpts_)
            if (c.pos <= lcp && c.pos <= P && c.pos > pos) {
                ck = &c;
                pos = c.pos;
                src = Src::Ram;
            }
    };
    // A disk snapshot is restored only when it is well ahead of what memory offers. The pointer is into the cache's
    // index and dies with the next save (PrefixCache::best_match).
    const auto pick_disk = [&]() -> const PrefixCache::Entry* {
        const PrefixCache::Entry* e = cache_->enabled() ? cache_->best_match(prompt, P) : nullptr;
        return e && static_cast<int32_t>(e->tokens.size()) > pos + kDiskMargin ? e : nullptr;
    };
    pick_memory();
    const PrefixCache::Entry* de = pick_disk();

    // ---- leaving a conversation that is worth keeping: write it to disk first
    if (!ckpts_.empty() && (de || (src != Src::Live && (src != Src::Ram || ck != &ckpts_.back())))) {
        if (de) cache_->refresh(de->id);  // the save below must not evict the snapshot this request is about to restore
        park("another prompt arrived");
        // park() rewound the engine to its last checkpoint and its save rewrote the cache index: choose again.
        // (Keeping the first choice's entry pointer across the save restored another conversation's snapshot.)
        pick_memory();
        de = pick_disk();
    }
    if (de) {
        src = Src::Disk;
        pos = static_cast<int32_t>(de->tokens.size());
    }

    const double tr = now_ms();
    switch (src) {
        case Src::Live: rep.source = "live"; break;
        case Src::Ram:
            restore(*ck);
            rep.source = "ram";
            break;
        case Src::Disk: {
            ckpts_.clear();
            logits_pos_ = -1;
            try {
                const SnapshotIoStats st = cache_->load(*de, eng_->state(), &logits_);
                // never continue a state that is not this prompt's prefix
                if (eng_->n_past() != pos || !std::equal(prompt.begin(), prompt.begin() + pos, live().begin()))
                    throw std::runtime_error("the snapshot does not hold this prompt's prefix");
                if (logits_.size() == NV) logits_pos_ = eng_->n_past();
                logf("cache: restored %d tokens from disk, %.0f MB in %.0f ms", eng_->n_past(), static_cast<double>(st.file_bytes) / 1e6, st.ms);
                rep.source = "disk";
                if (logits_pos_ != eng_->n_past() && eng_->n_past() == P) throw std::runtime_error("snapshot without a logits row");
            } catch (const std::exception& e) {
                logf("cache: restoring a snapshot failed (%s): computing the prompt from scratch", e.what());
                eng_->reset();
                logits_pos_ = -1;
                pos = 0;
            }
            break;
        }
        case Src::None:
            eng_->reset();
            ckpts_.clear();
            logits_pos_ = -1;
            break;
    }
    rep.restore_ms = now_ms() - tr;
    rep.reused = pos;

    // ---- prefill the rest; a long one runs on the FPGA's prefill map (ADR 0007)
    if (pos < P) {
        const bool pf_map = fsess_ && fsess_->want_prefill(P - pos);
        eng_->pool().set_active(o_.threads_prefill);
        // Points inside the prompt where the prefill pauses to write a snapshot (a state can only be saved while
        // the engine is at it): the end of a system block not seen before, and the branch point, the place where
        // this prompt parts from a cached one. The prompt that parts pays for its prefill; the next one that
        // shares the opening starts from the branch point. Worth a file only when it is at least
        // --cache-min-tokens ahead of what this request restored.
        struct Stop {
            int32_t at = 0;
            PrefixCache::Kind kind = PrefixCache::Kind::System;
            const char* what = "";
        };
        std::array<Stop, 2> stops{};
        size_t n_stops = 0;
        if (cache_->enabled()) {
            const auto cached = [&](int32_t at) { return cache_->contains(std::span<const int32_t>(prompt.data(), static_cast<size_t>(at))); };
            const int32_t branch = rp.snap(cache_->branch_point(prompt) / kBranchGrid * kBranchGrid);
            if (branch >= pos + o_.cache_min_tokens && branch < P && branch != system_end && !cached(branch))
                stops[n_stops++] = Stop{branch, PrefixCache::Kind::Branch, "branch-point"};
            if (system_end > pos && system_end < P && system_end >= o_.cache_min_tokens && !cached(system_end))
                stops[n_stops++] = Stop{system_end, PrefixCache::Kind::System, "system-prefix"};
            if (n_stops == 2 && stops[1].at < stops[0].at) std::swap(stops[0], stops[1]);
        }
        try {
            if (pf_map) fsess_->enter(fpga::FpgaSession::Phase::Prefill, *eng_);
            for (size_t i = 0; i < n_stops; ++i) {
                prefill(rp, images, stops[i].at, alive, progress, pos, rep);
                rep.saved += save_disk(stops[i].kind, stops[i].what);
                // a branch point also stays in RAM: the next question about the same document rewinds to it
                if (stops[i].kind == PrefixCache::Kind::Branch) checkpoint_here();
                if (alive && !alive()) throw Cancelled{};
            }
            prefill(rp, images, P, alive, progress, pos, rep);
        } catch (...) {
            rep.computed = eng_->n_past() - pos;
            rep.ms = now_ms() - t0;
            eng_->pool().set_active(o_.threads);
            if (pf_map) fsess_->enter(fpga::FpgaSession::Phase::Decode, *eng_);
            throw;
        }
        eng_->pool().set_active(o_.threads);
        if (pf_map) fsess_->enter(fpga::FpgaSession::Phase::Decode, *eng_);
    }
    rep.computed = P - pos;
    checkpoint_here();
    if (rep.computed >= o_.cache_save_new) rep.saved += save_disk(PrefixCache::Kind::Conversation, "prompt");
    rep.ms = now_ms() - t0;
}

// What generate() does with a loop guard action (loop_guard.hpp): log it, count it, and queue the injected tokens.
static void on_loop_action(LoopAction act, const LoopGuard& guard, GenReport& r, std::vector<int32_t>& forced, size_t& forced_at, bool& stop) {
    switch (act) {
    case LoopAction::Inject:
        forced = guard.injection();
        forced_at = 0;
        if (guard.copied()) {
            logf("loop guard: the reasoning copies %d tokens in a row of a previous turn: writing a note and closing the reasoning block after %d generated tokens",
                 guard.covered(), r.n_emitted);
            r.loop_copy_at = r.n_emitted;
        } else {
            logf("loop guard: the reasoning repeats a block of %d tokens (%d tokens of it so far): closing the reasoning block after %d generated tokens",
                 guard.period(), guard.covered(), r.n_emitted);
            r.loop_closed_at = r.n_emitted;
        }
        break;
    case LoopAction::Stop:
        logf("loop guard: the answer repeats a block of %d tokens (%d tokens of it so far): ending the response after %d generated tokens", guard.period(),
             guard.covered(), r.n_emitted);
        r.finish = "length";
        r.loop_stopped_at = r.n_emitted;
        stop = true;
        break;
    case LoopAction::None:
        break;
    }
}

// Puts the injected tokens still to come into batch[1..] as drafts (all of them are kept); returns how many.
static int forced_drafts(const std::vector<int32_t>& forced, size_t forced_at, std::vector<int32_t>& batch, int k_max) {
    const int k = std::clamp(static_cast<int>(forced.size() - forced_at), 0, std::max(k_max, 0));
    std::copy_n(forced.begin() + static_cast<std::ptrdiff_t>(forced_at), k, batch.begin() + 1);
    return k;
}

GenReport Session::generate(const SamplerParams& sp, uint64_t seed, int max_tokens, LoopGuard& guard, const std::function<bool(int32_t)>& on_token) {
    GenReport r;
    if (logits_pos_ != eng_->n_past() || logits_.size() != NV) throw std::logic_error("generate: the engine is not at a prepared prompt");
    Sampler sampler(sp, seed, &penalty_exempt_);
    drafter_->reset();
    drafter_->push(raw());
    const int spec_k = o_.spec_k;

    // cost-aware draft length (speculative.cpp): per suffix-match length n and draft position i, the
    // observed conditional acceptance; k maximizes E[tokens] / cost(B = k + 1) on the measured cost model
    constexpr int kMaxN = 17, kMaxK = 16;
    std::vector<std::array<double, 2>> acc(static_cast<size_t>(kMaxN * kMaxK));
    for (size_t i = 0; i < acc.size(); ++i) {
        const double nn = static_cast<double>(i / kMaxK);
        acc[i] = i % kMaxK == 0 ? std::array<double, 2>{std::max(nn - 1.0, 0.0), nn + 1.0} : std::array<double, 2>{9.0, 10.0};
    }
    const std::array<double, 17> cost = spec::GenOptions{}.verify_cost;
    const auto choose_k = [&](int k_found, int match_n) {
        double e = 1.0, prod = 1.0, best = 1.0 / cost[1];
        int best_k = 0;
        for (int i = 0; i < k_found; ++i) {
            const auto& a = acc[static_cast<size_t>(std::min(match_n, kMaxN - 1) * kMaxK + i)];
            prod *= a[0] / a[1];
            e += prod;
            const double v = e / cost[static_cast<size_t>(std::clamp(i + 2, 1, 16))];
            if (v > best * 1.02) {
                best = v;
                best_k = i + 1;
            }
        }
        return best_k;
    };

    bool stop = false;
    std::vector<int32_t> forced;  // tokens the loop guard writes next (a note, </think>), taken in order before sampling resumes
    size_t forced_at = 0;
    const auto emit = [&](int32_t t) {
        if (tok_->is_eog(t)) {
            r.finish = "stop";
            stop = true;
            return;
        }
        if (!on_token(t)) {
            r.finish = "cancelled";
            stop = true;
            return;
        }
        drafter_->push(t);
        r.n_emitted += 1;
        if (r.n_emitted >= max_tokens) {
            r.finish = "length";
            stop = true;
        }
        const LoopAction act = guard.push(t);
        if (act == LoopAction::None || stop) return;
        on_loop_action(act, guard, r, forced, forced_at, stop);
    };
    // The next token: an injected one while the guard writes (a note, </think>), else the sampler's choice from the row.
    // Every token is reported to the sampler before the next pick (penalty counts, sampling.hpp).
    const auto pick = [&](std::span<const float> row) {
        const int32_t t = forced_at < forced.size() ? forced[forced_at++] : sampler.pick(row);
        sampler.accept(t);
        return t;
    };

    ProfileStats prof;
    const double t0 = now_ms();
    int32_t cur = pick(logits_);
    emit(cur);
    std::vector<int32_t> batch(static_cast<size_t>(spec_k) + 1);
    while (!stop) {
        const int32_t pos = eng_->n_past();
        if (pos >= o_.n_ctx) {
            r.finish = "length";
            break;
        }
        int k = 0, match_n = 0;
        const bool writing = forced_at < forced.size();  // injected tokens are their own perfect drafts
        if (writing) k = forced_drafts(forced, forced_at, batch, std::min({spec_k, max_tokens - r.n_emitted - 1, o_.n_ctx - pos - 1}));
        else if (spec_k > 0) {
            const int k_max = std::min({spec_k, max_tokens - r.n_emitted - 1, o_.n_ctx - pos - 1});
            if (k_max > 0) {
                k = drafter_->draft(batch.data() + 1, k_max);
                match_n = drafter_->last_match_n();
                if (k > 0) k = choose_k(k, match_n);
            }
        }
        logits_pos_ = -1;
        if (k == 0) {
            const std::span<const float> lg = eng_->forward(std::span<const int32_t>(&cur, 1), pos, false, nullptr, &prof);
            r.steps_b1 += 1;
            cur = pick(lg);
            emit(cur);
            continue;
        }
        batch[0] = cur;
        const std::span<const float> lg = eng_->verify(std::span<const int32_t>(batch.data(), static_cast<size_t>(k) + 1), &prof);
        // row m is the distribution after batch[0..m]: a draft is kept when the token picked from its row is the draft
        // (a </think> forced by the loop guard differs from the draft: the batch ends there, like any correction)
        int m = 0;
        for (;;) {
            cur = pick(lg.subspan(static_cast<size_t>(m) * NV, NV));
            emit(cur);
            if (stop || m >= k || cur != batch[static_cast<size_t>(m) + 1]) break;
            ++m;
        }
        eng_->accept(m + 1, &prof);  // batch[0..m] stay in the state; cur (the last pick) is fed by the next step
        r.steps_verify += 1;
        if (writing) continue;  // not the drafter's: kept out of its acceptance statistics and counters
        const size_t base = static_cast<size_t>(std::min(match_n, kMaxN - 1) * kMaxK);
        for (int i = 0; i < m; ++i) {
            acc[base + static_cast<size_t>(i)][0] += 1.0;
            acc[base + static_cast<size_t>(i)][1] += 1.0;
        }
        if (m < k && !stop) acc[base + static_cast<size_t>(m)][1] += 1.0;
        r.drafted += k;
        r.accepted += m;
    }
    r.ms = now_ms() - t0;
    if (const int steps = r.steps_b1 + r.steps_verify; steps > 0) {  // where the time went (cold weight pages show up as ple / moe)
        std::array<int, kProfOps> order{};
        for (int i = 0; i < kProfOps; ++i) order[static_cast<size_t>(i)] = i;
        std::partial_sort(order.begin(), order.begin() + 3, order.end(), [&](int a, int b) { return prof.ticks[a] > prof.ticks[b]; });
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%.1f ms/step: %s %.1f, %s %.1f, %s %.1f", prof.total_ms() / steps, kProfOpNames[order[0]],
                      qpc_to_ms(prof.ticks[order[0]]) / steps, kProfOpNames[order[1]], qpc_to_ms(prof.ticks[order[1]]) / steps,
                      kProfOpNames[order[2]], qpc_to_ms(prof.ticks[order[2]]) / steps);
        r.profile = buf;
    }
    return r;
}

// ---------------------------------------------------------------------------------------------
// OpenAI-compatible API
// ---------------------------------------------------------------------------------------------

// Gives the loop guard the previous assistant turns of the current task: the assistant messages after the user's
// last message (an agent's earlier steps), at most the last kCopyTurns, as the prompt holds them (reasoning, answer,
// tool calls), -1 between turns, and the note that stops a reasoning block copying one of them. Nothing for a
// request without such turns or with the guard off.
static void arm_loop_guard(LoopGuard& guard, const Tokenizer& tok, const RenderedPrompt& prompt, const js::Value& body) {
    if (!guard.enabled()) return;
    constexpr size_t kCopyTurns = 3;
    size_t turns = 0;  // assistant messages after the last user message
    if (const js::Value* messages = body.get("messages"); messages && messages->is_arr())
        for (const js::Value& m : messages->arr) {
            const std::string role = m.str_or("role", "");
            turns = role == "user" ? 0 : turns + (role == "assistant");
        }
    turns = std::min(turns, kCopyTurns);
    if (turns == 0) return;
    const int32_t im_start = tok.token_id("<|im_start|>"), im_end = tok.token_id("<|im_end|>");
    const std::vector<int32_t> header = tok.encode("assistant\n");
    std::vector<std::pair<size_t, size_t>> spans;  // [begin, end) of every complete assistant message
    const std::vector<int32_t>& t = prompt.tokens;
    for (size_t i = 0; i + header.size() < t.size(); ++i) {
        if (t[i] != im_start || !std::equal(header.begin(), header.end(), t.begin() + static_cast<std::ptrdiff_t>(i) + 1)) continue;
        const size_t b = i + 1 + header.size();
        const auto e = std::find(t.begin() + static_cast<std::ptrdiff_t>(b), t.end(), im_end);
        if (e != t.end()) spans.emplace_back(b, static_cast<size_t>(e - t.begin()));
    }
    std::vector<int32_t> previous;
    for (size_t s = spans.size() - std::min(turns, spans.size()); s < spans.size(); ++s) {
        if (!previous.empty()) previous.push_back(-1);
        previous.insert(previous.end(), t.begin() + static_cast<std::ptrdiff_t>(spans[s].first), t.begin() + static_cast<std::ptrdiff_t>(spans[s].second));
    }
    if (previous.empty()) return;
    guard.set_previous_turns(std::move(previous), tok.encode("\n\nWait, this is the same step I already took, and it will give the same result again. "
                                                             "Repeating it will not help, so I will stop here and tell the user what I found and where "
                                                             "I am stuck.\n"));
}

struct ServerStats {
    std::mutex mu;
    uint64_t requests = 0, errors = 0, cancelled = 0;
    uint64_t prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0;
    uint64_t reuse_live = 0, reuse_ram = 0, reuse_disk = 0, reuse_none = 0;
    uint64_t finish_stop = 0, finish_length = 0, finish_tool_calls = 0;  // how delivered responses ended
    uint64_t loop_closed = 0, loop_stopped = 0, loop_copied = 0;         // loop guard actions
    double last_prefill_tok_s = 0, last_decode_tok_s = 0, last_temp_c = 0;
    int32_t n_past = 0;
    size_t ram_checkpoints = 0;
    PrefixCache::Stats cache;
    std::atomic<int> queued{0};
    std::atomic<bool> busy{false};
    double started_ms = 0;
};

// Where the loop guard acted in a response: "copy" (closed a reasoning block that copies a previous turn),
// "reasoning" (closed a circling one), "answer" (ended a circling answer), joined with "+"; empty when it did not act.
static std::string loop_guard_note(const GenReport& g) {
    std::string s;
    const auto add = [&s](bool on, const char* w) {
        if (on) s += (s.empty() ? "" : "+") + std::string(w);
    };
    add(g.loop_copy_at != 0, "copy");
    add(g.loop_closed_at != 0, "reasoning");
    add(g.loop_stopped_at != 0, "answer");
    return s;
}

std::string error_json(std::string_view message, std::string_view type, std::string_view code) {
    js::Value e = js::Value::object();
    js::Value& err = e.set("error", js::Value::object());
    err.set("message", js::Value::string(std::string(message)));
    err.set("type", js::Value::string(std::string(type)));
    err.set("code", code.empty() ? js::Value{} : js::Value::string(std::string(code)));
    return js::dumps(e);
}

std::string new_id(const char* prefix) {
    static std::atomic<uint64_t> counter{0};
    std::mt19937_64 g(static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ (counter.fetch_add(1) << 32));
    static const char* const kAlpha = "abcdefghijklmnopqrstuvwxyz0123456789";
    std::string id = prefix;
    for (int i = 0; i < 24; ++i) id.push_back(kAlpha[g() % 36]);
    return id;
}

class Api {
public:
    Api(Session& s, HANDLE stop_event) : s_(s), stop_event_(stop_event) { stats_.started_ms = now_ms(); }
    void handle(const HttpRequest& req, HttpResponse& res);
    ServerStats& stats() { return stats_; }

private:
    void chat(const HttpRequest& req, HttpResponse& res);
    void models(HttpResponse& res);
    void stats_json(HttpResponse& res);
    bool authorized(const HttpRequest& req) const;

    Session& s_;
    HANDLE stop_event_;
    ServerStats stats_;
};

bool Api::authorized(const HttpRequest& req) const {
    const std::string& key = s_.opt().api_key;
    if (key.empty()) return true;
    const std::string* a = req.header("authorization");
    if (a && a->size() > 7 && (a->compare(0, 7, "Bearer ") == 0 || a->compare(0, 7, "bearer ") == 0) && a->substr(7) == key) return true;
    const std::string* x = req.header("x-api-key");
    return x && *x == key;
}

void Api::handle(const HttpRequest& req, HttpResponse& res) {
    std::string path = req.path;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (req.method == "OPTIONS") {
        res.add_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.add_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key");
        res.add_header("Access-Control-Max-Age", "86400");
        res.send(204, "", "");
        return;
    }
    if (req.method == "GET" && (path == "/health" || path == "/v1/health" || path == "/")) {
        res.send(200, "application/json", stats_.busy.load() ? "{\"status\":\"ok\",\"busy\":true}" : "{\"status\":\"ok\",\"busy\":false}");
        return;
    }
    if (!authorized(req)) {
        res.send(401, "application/json", error_json("Invalid or missing API key.", "invalid_request_error", "invalid_api_key"));
        return;
    }
    if (req.method == "GET" && (path == "/v1/models" || path == "/models")) return models(res);
    if (req.method == "GET" && (path == "/stats" || path == "/v1/stats")) return stats_json(res);
    if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) return chat(req, res);
    if (req.method == "POST" && path == "/admin/shutdown") {
        if (!req.loopback) {
            res.send(403, "application/json", error_json("shutdown is only accepted from this machine", "invalid_request_error", ""));
            return;
        }
        res.send(200, "application/json", "{\"status\":\"stopping\"}");
        SetEvent(stop_event_);
        return;
    }
    res.send(404, "application/json", error_json("Unknown endpoint " + req.method + " " + req.path, "invalid_request_error", "not_found"));
}

void Api::models(HttpResponse& res) {
    js::Value out = js::Value::object();
    out.set("object", js::Value::string("list"));
    js::Value& data = out.set("data", js::Value::array());
    for (const char* suffix : {"", ":off", ":low", ":high", ":xhigh"}) {
        js::Value m = js::Value::object();
        m.set("id", js::Value::string(s_.opt().alias + suffix));
        m.set("object", js::Value::string("model"));
        m.set("created", js::Value::number(1765238400));
        m.set("owned_by", js::Value::string("tritfabric"));
        m.set("context_length", js::Value::number(s_.opt().n_ctx));
        js::Value& in = m.set("input_modalities", js::Value::array());
        in.arr.push_back(js::Value::string("text"));
        if (s_.vision()) in.arr.push_back(js::Value::string("image"));
        data.arr.push_back(std::move(m));
    }
    res.send(200, "application/json", js::dumps(out));
}

void Api::stats_json(HttpResponse& res) {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    js::Value o = js::Value::object();
    std::lock_guard<std::mutex> lk(stats_.mu);
    o.set("model", js::Value::string(s_.opt().alias));
    o.set("backend", js::Value::string(s_.fpga() ? "host+fpga1768" : "host"));
    o.set("n_ctx", js::Value::number(s_.opt().n_ctx));
    o.set("uptime_s", js::Value::number(std::floor((now_ms() - stats_.started_ms) / 1000.0)));
    o.set("busy", js::Value::boolean(stats_.busy.load()));
    o.set("queued", js::Value::number(stats_.queued.load()));
    o.set("requests", js::Value::number(static_cast<double>(stats_.requests)));
    o.set("errors", js::Value::number(static_cast<double>(stats_.errors)));
    o.set("cancelled", js::Value::number(static_cast<double>(stats_.cancelled)));
    js::Value& t = o.set("tokens", js::Value::object());
    t.set("prompt", js::Value::number(static_cast<double>(stats_.prompt_tokens)));
    t.set("prompt_cached", js::Value::number(static_cast<double>(stats_.cached_tokens)));
    t.set("completion", js::Value::number(static_cast<double>(stats_.completion_tokens)));
    js::Value& r = o.set("prefix_reuse", js::Value::object());
    r.set("live", js::Value::number(static_cast<double>(stats_.reuse_live)));
    r.set("ram_checkpoint", js::Value::number(static_cast<double>(stats_.reuse_ram)));
    r.set("disk_snapshot", js::Value::number(static_cast<double>(stats_.reuse_disk)));
    r.set("none", js::Value::number(static_cast<double>(stats_.reuse_none)));
    js::Value& f = o.set("finish", js::Value::object());
    f.set("stop", js::Value::number(static_cast<double>(stats_.finish_stop)));
    f.set("length", js::Value::number(static_cast<double>(stats_.finish_length)));
    f.set("tool_calls", js::Value::number(static_cast<double>(stats_.finish_tool_calls)));
    js::Value& g = o.set("loop_guard", js::Value::object());
    g.set("tokens", js::Value::number(s_.opt().loop_guard > 0 ? std::max(s_.opt().loop_guard, kLoopMinTokens) : 0));
    g.set("reasoning_closed", js::Value::number(static_cast<double>(stats_.loop_closed)));
    g.set("responses_ended", js::Value::number(static_cast<double>(stats_.loop_stopped)));
    g.set("copies_stopped", js::Value::number(static_cast<double>(stats_.loop_copied)));
    js::Value& l = o.set("last", js::Value::object());
    l.set("prefill_tok_s", js::Value::number(std::round(stats_.last_prefill_tok_s * 100) / 100));
    l.set("decode_tok_s", js::Value::number(std::round(stats_.last_decode_tok_s * 100) / 100));
    js::Value& st = o.set("state", js::Value::object());
    st.set("tokens", js::Value::number(stats_.n_past));
    st.set("ram_checkpoints", js::Value::number(static_cast<double>(stats_.ram_checkpoints)));
    js::Value& c = o.set("disk_cache", js::Value::object());
    c.set("snapshots", js::Value::number(static_cast<double>(stats_.cache.entries)));
    c.set("bytes", js::Value::number(static_cast<double>(stats_.cache.bytes)));
    c.set("max_bytes", js::Value::number(static_cast<double>(stats_.cache.max_bytes)));
    c.set("saves", js::Value::number(static_cast<double>(stats_.cache.saves)));
    c.set("loads", js::Value::number(static_cast<double>(stats_.cache.loads)));
    c.set("evictions", js::Value::number(static_cast<double>(stats_.cache.evictions)));
    js::Value& m = o.set("memory", js::Value::object());
    m.set("working_set_mib", js::Value::number(std::floor(static_cast<double>(pmc.WorkingSetSize) / 1048576.0)));
    m.set("peak_working_set_mib", js::Value::number(std::floor(static_cast<double>(pmc.PeakWorkingSetSize) / 1048576.0)));
    m.set("private_commit_mib", js::Value::number(std::floor(static_cast<double>(pmc.PagefileUsage) / 1048576.0)));
    if (VisionService* vs = s_.vision()) {  // image input (absent on a text-only server)
        const VisionService::Stats v = vs->stats();
        js::Value& im = o.set("images", js::Value::object());
        im.set("projector_loaded", js::Value::boolean(v.loaded));
        im.set("received", js::Value::number(static_cast<double>(v.images)));
        im.set("encoded", js::Value::number(static_cast<double>(v.encoded)));
        im.set("embedding_cache_hits", js::Value::number(static_cast<double>(v.cache_hits)));
        im.set("encode_ms_total", js::Value::number(std::round(v.encode_ms)));
        im.set("embedding_cache_mib", js::Value::number(std::floor(static_cast<double>(v.cache_bytes) / 1048576.0)));
        im.set("max_tokens_per_image", js::Value::number(vs->options().limits.max_tokens));
    }
    if (s_.fpga()) o.set("fpga_die_temp_c", js::Value::number(std::round(stats_.last_temp_c * 10) / 10));
    res.send(200, "application/json", js::dumps(o));
}

void Api::chat(const HttpRequest& req, HttpResponse& res) {
    const double t_arrive = now_ms();
    const auto fail = [&](int status, const std::string& msg, const char* type, const char* code) {
        {
            std::lock_guard<std::mutex> lk(stats_.mu);
            stats_.errors += 1;
        }
        logf("request rejected (%d): %s", status, msg.c_str());
        if (!res.started()) res.send(status, "application/json", error_json(msg, type, code));
        else if (res.streaming()) res.write("data: " + error_json(msg, type, code) + "\n\n");
    };

    // ---- request
    js::Value body;
    RenderedPrompt prompt;
    const js::Value* tools = nullptr;
    Effort effort = s_.opt().effort;
    SamplerParams sp;
    std::string model_name = s_.opt().alias;
    bool stream = false, include_usage = false;
    int max_tokens = 0;
    int loop_tokens = s_.opt().loop_guard;
    uint64_t seed = std::random_device{}();
    std::vector<std::string> stops;
    std::vector<RequestImage> images;  // the request's pictures, in the order the prompt places them
    try {
        body = js::parse(req.body);
        if (!body.is_obj()) throw BadRequest("the request body must be a JSON object");
        const js::Value* messages = body.get("messages");
        if (!messages) throw BadRequest("\"messages\" is required");
        if (const js::Value* m = body.get("model"); m && m->is_str() && !m->str.empty()) {
            model_name = m->str;
            if (const size_t c = model_name.rfind(':'); c != std::string::npos) parse_effort(std::string_view(model_name).substr(c + 1), effort);
        }
        const js::Value* kw = body.get("chat_template_kwargs");
        const auto effort_from = [&](const js::Value* v, const char* where) {
            if (!v || v->is_null()) return;
            if (!v->is_str() || !parse_effort(v->str, effort))
                throw BadRequest(std::string("unsupported ") + where + ": use off, low, high or xhigh (none / minimal = off, medium = high, max = xhigh)");
        };
        const auto thinking_from = [&](const js::Value* v) {
            if (!v || !v->is_bool()) return;
            if (!v->b) effort = Effort::Off;
            else if (effort == Effort::Off) effort = Effort::High;
        };
        effort_from(body.get("reasoning_effort"), "reasoning_effort");
        if (const js::Value* r = body.get("reasoning")) effort_from(r->get("effort"), "reasoning.effort");
        if (kw) effort_from(kw->get("reasoning_effort"), "chat_template_kwargs.reasoning_effort");
        thinking_from(body.get("enable_thinking"));
        if (kw) thinking_from(kw->get("enable_thinking"));
        if (const js::Value* th = body.get("thinking"); th && th->is_obj()) {
            const std::string type = th->str_or("type", "");
            if (type == "disabled") effort = Effort::Off;
            else if (type == "enabled" && effort == Effort::Off) effort = Effort::High;
        }
        const bool preserve = !kw || kw->bool_or("preserve_thinking", true);

        tools = body.get_nn("tools");
        if (const js::Value* tc = body.get("tool_choice"); tc && tc->is_str() && tc->str == "none") tools = nullptr;
        stream = body.bool_or("stream", false);
        if (const js::Value* so = body.get("stream_options")) include_usage = so->bool_or("include_usage", false);
        max_tokens = static_cast<int>(std::clamp(body.num_or("max_completion_tokens", body.num_or("max_tokens", 0)), 0.0, 1e9));
        sp = s_.default_sampling(effort);  // the effort is final here, and the defaults depend on it
        sp.temp = std::clamp(body.num_or("temperature", sp.temp), 0.0, 5.0);
        sp.top_p = std::clamp(body.num_or("top_p", sp.top_p), 0.0, 1.0);
        sp.top_k = static_cast<int>(std::clamp(body.num_or("top_k", sp.top_k), 0.0, 1e6));
        sp.presence_penalty = std::clamp(body.num_or("presence_penalty", sp.presence_penalty), -2.0, 2.0);
        sp.frequency_penalty = std::clamp(body.num_or("frequency_penalty", sp.frequency_penalty), -2.0, 2.0);
        if (const js::Value* sd = body.get("seed"); sd && sd->is_num()) seed = static_cast<uint64_t>(static_cast<int64_t>(sd->num));
        if (const js::Value* lg = body.get("loop_guard")) {  // tokens of repetition that end a response; 0 / false = off, true = the default
            if (lg->is_num()) loop_tokens = static_cast<int>(std::clamp(lg->num, 0.0, 1e9));
            else if (lg->is_bool()) loop_tokens = lg->b ? kLoopAnswerTokens : 0;
        }
        if (const js::Value* st = body.get("stop")) {
            if (st->is_str()) stops.push_back(st->str);
            else if (st->is_arr())
                for (const js::Value& x : st->arr)
                    if (x.is_str() && !x.str.empty()) stops.push_back(x.str);
        }
        const ImageResolver resolve_image = [&](const js::Value& part) {
            if (images.size() >= 64) throw BadRequest("a request may hold at most 64 images");
            images.push_back(s_.vision()->resolve(part));
            return ImageInfo{images.back().id, images.back().geo.nx, images.back().geo.ny};
        };
        prompt = render_chat(s_.tok(), *messages, tools, effort, preserve, s_.vision() ? &resolve_image : nullptr);
    } catch (const BadRequest& e) {
        return fail(400, e.what(), "invalid_request_error", "");
    } catch (const std::exception& e) {
        return fail(400, std::string("could not parse the request: ") + e.what(), "invalid_request_error", "");
    }
    const int32_t P = static_cast<int32_t>(prompt.tokens.size());
    const int n_ctx = s_.opt().n_ctx;
    if (P >= n_ctx) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "This model's maximum context length is %d tokens. However, your messages resulted in %d tokens. "
                      "Please reduce the length of the messages.",
                      n_ctx, P);
        return fail(400, msg, "invalid_request_error", "context_length_exceeded");
    }
    const int room = n_ctx - P;
    if (max_tokens <= 0 || max_tokens > room) max_tokens = room;

    const std::string id = new_id("chatcmpl-");
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const auto chunk = [&](const js::Value& delta, const char* finish) {
        js::Value c = js::Value::object();
        c.set("id", js::Value::string(id));
        c.set("object", js::Value::string("chat.completion.chunk"));
        c.set("created", js::Value::number(static_cast<double>(created)));
        c.set("model", js::Value::string(model_name));
        js::Value choice = js::Value::object();
        choice.set("index", js::Value::number(0));
        choice.set("delta", delta);
        choice.set("finish_reason", finish ? js::Value::string(finish) : js::Value{});
        c.set("choices", js::Value::array()).arr.push_back(std::move(choice));
        return res.write("data: " + js::dumps(c) + "\n\n");
    };

    // ---- the response starts before the engine is free: an SSE client sees headers at once
    if (stream) {
        res.begin_stream("text/event-stream");
        js::Value d = js::Value::object();
        d.set("role", js::Value::string("assistant"));
        d.set("content", js::Value::string(""));
        chunk(d, nullptr);
    }
    stats_.queued.fetch_add(1);
    std::unique_lock<std::timed_mutex> lock(s_.mutex(), std::defer_lock);
    for (int waited = 0; !lock.try_lock_for(std::chrono::seconds(2)); ++waited) {
        const bool gone = stream ? (waited % 5 == 4 ? !res.write(": queued\n\n") : res.client_gone()) : res.client_gone();
        if (gone) {
            stats_.queued.fetch_sub(1);
            std::lock_guard<std::mutex> lk(stats_.mu);
            stats_.cancelled += 1;
            return;
        }
    }
    stats_.queued.fetch_sub(1);
    stats_.busy.store(true);
    struct Idle {
        std::atomic<bool>& b;
        ~Idle() { b.store(false); }
    } idle{stats_.busy};

    PrefillReport pre;
    GenReport gen;
    OutputParser parser(s_.tok(), prompt.thinking, tools);
    LoopGuard guard(loop_tokens, prompt.thinking, s_.tok().token_id("</think>"), s_.tok().token_id("<tool_call>"));
    arm_loop_guard(guard, s_.tok(), prompt, body);
    StopFilter stop_filter(stops);
    std::string all_reasoning, all_content;
    std::vector<ToolCall> all_calls;
    bool stop_hit = false, client_lost = false;
    const bool dumping = !s_.opt().dump_dir.empty();
    std::string raw_out;
    const double t_start = now_ms();

    // forwards one parsed piece to the client; false when the client is gone or a stop string was reached
    const auto deliver = [&](Delta& d) -> bool {
        if (stop_filter.active() && !d.content.empty()) {
            std::string shown;
            stop_hit = stop_filter.push(d.content, shown);
            d.content = std::move(shown);
        }
        if (stream) {
            bool ok = true;
            if (!d.reasoning.empty()) {
                js::Value x = js::Value::object();
                x.set("reasoning_content", js::Value::string(d.reasoning));
                ok = chunk(x, nullptr) && ok;
            }
            if (!d.content.empty()) {
                js::Value x = js::Value::object();
                x.set("content", js::Value::string(d.content));
                ok = chunk(x, nullptr) && ok;
            }
            for (const ToolCall& tc : d.tool_calls) {
                js::Value call = js::Value::object();
                call.set("index", js::Value::number(static_cast<double>(all_calls.size() + static_cast<size_t>(&tc - d.tool_calls.data()))));
                call.set("id", js::Value::string(tc.id));
                call.set("type", js::Value::string("function"));
                js::Value& fn = call.set("function", js::Value::object());
                fn.set("name", js::Value::string(tc.name));
                fn.set("arguments", js::Value::string(tc.arguments));
                js::Value x = js::Value::object();
                x.set("tool_calls", js::Value::array()).arr.push_back(std::move(call));
                ok = chunk(x, nullptr) && ok;
            }
            if (!ok) client_lost = true;
        }
        all_reasoning += d.reasoning;
        all_content += d.content;
        for (ToolCall& tc : d.tool_calls) {
            if (tc.arguments == "{}") logf("tool call '%s' without arguments, as generated: %s", tc.name.c_str(), js::quoted(tc.raw).c_str());
            all_calls.push_back(std::move(tc));
        }
        return !client_lost && !stop_hit;
    };

    try {
        double last_note = now_ms();
        s_.prepare(
            prompt, images, [&] { return !res.client_gone(); },
            [&](int32_t done, int32_t total) {
                if (!stream || now_ms() - last_note < 5000) return;
                last_note = now_ms();
                res.write(": prefill " + std::to_string(done) + "/" + std::to_string(total) + "\n\n");  // SSE comment: keeps the connection alive
            },
            pre);
        int since_probe = 0;
        gen = s_.generate(sp, seed, max_tokens, guard, [&](int32_t t) {
            if (dumping) raw_out += s_.tok().decode(t, true);
            Delta d;
            parser.feed(t, d);
            if (!d.empty() && !deliver(d)) return false;
            if (!stream && ++since_probe >= 16) {  // nothing is written while a non-streaming answer grows: probe the socket
                since_probe = 0;
                if (res.client_gone()) {
                    client_lost = true;
                    return false;
                }
            }
            return true;
        });
        Delta d;
        parser.finish(d);
        if (!stop_hit) {
            if (stop_filter.active() && all_calls.empty() && d.tool_calls.empty()) stop_filter.finish(d.content);
            if (!d.empty()) deliver(d);
        }
    } catch (const Cancelled&) {
        client_lost = true;
        gen.finish = "cancelled";
    } catch (const BadRequest& e) {  // an image that passed its header check and then did not decode
        s_.recover();
        return fail(400, e.what(), "invalid_request_error", "");
    } catch (const std::exception& e) {
        s_.recover();
        return fail(500, std::string("inference failed: ") + e.what(), "server_error", "");
    }

    const char* finish = !all_calls.empty() ? "tool_calls" : std::strcmp(gen.finish, "length") == 0 ? "length" : "stop";
    js::Value usage = js::Value::object();
    usage.set("prompt_tokens", js::Value::number(P));
    usage.set("completion_tokens", js::Value::number(gen.n_emitted));
    usage.set("total_tokens", js::Value::number(P + gen.n_emitted));
    usage.set("prompt_tokens_details", js::Value::object()).set("cached_tokens", js::Value::number(pre.reused));
    usage.set("completion_tokens_details", js::Value::object()).set("reasoning_tokens", js::Value::number(static_cast<double>(parser.reasoning_tokens())));
    const double prefill_tok_s = pre.computed > 0 && pre.ms > 0 ? 1000.0 * pre.computed / pre.ms : 0.0;
    const double decode_tok_s = gen.ms > 0 ? 1000.0 * gen.n_emitted / gen.ms : 0.0;
    js::Value timings = js::Value::object();
    timings.set("cache_source", js::Value::string(pre.source));
    timings.set("cache_n", js::Value::number(pre.reused));
    timings.set("prompt_n", js::Value::number(pre.computed));
    timings.set("prompt_ms", js::Value::number(std::round(pre.ms)));
    timings.set("prompt_per_second", js::Value::number(std::round(prefill_tok_s * 100) / 100));
    timings.set("predicted_n", js::Value::number(gen.n_emitted));
    timings.set("predicted_ms", js::Value::number(std::round(gen.ms)));
    timings.set("predicted_per_second", js::Value::number(std::round(decode_tok_s * 100) / 100));
    // which part of the response the loop guard cut short, if any
    const std::string loop_note = loop_guard_note(gen);
    if (!loop_note.empty()) timings.set("loop_guard", js::Value::string(loop_note));
    if (!prompt.images.empty()) {
        int32_t cells = 0;
        for (const PromptImage& im : prompt.images) cells += im.n_cells();
        timings.set("image_n", js::Value::number(static_cast<double>(prompt.images.size())));
        timings.set("image_tokens", js::Value::number(cells));
        timings.set("image_encoded_n", js::Value::number(pre.images_encoded));
        timings.set("image_encode_ms", js::Value::number(std::round(pre.vision_ms)));
    }

    if (!client_lost) {
        if (stream) {
            chunk(js::Value::object(), finish);
            if (include_usage) {
                js::Value c = js::Value::object();
                c.set("id", js::Value::string(id));
                c.set("object", js::Value::string("chat.completion.chunk"));
                c.set("created", js::Value::number(static_cast<double>(created)));
                c.set("model", js::Value::string(model_name));
                c.set("choices", js::Value::array());
                c.set("usage", usage);
                c.set("timings", timings);
                res.write("data: " + js::dumps(c) + "\n\n");
            }
            res.write("data: [DONE]\n\n");
        } else {
            js::Value out = js::Value::object();
            out.set("id", js::Value::string(id));
            out.set("object", js::Value::string("chat.completion"));
            out.set("created", js::Value::number(static_cast<double>(created)));
            out.set("model", js::Value::string(model_name));
            js::Value choice = js::Value::object();
            choice.set("index", js::Value::number(0));
            js::Value& msg = choice.set("message", js::Value::object());
            msg.set("role", js::Value::string("assistant"));
            msg.set("content", all_content.empty() && !all_calls.empty() ? js::Value{} : js::Value::string(all_content));
            if (!all_reasoning.empty()) msg.set("reasoning_content", js::Value::string(all_reasoning));
            if (!all_calls.empty()) {
                js::Value& calls = msg.set("tool_calls", js::Value::array());
                for (const ToolCall& tc : all_calls) {
                    js::Value call = js::Value::object();
                    call.set("id", js::Value::string(tc.id));
                    call.set("type", js::Value::string("function"));
                    js::Value& fn = call.set("function", js::Value::object());
                    fn.set("name", js::Value::string(tc.name));
                    fn.set("arguments", js::Value::string(tc.arguments));
                    calls.arr.push_back(std::move(call));
                }
            }
            choice.set("finish_reason", js::Value::string(finish));
            out.set("choices", js::Value::array()).arr.push_back(std::move(choice));
            out.set("usage", usage);
            out.set("timings", timings);
            res.send(200, "application/json", js::dumps(out));
        }
    }

    if (dumping) {
        std::error_code ec;
        fs::create_directories(s_.opt().dump_dir, ec);
        const fs::path base = fs::path(s_.opt().dump_dir) / id;
        for (const auto& [ext, text] : {std::pair<const char*, const std::string*>{".request.json", &req.body}, {".output.txt", &raw_out}})
            if (std::FILE* f = std::fopen((base.string() + ext).c_str(), "wb")) {
                std::fwrite(text->data(), 1, text->size(), f);
                std::fclose(f);
            }
    }
    const double temp_c = s_.sample_temp();
    char fpga_note[48] = "";
    if (s_.fpga()) std::snprintf(fpga_note, sizeof(fpga_note), ", die %.1f C", temp_c);
    char image_note[160] = "";
    if (!prompt.images.empty()) {
        int32_t cells = 0;
        for (const PromptImage& im : prompt.images) cells += im.n_cells();
        std::snprintf(image_note, sizeof(image_note), " incl. %zu image%s = %d tok; %d image%s computed, %d through the vision tower in %.1f s",
                      prompt.images.size(), prompt.images.size() == 1 ? "" : "s", cells, pre.images, pre.images == 1 ? "" : "s", pre.images_encoded,
                      pre.vision_ms / 1000.0);
    }
    logf("%s %s effort=%s%s: prompt %d tok%s (reused %d from %s, computed %d in %.1f s = %.1f tok/s%s) | generated %d tok in %.1f s = %.2f tok/s "
         "(%d B=1 + %d verify steps, %lld/%lld drafts kept; %s) | %s%s%s%s | queued %.1f s%s",
         req.remote.c_str(), model_name.c_str(), effort_name(effort), tools ? " +tools" : "", P, image_note, pre.reused, pre.source, pre.computed,
         pre.ms / 1000.0, prefill_tok_s, pre.saved ? ", snapshot saved" : "", gen.n_emitted, gen.ms / 1000.0, decode_tok_s, gen.steps_b1,
         gen.steps_verify, static_cast<long long>(gen.accepted), static_cast<long long>(gen.drafted), gen.profile.c_str(), finish,
         loop_note.empty() ? "" : ", loop guard: ", loop_note.c_str(), client_lost ? " (client disconnected)" : "", (t_start - t_arrive) / 1000.0, fpga_note);

    std::lock_guard<std::mutex> lk(stats_.mu);
    stats_.requests += 1;
    stats_.cancelled += client_lost;
    stats_.prompt_tokens += static_cast<uint64_t>(P);
    stats_.cached_tokens += static_cast<uint64_t>(pre.reused);
    stats_.completion_tokens += static_cast<uint64_t>(gen.n_emitted);
    if (!client_lost) (std::strcmp(finish, "length") == 0 ? stats_.finish_length : std::strcmp(finish, "stop") == 0 ? stats_.finish_stop : stats_.finish_tool_calls) += 1;
    stats_.loop_closed += gen.loop_closed_at != 0;
    stats_.loop_stopped += gen.loop_stopped_at != 0;
    stats_.loop_copied += gen.loop_copy_at != 0;
    const std::string_view src = pre.source;
    (src == "live" ? stats_.reuse_live : src == "ram" ? stats_.reuse_ram : src == "disk" ? stats_.reuse_disk : stats_.reuse_none) += 1;
    if (pre.computed > 0) stats_.last_prefill_tok_s = prefill_tok_s;
    if (gen.n_emitted > 0) stats_.last_decode_tok_s = decode_tok_s;
    stats_.last_temp_c = temp_c;
    stats_.n_past = s_.n_past();
    stats_.ram_checkpoints = s_.ram_checkpoints();
    stats_.cache = s_.cache_stats();
}

HANDLE g_stop_event = nullptr;

BOOL WINAPI on_console_ctrl(DWORD) {
    if (g_stop_event) SetEvent(g_stop_event);
    return TRUE;
}

int run(const Options& o) {
    if (!o.log_file.empty()) {
        if (!std::freopen(o.log_file.c_str(), "a", stdout)) throw std::runtime_error("cannot open --log-file " + o.log_file);
        _dup2(_fileno(stdout), _fileno(stderr));
        std::setvbuf(stderr, nullptr, _IONBF, 0);
    }
    if (o.high_priority) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetConsoleOutputCP(CP_UTF8);
    g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(on_console_ctrl, TRUE);

    Session session(o);
    Api api(session, g_stop_event);
    {
        std::lock_guard<std::mutex> lk(api.stats().mu);
        api.stats().cache = session.cache_stats();
    }
    HttpOptions ho;
    ho.host = o.host;
    ho.port = o.port;
    HttpServer http(ho, [&](const HttpRequest& req, HttpResponse& res) { api.handle(req, res); });
    http.start();
    session.start_warmup();
    logf("tritfabric_server: %s", session.describe().c_str());
    logf("listening on http://%s:%d/v1 (model id \"%s\"%s)", o.host.c_str(), o.port, o.alias.c_str(), o.api_key.empty() ? "" : ", API key required");
    if (o.api_key.empty() && o.host != "127.0.0.1" && o.host != "localhost" && o.host != "::1")
        logf("WARNING: listening on %s without --api-key: anyone who can reach this port can use the model", o.host.c_str());

    WaitForSingleObject(g_stop_event, INFINITE);
    logf("stopping: closing connections");
    http.stop();
    {
        std::unique_lock<std::timed_mutex> lock(session.mutex(), std::defer_lock);
        if (lock.try_lock_for(std::chrono::seconds(60))) session.park("shutdown");
        else logf("the engine is still busy after 60 s: exiting without parking the conversation");
    }
    logf("stopped");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    // agent turns are a few hundred to a few thousand tokens: the ADR 0007 prefill map pays off far below the CLI's
    // 4096-token default (the switch costs ~0.1 s each way); --fpga-prefill-min overrides
    o.fpga.prefill_min = 64;
    if (!parse_args(argc, argv, o)) {
        usage();
        return 2;
    }
    try {
        return run(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tritfabric_server: error: %s\n", e.what());
        return 1;
    }
}
