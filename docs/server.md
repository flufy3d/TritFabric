# TritFabric server (`tritfabric_server`)

An OpenAI-compatible HTTP server on the TritFabric engine: one model
(`AitherZeal-35B-v2-PTQ1_0-MoTE`), text and images in, text out, CPU + FPGA 1768 or CPU only, no GPU. Source:
[`host/src/server/`](../host/src/server); Winsock HTTP/1.1 + Server-Sent Events, the Qwen4 chat template and tool-call
format in C++, and for pictures the model's vision tower ([`host/src/vision/`](../host/src/vision)) with the vendored
`stb_image` decoder.

- [Start, stop, status](#start-stop-status)
- [API](#api)
- [Reasoning effort](#reasoning-effort)
- [Sampling](#sampling)
- [Loop guard](#loop-guard)
- [Image input](#image-input)
- [Prefix cache](#prefix-cache-what-is-not-recomputed)
- [opencode](#opencode)
- [Performance and tuning](#performance-and-tuning)
- [Limits](#limits)

## Start, stop, status

```powershell
pwsh -File scripts\start_server.ps1            # start in the background (no-op when it already runs)
pwsh -File scripts\start_server.ps1 -Status    # PID, endpoint, GET /stats
pwsh -File scripts\start_server.ps1 -Stop      # graceful stop; the current conversation is parked in the disk cache
pwsh -File scripts\start_server.ps1 -Restart   # stop, then start with the options given
```

`start_server.ps1` builds `tritfabric_server.exe` if it does not exist yet, picks the backend, starts the server
detached from the terminal, waits for `/health` and prints the endpoint. Options:

| Option | Default | Meaning |
|---|---|---|
| `-Backend auto\|fpga\|host` | `auto` | `auto`: FPGA 1768 when the board enumerates (PCI `1172:E003`, `tf_shell.sof` programmed) and `runs\fpga-images-rebal` exists, else host-only. The script never programs or flashes the board. |
| `-Port`, `-BindHost` | `8080`, `127.0.0.1` | `-BindHost 0.0.0.0` listens on every interface: set `-ApiKey`. |
| `-ApiKey KEY` | none | Requires `Authorization: Bearer KEY` on everything except `/health`. |
| `-Ctx N` | `65536` | Context window in tokens (multiple of 4). `131072` is supported (+0.77 GiB of Q8 KV). |
| `-Effort off\|low\|high\|xhigh` | `high` | Reasoning effort of requests that do not ask for one. |
| `-Threads`, `-PrefillThreads`, `-Priority` | `6`, `12`, `high` | See [Performance and tuning](#performance-and-tuning). |
| `-SpecK K` | `3` | Lossless n-gram speculation, up to K drafts per step (`0` = off). |
| `-CacheGb G`, `-CacheDir DIR` | `8`, `runs\server-cache` | Disk budget and location of the prefix snapshot cache (`0` = off). |
| `-Alias NAME` | `aitherzeal-35b` | Model id reported by `/v1/models`. |
| `-Model PATH`, `-ModelDir DIR` | `C:\TritFabric\models` | Where the GGUF is read from: `-Model`, else `$env:TRITFABRIC_MODEL`, else `-ModelDir` if the file is there, else `models\qwen4-ternary\`. **Keep it on an SSD** (see [Performance and tuning](#performance-and-tuning)); the script prints a note when it sits on a hard disk. |
| `-Mmproj auto\|off\|PATH` | `auto` | [Image input](#image-input): the vision projector GGUF. `auto` takes `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (else `-F16.gguf`) from the model's directory and serves text only when there is none; `off` forces text only. |
| `-ImageMaxTokens N` | `1024` | A picture larger than N tokens (one per 32 × 32 pixels) is scaled down to N. |
| `-Foreground` | off | Run in the console (Ctrl+C stops it) instead of the background. |
| `-ExtraArgs '...'` | none | More `tritfabric_server.exe` options, e.g. `-ExtraArgs '--temp 0.7 --top-k 40'` (`tritfabric_server --help`). |

Logs: `runs\server\server-<timestamp>.log`, one line per request (prompt tokens, how many were reused and from where,
prefill and decode tok/s, the three most expensive engine buckets, FPGA die temperature). The server has no TLS: for
anything beyond a trusted LAN put a reverse proxy in front of it.

## API

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | Streaming (`"stream": true`, SSE) or not. `messages` with `system` / `developer` / `user` / `assistant` / `tool` roles, `tools` + `tool_calls` (OpenAI function-calling format), `reasoning_content` in and out, `image_url` content parts in `user` and `tool` messages (see [Image input](#image-input)). |
| `GET /v1/models` | The alias, plus `alias:off`, `alias:low`, `alias:high`, `alias:xhigh` (effort by model name for clients that cannot send a reasoning parameter). Each entry lists `input_modalities` (`["text"]`, or `["text", "image"]` with a projector). |
| `GET /health` | `{"status":"ok","busy":false}`; never needs the API key. |
| `GET /stats` | Requests, tokens (prompt / cached / completion), where reused prefixes came from, how responses ended (`finish`: `stop` / `length` / `tool_calls`), loop guard actions, last prefill / decode tok/s, disk cache fill, process memory, image counters (`images`: received, run through the vision tower, embedding cache hits; only with a projector), FPGA die temperature. |
| `POST /admin/shutdown` | Graceful stop; accepted from the local machine only. |

Request fields of `/v1/chat/completions`:

| Field | Behaviour |
|---|---|
| `max_completion_tokens` / `max_tokens` | Cap on generated tokens (reasoning included); default: whatever fits the context. |
| `temperature`, `top_p`, `top_k`, `seed` | Sampling. Defaults depend on the reasoning effort: 0.6 / 0.95 / 20 with thinking, 0.7 / 0.8 / 20 at `off` (see [Sampling](#sampling)). `temperature: 0` is greedy. |
| `presence_penalty`, `frequency_penalty` | OpenAI penalties, −2 … 2, default 0 (see [Sampling](#sampling)). |
| `loop_guard` | Tokens of back-to-back repetition after which a circling response is cut short; `0` / `false` = off for this request, the check for copies of earlier agent turns included (see [Loop guard](#loop-guard)). Default: the server's `--loop-guard` (1,024). |
| `reasoning_effort`, `enable_thinking`, `chat_template_kwargs`, `reasoning.effort`, `thinking.type` | See [Reasoning effort](#reasoning-effort). |
| `tools`, `tool_choice` | `tool_choice: "none"` hides the tools; other values behave like `"auto"`. |
| `stop` | String or array of strings; applies to the answer text. |
| `stream_options.include_usage` | Adds the final usage chunk (with `timings`). |

The response carries `usage` (with `prompt_tokens_details.cached_tokens` and
`completion_tokens_details.reasoning_tokens`) and a `timings` object (`cache_source`, `cache_n`, `prompt_n`,
`prompt_per_second`, `predicted_n`, `predicted_per_second`, `loop_guard` when the [loop guard](#loop-guard) acted, and
`image_n`, `image_tokens`, `image_encoded_n`, `image_encode_ms` for a prompt with pictures). Reasoning text is returned as
`message.reasoning_content` / `delta.reasoning_content`, separate from `content`. A prompt that does not fit answers
HTTP 400 with `code: "context_length_exceeded"`. While a long prompt is processed, a streaming response receives SSE
comment lines (`: prefill 2048/9962`) so clients and proxies do not time out; a client that disconnects stops the work.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "aitherzeal-35b", "reasoning_effort": "low", "stream": true,
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

## Reasoning effort

The model's chat template has four reasoning efforts, set in its first system block
(`Reasoning effort is set to <effort>.`): `off` (no thinking; the template pre-closes `<think></think>`), `low`,
`high` (the template's default) and `xhigh`. The server takes the effort from, in order of precedence:

1. `chat_template_kwargs.enable_thinking` / `enable_thinking` / `thinking.type` (`false` / `"disabled"` = `off`);
2. `chat_template_kwargs.reasoning_effort`, `reasoning.effort`, `reasoning_effort`;
3. a `:off` / `:low` / `:high` / `:xhigh` suffix on the model name;
4. the server default (`-Effort`, `--reasoning-effort`).

Accepted synonyms: `none`, `minimal`, `disabled` = `off`; `medium` = `high`; `max` = `xhigh`. Anything else is a 400.

The effort is part of the first tokens of the prompt, so **changing it changes the whole prefix**: the first request
at a new effort recomputes the system prompt (once; after that each effort has its own cached prefix, see below).

## Sampling

A request that does not set `temperature` / `top_p` / `top_k` gets the server's default for its reasoning effort:

| Effort | temperature | top-p | top-k |
|---|---:|---:|---:|
| `low`, `high`, `xhigh` | 0.6 | 0.95 (GGUF) | 20 (GGUF) |
| `off` | 0.7 | 0.8 | 20 (GGUF) |

The GGUF's own `general.sampling.*` values (1.0 / 0.95 / 20) are the BF16 base model's thinking-mode recommendation;
0.7 / 0.8 is the base model card's non-thinking recommendation. The served model is a 1.75 bpw student of the base
model, and sampling it at temperature 1 costs accuracy, so the server does not take the temperature from the GGUF.
`--temp`, `--top-p` and `--top-k` (`-ExtraArgs '--temp 0.3'`) replace the default of every effort; a request's own
fields win over both.

Measured through the HTTP API on the FPGA box (2026-12-10) with
[`benchmarks/run_server_sampling.py`](../benchmarks/run_server_sampling.py). Each run is 40 auto-graded tasks (24
variable-tracking arithmetic chains, 16 Python output predictions) with one fixed seed; a row with 80 is two seeds.
Next to the correct answers the report counts the two ways such a model degenerates: responses that **hit the token
limit** (1,500 tokens with thinking, 700 at `off`) and responses with a **repeated block** (at least 200 characters
that are one block written back to back four times or more):

| Effort | Sampling | Correct | Hit the token limit | Repeated block |
|---|---|---:|---:|---:|
| `low` | greedy | 30 / 40 | 0 | 0 |
| `low` | temperature 0.3, top-p 0.95 | 28 / 40 | 0 | 0 |
| `low` | temperature 0.6, top-p 0.95 (**default**) | 54 / 80 | 0 | 0 |
| `low` | temperature 1.0, top-p 0.95 (GGUF) | 24 / 40 | 0 | 0 |
| `off` | greedy | 27 / 40 | 0 | 0 |
| `off` | temperature 0.7, top-p 0.8 (**default**) | 53 / 80 | 1 | 1 |
| `off` | temperature 0.7, top-p 0.8, `presence_penalty` 1.5 | 56 / 80 | 0 | 0 |
| `off` | temperature 1.0, top-p 0.95 (GGUF) | 45 / 80 | 1 | 1 |

Paired by task with the same seed, temperature 1.0 loses 6 tasks against greedy and gains none at `low`, and loses 10
against 0.7 / 0.8 and gains 2 at `off`; 0.3 and 0.6 are level (2 each way). The arithmetic chains are solved at every
setting with thinking; the losses are in the program-tracing tasks. The runs are small: they show the direction, not
the size. A request without sampling fields reproduces the explicit 0.7 / 0.8 / 20 run text for text (40 / 40).

The two columns are kept apart because they fail differently. Both responses that hit the limit here are loops (a
10-character block 66 times, a 12-character block 69 times), both in the answer at `off`, both wrong: 2 of 520
answers. With thinking, none of 200 answers repeated or reached 1,500 tokens — but at a 700-token limit several
thinking answers were cut in the middle of long, sound reasoning, which a single "length" count would have reported
as the same failure. These runs predate the [loop guard](#loop-guard), whose default of 1,024 tokens is above either
limit.

**Penalties.** `presence_penalty` and `frequency_penalty` follow the OpenAI definition over the tokens generated so
far in the response (reasoning included, the prompt not): a token that was already generated loses
`presence_penalty` from its logit once and `frequency_penalty` per occurrence, before top-k / temperature / top-p.
The template's control and tag tokens (`<|im_end|>`, `</think>`, `<tool_call>` …) are never penalized, so a penalty
cannot keep a response from closing its reasoning, making a second tool call or ending. Both are 0 by default;
`--presence-penalty` / `--frequency-penalty` set the default of requests that do not send their own. The n-gram
speculation stays lossless with penalties: each draft row is sampled with the counts of the tokens before it.
`repetition_penalty` (the multiplicative variant) is not implemented.

The base model card recommends `presence_penalty` 1.5 without thinking, against endless repetition. In the table
above it does no harm (56 / 80 against 53 / 80; the one run that repeated itself up to the token limit ends normally
with it). It stays off by default because its effect on long code output has not been measured; turn it on with
`-ExtraArgs '--presence-penalty 1.5'` or per request.

## Loop guard

A model this compressed sometimes does not stop: it writes the same block of tokens again and again until the token
limit (`5974 + 75 = ` 69 times in a row in the sampling runs above; one 8,192-token response in real use kept the next
request waiting for eight minutes). The server holds one sequence, so everything queues behind such a response. In
agent use it also circles across responses: each response is short and well formed, but it is the previous one again,
word for word, reasoning and tool call alike, so the tool result cannot change and the agent never moves on. The loop
guard (`host/src/server/loop_guard.hpp`) ends both:

| What it sees | What the server does | When |
|---|---|---:|
| reasoning circles (inside `<think>`) | closes the block: the next token is forced to `</think>` and the model goes on to its answer | N / 4 (256) tokens of repetition |
| reasoning copies a previous turn of the same agent task | writes a note into the reasoning ("Wait, this is the same step I already took, and it will give the same result again. Repeating it will not help, so I will stop here and tell the user what I found and where I am stuck.") and closes the block: the answer reports instead of running the step again | 48 tokens copied in a row |
| answer or tool call circles | ends the response with `finish_reason: "length"` | N (1,024) tokens of repetition |

"Repetition" is exact: the generated tokens of that part of the response end in one block of at most 512 tokens
written back to back at least 4 times, and the repeats cover the token count above. "A previous turn" is one of the
last three assistant messages after the user's last message (an agent's earlier steps), as the prompt holds it; only
the reasoning is compared with it, since an answer or tool call may legitimately repeat a turn (code written again,
a tool call retried). N is `--loop-guard` (`-ExtraArgs '--loop-guard 2048'`, `0` = off) or the request's
`loop_guard`; values below 64 are raised to 64; `0` also turns off the copy check. The logits are not touched, so a
response that does not circle is exactly what it would be without the guard, and the n-gram speculation stays
lossless (the note and the forced `</think>` are fed as their own drafts). The note is part of the reasoning the
client receives. When the guard acts, the response's `timings.loop_guard` says what it did (`copy`, `reasoning`,
`answer`, joined with `+`), the request log line says the same, and `/stats` counts it (`reasoning_closed`,
`responses_ended`, `copies_stopped`). A request without earlier agent turns costs nothing extra; with them, the
check is one pass over at most three turns per reasoning token.

**Copies across turns, measured** (host-only, 2026-12-13). A real opencode session at the default sampling: asked
for "the primes below 100", the model sieved, misread its result, and wrote the same 770 characters of reasoning and
the same tool call three turns in a row until the user stopped it. The conversation up to its fourth turn, replayed
with six seeds: without the guard the fifth turn repeats the fourth one's tool call 6 / 6 (2 byte-identical, about
20 s each); with it the reasoning is closed after 48 copied tokens and the answer tells the user what went wrong and
stops, 6 / 6, in 11 – 30 s, without a tool call.

**Tried and dropped** (same day, same setup). Blocking the copied token instead, so that the model "tries something
different": with no better idea it wrote the note itself over and over and then a counting list up to the token
limit (4 / 6 responses, about 3 minutes each). Within one response, a note before the forced `</think>` and blocking
the token that would continue a circling answer once (before ending it): on the 22 IFEval prompts whose responses
looped at effort `high` (same seeds, host-only, against the unchanged server) 8 correct and 8 ending in a loop
against 10 and 10; no measurable gain at this size, so the behaviour stays as measured before. Responses in which the
guard did not act were byte-identical between the two servers (7 / 7).

The final build was checked against the unchanged one on 7 of those prompts in which the old guard acted (4 reasoning
blocks closed, 2 answers ended, 1 untouched): byte-identical responses, 7 / 7. Without earlier agent turns in the
request, nothing changed.

Earlier measurements (host-only, temperature 0, 2026-12-10): a prompt that sends the reasoning into a 123-token
paragraph repeated word for word produces 1,200 of 1,200 tokens of reasoning and no answer without the guard; with
the default the block is closed at the fourth repeat (after 1,015 tokens) and the model writes its answer. An answer
that is one word over and over ends after 65 tokens at `"loop_guard": 64`; 300 tokens of the same repetition pass the
default untouched, and an answer that does not circle is the same text with the guard on or off. On the FPGA box, the
two loops of the sampling runs replayed with their seeds and a 2,000-token limit end after 1,024 and 1,063 tokens
(the first: 41 s, against 77 s and 2,000 tokens with `"loop_guard": 0`).

N is long on purpose: text that repeats for a good reason (a table of zeros, "print this line 100 times") has to fit
under it, and a response cut by the guard is incomplete. A client that needs more than 1,024 tokens of exact
repetition sends `"loop_guard": 0`. Not caught: a loop that changes a little every round (a counter in each line), a
reasoning block that circles in different words each time, and an answer or tool call that repeats a previous turn
while its reasoning does not.

## Image input

The model reads pictures: screenshots, photos of a screen, diagrams, scans. Its vision tower is a separate file of the
same Hugging Face repository, `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (614 MB; `-F16.gguf`, 899 MB, works as well). Put it
next to the model ([`models/README.md`](../models/README.md)) and `start_server.ps1` passes it on as `--mmproj`.

Send a picture as an OpenAI `image_url` content part with a `data:` URL, in a `user` message (or in a `tool` message, for
a tool that returns a screenshot). PNG, JPEG, BMP, GIF (first frame), TGA, PSD, HDR and PNM decode; several pictures per
message and per conversation are fine. Remote `http(s)` URLs are not fetched (HTTP 400): the server never makes outbound
requests.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "aitherzeal-35b", "reasoning_effort": "off",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}},
    {"type": "text", "text": "What does the error in this screenshot say?"}]}]}'
```

**What a picture costs.** It is resized to a multiple of 32 pixels per side (aspect ratio kept, Pillow bicubic) and takes
one token per 32 × 32 pixels: 640 × 384 → 240 tokens, 1280 × 800 → 1,000. A picture above `--image-max-tokens` (default
1,024; the projector itself allows 4,096) is scaled down to fit, one below 16 tokens is scaled up. Each new picture goes
through the 27-layer vision tower on the CPU and then through the trunk like any other tokens. Measured on the dev box
(FPGA backend, 12 prefill threads, high priority, 2026-12-11):

| Picture | Tokens | Vision tower | Trunk prefill of its tokens | Total before the first answer token |
|---|---:|---:|---:|---:|
| 640 × 384 screenshot | 240 | 2.5 s | 3.3 s | ~6 s |
| 1280 × 800 screenshot | 1,000 | 14.4 s | 10.7 s | ~25 s |

The tower's time grows a little faster than the token count (its attention is quadratic: 0.3 s of the 2.5 s, 5.5 s of the
14.4 s). Decoding afterwards runs at the usual speed for that context length. A 1,080p screenshot is scaled to about
1344 × 736 (966 tokens); small text stays legible down to roughly 12 px glyph height after scaling, so raise
`-ImageMaxTokens` for dense full-screen captures (2,048 tokens: about a minute per picture).

**A picture is paid for once.** Its cells live in the KV cache like text, so the [prefix cache](#prefix-cache-what-is-not-recomputed)
covers them: the next turn of the conversation reuses them from the live state, and a conversation restored from a RAM
checkpoint or a disk snapshot brings its pictures along (the log line says `0 images computed`). A picture is identified by
a hash of its file bytes; the same picture at the same place in another conversation matches a cached prefix exactly like
the same text would, a different picture never does. When a prompt with a known picture does have to be recomputed, the
tower is skipped: the embeddings of recently seen pictures are kept in RAM (`--image-cache-mb`, default 128 MiB, 2 MiB
per 256 tokens).

**What a text-only session pays: nothing.** Without a projector file the feature does not exist (image parts answer HTTP
400). With one, the server records its path at startup and nothing else: the file is mapped when the first picture
arrives, its weights are paged in by that first encode (about 2 s more on a cold file), and the tower borrows the engine's
thread pool for the seconds it runs — no thread, no buffer and no branch of the decode loop belongs to it otherwise. The
text path's kernels are the same code as before; an A/B of the two builds (decode at 8k context, six interleaved pairs)
measured 76.6 and 76.5 ms per token. After a picture, the mapped projector (614 MB of file-backed pages) and the
embedding cache stay until the OS wants the memory back.

**Numerics.** The tower is bit-exact to the `llama.cpp` oracle's `mtmd` library, from the decoded pixels to the
embeddings, and the trunk treats image cells exactly as the oracle's embedding batch does (2-D rotary positions, one
sequence position per picture row / column block, the image token in the n-gram lookup): for the same picture and prompt
the logits and the greedy tokens are identical ([`reports/m7-image-input.md`](../reports/m7-image-input.md)).

Server options: `--mmproj PATH`, `--image-max-tokens N` (1024), `--image-min-tokens N` (16), `--image-cache-mb M` (128).

## Prefix cache: what is not recomputed

The engine holds one sequence (full Q8 KV + f32 recurrent state), so requests run one at a time, and a request only
computes the part of its prompt that no cache covers. Three layers, checked on every request:

| Layer | What it holds | Hit when | Cost of a hit |
|---|---|---|---|
| **live** | the state of the last request, generated tokens included | the new prompt extends it (the client sends the previous turn back unchanged, reasoning included) | nothing |
| **RAM checkpoint** | the 63 MiB recurrent state at the end of each of the last 3 prompts (`--ram-checkpoints`), and at a branch point (below) | the new prompt shares that prompt but not what was generated after it (reasoning not sent back, answer regenerated or edited), or shares the opening up to the branch point | ~10 ms |
| **disk snapshot** | full state files in `runs\server-cache` (survive restarts) | the new prompt starts with a stored prefix that is at least 256 tokens longer than what RAM offers | ~0.1 s per 10k tokens from the OS file cache |

Disk snapshots are written at four points:

- **system prefix**: the end of the leading system block (reasoning effort + tool definitions + system prompt), the
  first time a setup is seen. A new session with the same client, project and effort starts from it;
- **prompt**: right after a prefill that had to compute at least 4,096 new tokens (`--cache-save-new`);
- **conversation**: when a different prompt arrives (another session, or a client's side request) or the server
  stops, the conversation the engine is leaving is parked at its last prompt. A newer parked point of the same
  conversation replaces the older one;
- **branch point**: a prompt that shares a long opening with a cached prompt and then parts from it — the same
  client in another working directory or on another day (the system prompts differ in their last ~130 of ~9,800
  tokens), the same document with another question. The recurrent state exists only while the prefill passes a
  position, so the prompt that parts still computes its prefix, and the server pauses that prefill inside the shared
  opening (at the last multiple of 256 tokens, so that prompts parting within a few tokens of each other share one
  point) to write a snapshot. The next prompt with that opening starts there and computes at most 255 tokens plus
  its own tail. A branch point is written only when it is at least `--cache-min-tokens` ahead of what the request
  restored.

Prefixes shorter than 1,024 tokens (`--cache-min-tokens`) are never written: recomputing them is cheaper than a file.

**Size limit.** The cache has a fixed byte budget (`-CacheGb`, default 8 GiB). A snapshot costs about 63 MiB plus
13 KiB per token (10k tokens: 193 MB; 64k: ~0.9 GB; 128k: 1.7 GB). When a save takes the cache over the budget, the
**least recently used snapshots are deleted first** (a hit refreshes a snapshot; the one just written is kept).
Deleting `runs\server-cache` at any time is safe.

What does *not* hit the cache: a prompt that differs early (another effort, a changed tool list), and the first
prompt that parts from a cached one (a system prompt with a new date or working directory at its end, history the
client rewrote, a second question about a document): it is recomputed from the last saved point that still matches.
A state can be resumed only exactly at a saved point, never between two.

## opencode

Tested with opencode 2.3.2. Add the provider to `~/.config/opencode/opencode.jsonc` (or a project `opencode.jsonc`):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "tritfabric": {
      "name": "TritFabric (local)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },   // add "apiKey" when the server has -ApiKey
      "models": {
        "aitherzeal-35b": {
          "name": "AitherZeal 35B (CPU + FPGA 1768)",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],   // ["text"] for a server without the vision projector
            "output": ["text"],
            "temperature": true,
            "reasoning": { "supported": true, "effort": ["off", "low", "high", "xhigh"] }
          },
          "compatibility": { "reasoningField": "reasoning_content" },
          "limit": { "context": 65536, "output": 8192 },
          "cost": { "input": 0, "output": 0 }
        }
      }
    }
  }
}
```

- Pick the model with `/models` in the TUI, or `opencode run -m tritfabric/aitherzeal-35b "..."`.
- **Reasoning effort:** `ctrl+t` cycles the variants `off` / `low` / `high` / `xhigh` (each is sent as
  `reasoning_effort`); on the command line `-m "tritfabric/aitherzeal-35b#low"`. Without a variant the server's default
  (`high`) applies.
- `reasoningField` makes opencode send the reasoning of earlier turns back, which is what the template expects and
  what lets the next request continue the live state instead of rewinding to a checkpoint.
- **Pictures:** `"input": ["text", "image"]` is what lets opencode attach them (paste or drag a picture into the prompt,
  or `opencode run -f screenshot.png "..."`); with `["text"]` it refuses before anything reaches the server. See
  [Image input](#image-input) for what a picture costs.
- Keep `limit.context` equal to the server's `-Ctx`; opencode compacts the conversation before it overflows.
- opencode's system prompt and tool definitions are about 10k tokens. The first request of a setup computes them
  (~1.8 min at 95 tok/s on the FPGA box), every later session restores them from the disk cache in ~0.1 s. The
  working directory and the date sit at the end of that prompt: the second project (or day) computes it once more
  and leaves a branch point, from the third on a new project starts from that point and computes a few hundred
  tokens.
- On the first message of a session opencode also asks the same model for a title (a second, small request). The
  server queues it, parks the main conversation on disk if it has to switch, and restores it afterwards. To keep it
  off the local model, point the title agent at another one: `"agents": { "title": { "model": "<provider>/<model>" } }`.

Any other OpenAI-compatible client (Open WebUI, the `openai` SDK, `curl`) works with base URL
`http://127.0.0.1:8080/v1` and any model name.

## Performance and tuning

Measured through the HTTP API on the dev box (i7-5820K, 32 GB DDR4-2133, model on a Samsung 850 PRO SATA SSD unless a
row says HDD, FPGA 1768 with `tf_shell.sof` @ 175 MHz,
decode map `runs\fpga-images-rebal`, ADR 0007 prefill map, release build, 2026-12-09; the box also runs other
services). These are single smoke measurements of the server path, not the 3-rep medians of the milestone reports:

| What | Setting | Result |
|---|---|---|
| Decode, warm pages, `B = 1` greedy, 137 tokens | 6 threads, high priority (default) | 20.7 – 21.0 tok/s |
| | 12 threads, high priority | 21.0 – 23.1 tok/s |
| | 6 threads, normal priority | 17.7 – 19.0 tok/s |
| | 12 threads, normal priority | 4.9 – 5.6 tok/s |
| Text seen for the first time, 10,411-token context, 196 tokens | model on the SSD (default) | prefill 93.5 tok/s (111.4 s), decode 16.4 tok/s; repeated: 17.9 tok/s |
| Same request before / after moving the GGUF, 11,158-token context, 216 tokens | model on the HDD | prefill 22.7 tok/s (491.8 s), decode 6.47 tok/s (`ple` 86.9 ms/step) |
| | model on the SSD, minutes after the copy | prefill 91.3 tok/s (122.2 s), decode 11.96 tok/s |
| | model on the SSD, pages resident, 6 / 12 decode threads | 18.0 / 20.2 tok/s |
| Startup with the model on the SSD | hot weights pinned / PLE table read | 8.8 s / 2 s (file already in the OS cache) |
| Cold prefill, 10,468-token prompt (PLE rows already cached) | 12 prefill threads, high priority (default) | 94.7 tok/s (110.6 s) |
| | 6 prefill threads, high priority | 37.9 tok/s (276.5 s) |
| New opencode session, 9,940-token system prefix | restored from the disk cache | 87 ms (192 MB snapshot) |
| opencode in a directory it has not run in (2026-12-10), 9,962-token prompt that parts from the cached ones near its end | computed from scratch; branch point written at 9,472 tokens (186 MB in 0.4 s) | 107.7 s (92.5 tok/s); `opencode run` 121 s wall |
| opencode in the next new directory, 9,964-token prompt | branch point restored from disk in 71 ms, 492 tokens computed | 6.1 s; `opencode run` 17 s wall |
| Snapshot write, 10k tokens | to the HDD cache directory | 193 MB in 0.4 – 0.5 s |
| Startup, hot weights already in the OS file cache | 8.81 GiB read and pinned | 16.2 s |
| opencode session at `off`: title, one `read` tool turn, answer | system prefix from the disk cache | 14.7 s wall |
| Process memory at `n_ctx` 65536 | working set / private commit | 11.6 GiB / 3.3 GiB |
| FPGA die temperature | after the 10k prefill | 63.2 °C |

- **Threads and priority.** The engine's thread pool spins between parallel phases, so a preempted thread stalls
  every phase. On a machine that runs anything else, 12 decode threads at normal priority collapse (5 tok/s); 6
  threads (one per physical core) at high priority are steady and leave six logical CPUs to the rest of the system,
  the client included. Prefill has long phases and scales to all 12. Hence the defaults `--threads 6
  --threads-prefill 12 --priority high`. During a long prefill the machine is busy on every logical CPU.
- **Memory.** The 23.5 GB model file is memory-mapped, and where its pages are decides the speed:
  - *Hot weights* (trunk, `lm_head`, embeddings, routed experts: 8.8 GiB) are read by every token. At startup the
    server reads them with large sequential reads and pins them in RAM (`VirtualLock`; `--no-lock-weights` /
    `--no-prefault` turn this off). Left to demand paging, a cold start reads them through twelve threads' page
    faults — 7 MB/s from the HDD here, minutes of stall on the first long prompt — and file-cache pressure evicts
    them again later.
  - *The PLE table* (13.1 GiB per-layer n-gram embeddings) is read 16 rows per token at random offsets: from a cold
    file cache on an HDD that is 16 seeks per token (3 tok/s, `ple` ~260 ms/step in the request log). The server
    reads the table into the OS file cache in the background after startup (71 – 81 s here; `--no-warm-ple` disables
    it, and it is skipped when the machine's RAM cannot hold the model file at all). The read pauses while a
    request runs, so a request in that first minute is slowed by its own cold rows only.
  - With 32 GB of RAM the table does not stay cached next to the pinned weights, the server's private memory and
    other applications (9.7 GB of file cache for a 14.1 GB table in a real session), so text whose n-grams were
    not touched recently pays several page faults per token. **Where the file lives decides what a fault costs.**
    On the HDD a real opencode session decoded at 6.3 – 9.8 tok/s (`ple` 41 – 79 ms/step) and its first 9.8k-token
    prompt took 344 s; on the SSD a fault is ~0.1 ms, `ple` drops out of the profile, and the same class of request
    runs at 16 – 18 tok/s with prefill at 91 – 94 tok/s. That is why the script looks for the model on an SSD path
    first. More free RAM has the same effect.
- **Speculation.** `--spec-ngram K` verifies up to K draft tokens (copied from earlier context by n-gram match) in one
  batch; a draft is kept only when the token sampled from its own logits row equals it, so the output distribution is
  unchanged. It pays off on repetitive output (code edits, quoted text) and costs nothing otherwise.
- **Numerics.** Host rows are bit-exact to the `llama.cpp` oracle and device rows to the DSP reference model, as in
  the CLI; `--fast-math` stays opt-in. Prefill batches and `B = 1` decode use different (equally valid) kernel paths,
  so the same text reached by prefill or by decode gives slightly different logits, as in `llama.cpp`.

## Limits

- One model, one sequence: requests are served one at a time in arrival order (a waiting streaming request gets
  keep-alive comments). There are no parallel slots.
- Text and images in, text out. Audio and video parts are rejected with a 400, as are images in `system` / `assistant`
  messages and remote image URLs; an image request needs the vision projector (`--mmproj`).
- `n > 1`, `logprobs`, `response_format` / JSON-schema constrained output and the legacy `/v1/completions` endpoint
  are not implemented.
- No TLS; the API key is a single shared bearer token.
- Windows only (Winsock, the FPGA driver and the engine's Win32 thread pool).
