# zonos3-longform

A standalone, zero-dependency Python 3 CLI wrapper for [Zyphra's ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (`zonos3-cli`) that makes local long-form voice synthesis reliable, accurately pronounced, and natural-sounding.

## Why this exists

Running `zonos3-cli` directly works well for short lines, but several friction points show up quickly in real usage:

1. **Silent 30-second cutoffs:** `zonos3-cli` defaults to `--max 450` (30 seconds at 15 fps), quietly cutting off longer paragraphs.
2. **Unchecked truncation:** When generation hits `--max` instead of stopping naturally, `zonos3-cli` logs `eos_frame=-1` and still exits 0.
3. **No long-form chunking:** Multi-paragraph inputs need sentence-boundary splitting and clean `ffmpeg` stitching with natural pauses.
4. **Acronym & shorthand slips:** Technical acronyms (`SQL`, `Kubernetes`, `EBITDA`, `gRPC`) and shorthand (`$1.2M`, `FY26`, `150ms`, `24/7`) often mispronounce without a word-boundary-safe lexicon.
5. **Stiff delivery:** Rigid WPM `atempo` clamping and high `--cfg-scale` flatten natural cadence and pauses.
6. **CPU contention & resilience:** Concurrent CPU renders thrash without a lock, and batch jobs benefit from an optional fallback hook.

`zonos3-longform` wraps `zonos3-cli` with dynamic `--max` frame budgeting, `eos_frame=-1` truncation detection and recovery, automatic sentence-boundary chunking + `ffmpeg` stitching, case-aware pronunciation lexicons, expressive/conversational delivery presets, `flock` concurrency locking, and an optional fallback command.

## Requirements

- **Python 3.10+** (standard library only — no `pip install` required)
- **`zonos3-cli`** and GGUF weights from [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (MIT licensed; not bundled here)
- **`ffmpeg`** and **`ffprobe`**
- **`flock`** (from `util-linux`; optional if you pass `--no-lock` or set `ZONOS3_LOCK_FILE=""`)

## Quickstart

### 1. Build `zonos3-cli` and download weights

Follow the upstream instructions in [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) to build `servers/ggml/build/zonos3-cli` and place `backbone-ptq.gguf`, `spk-encoder.gguf`, and `zac-keep2.gguf` in `servers/ggml/gguf/`.

### 2. Create a reusable speaker embedding (`.npy`)

Prepare a clean 20–30 second, 24 kHz mono reference clip (`reference.wav`) of a voice you have permission to clone, then extract its 192-d embedding once:

```bash
# Optional: resample any clean clip to 24 kHz mono WAV
ffmpeg -y -i input.wav -ac 1 -ar 24000 reference.wav

# Extract the reusable .npy embedding (takes ~40-60s on CPU)
ZONOS3_BIN=/path/to/zonos3-cli \
  ./scripts/extract-embedding.sh reference.wav speaker-embedding.npy
```

Set `ZONOS3_CPU=0` for GPU builds, or `ZONOS3_LOCK_FILE=""` on systems without `flock`.

### 3. Synthesize short or long-form speech

```bash
# Basic usage with CLI flags
./bin/zonos3-speak \
  --zonos-bin /path/to/zonos3-cli \
  --embedding speaker-embedding.npy \
  --style conversational \
  --builtin-tech-lexicon \
  --text "Our Kubernetes APIs cut SQL latency to 150ms and saved \$1.2M in FY26." \
  --out output.mp3

# From a file or stdin, configured via environment variables
export ZONOS3_BIN=/path/to/zonos3-cli
export ZONOS3_EMBEDDING=/path/to/speaker-embedding.npy

./bin/zonos3-speak --text-file script.txt --out narration.mp3
cat script.txt | ./bin/zonos3-speak --out narration.wav
```

Output format is selected by extension: `.wav` writes uncompressed PCM WAV, and any other extension encodes as MP3 (`libmp3lame -q:a 2`).

Preview how a long passage will be normalized, split, and budgeted without running inference:

```bash
./bin/zonos3-speak --text-file script.txt --builtin-tech-lexicon --style conversational --dry-run
./bin/zonos3-speak --text-file script.txt --builtin-tech-lexicon --dry-run --json
```

## Pronunciation Lexicons (`--lexicon` & `--builtin-tech-lexicon`)

Keep your scripts written in normal English and let `zonos3-speak` normalize acronyms, proper nouns, and shorthand right before synthesis:

- **Built-in technical & enterprise lexicon:** Pass `--builtin-tech-lexicon` to load [`lexicons/tech-acronyms.json`](lexicons/tech-acronyms.json), covering 100+ Data/Cloud/DevOps/AI acronyms (`SQL`, `PostgreSQL`, `Kubernetes`, `gRPC`, `GGUF`, `CI/CD`, `nginx`, `kubectl`), Enterprise/Finance terms (`TCO`, `ROI`, `EBITDA`, `CAGR`, `OpEx`, `CapEx`, `KPIs`, `CISO`), and number/unit shorthand (`$1.2M`, `FY26`, `Q3`, `150ms`, `44.1 kHz`, `10Gbps`, `24/7`, `3.5x`).
- **Custom lexicons:** Pass `--lexicon path/to/custom.json` (repeatable; or set `ZONOS3_LEXICON=a.json:b.json`). Later files override earlier ones, and `--builtin-tech-lexicon` loads first so your custom file can override any built-in term. See [`examples/pronunciations.example.json`](examples/pronunciations.example.json) for the JSON schema (`case_sensitive`, `case_insensitive`, `normalize_numbers`, and optional per-engine overrides).
- **Word-boundary & case safety:** Short uppercase acronyms (`SQL`, `AI`, `UI`, `BI`, `VP`, `TB`) use strict case-sensitive boundary matching so ordinary English words like `said`, `arms`, `table`, `apiary`, or `urban` are never touched.
- **Number/unit expansion:** Enabled by default when a lexicon is active; pass `--no-number-norm` to turn it off.

## Delivery Styles (`--style`)

Use `--style` (or `ZONOS3_STYLE`) to trade off literal tightness against natural cadence. Explicit `--cfg-scale` or `--speaking-rate` flags always override the preset.

| Style | `--cfg-scale` | `--speaking-rate` | WPM `atempo` pacing | Best for |
| `--steer` | `ZONOS3_STEER` | auto | Path to `steer.gguf` (auto-detected next to backbone when `--control`/`--control-span` is given) |
| `--control` | — | none | Repeatable `ID=DOSE` steering direction (e.g. `delivery.conversational=1.5`, `emotions.happy=2`) |
| `--control-span` | — | none | Repeatable `START:END:ID=DOSE[,ID=DOSE...]` hidden-space steering over chunk code-point range `[START,END)` |
| `--control-span-rate` | — | `1` | Frames per character for `--control-span` (requires `--control-span`) |
| `--steer-hold` | `ZONOS3_STEER_HOLD` | unset | Hold multiplier (`0..1`) after `--steer-onset` + `--steer-ramp` (values `< 1` require `steer_release` in `steer.gguf`) |
| `--steer-onset` | `ZONOS3_STEER_ONSET` | unset | Seconds (`0..600`) at full dose before ramping down to `--steer-hold` |
| `--steer-ramp` | `ZONOS3_STEER_RAMP` | unset | Ramp duration in seconds (`0..600`) to `--steer-hold` |
| --- | --- | --- | --- | --- |
| `neutral` *(default)* | `2.0` | `12.5` | Rigid fit to target WPM (`0.80x–1.20x`) | Backward-compatible, uniform narration |
| `conversational` | `1.5` | `13.5` | Soft band (`0.85x–1.20x` untouched at `1.0x`) | Natural briefings, updates, spoken replies |
| `expressive` | `1.3` | `11.5` | Wide soft band (`0.75x–1.30x` untouched at `1.0x`) | Dramatic readings, storytelling, theatrical beats |

**Writing for the ear:** Even more than audio parameters, phrasing drives natural delivery. Favor shorter sentences, everyday contractions (*"we're"*, *"it's"*, *"don't"*), varied sentence length, and punctuation that mirrors real breath pauses instead of dense memo prose.

## CLI Reference

| Flag | Env var | Default | Description |
| --- | --- | --- | --- |
| `--text TEXT` | — | — | Inline text to synthesize |
| `--text-file PATH` | — | — | Read UTF-8 text from file (`-` for stdin) |
| `-o, --out PATH` | — | — | Output path (`.wav` for WAV; other extensions encode as MP3; required unless `--dry-run`) |
| `--embedding PATH` | `ZONOS3_EMBEDDING` | — | Path to `.npy` speaker embedding |
| `--zonos-bin PATH` | `ZONOS3_BIN` | `PATH` lookup | Path or command name for `zonos3-cli` |
| `--model PATH` | `ZONOS3_MODEL` | `../gguf/backbone-ptq.gguf` | Path to backbone GGUF relative to `realpath(zonos3-cli)` or explicit |
| `--no-cpu` | — | off | Omit `--cpu` for GPU builds |
| `--style STYLE` | `ZONOS3_STYLE` | `neutral` | Delivery preset: `neutral`, `conversational`, or `expressive` |
| `--lexicon PATH` | `ZONOS3_LEXICON` | — | JSON pronunciation lexicon (repeatable; env supports `:`-separated paths) |
| `--builtin-tech-lexicon` | — | off | Load bundled `lexicons/tech-acronyms.json` before `--lexicon` files |
| `--no-number-norm` | — | off | Disable currency, unit, and fiscal-year expansion |
| `--wpm FLOAT` | `ZONOS3_WPM` | `140` | Target WPM for dynamic `--max` and time-fit (must be `> 0`) |
| `--speaking-rate FLOAT` | `ZONOS3_SPEAKING_RATE` | preset (`12.5`) | Passed to `zonos3-cli --speaking-rate` (must be `> 0`) |
| `--cfg-scale FLOAT` | `ZONOS3_CFG_SCALE` | preset (`2`) | Passed to `zonos3-cli --cfg-scale` (must be `>= 0`) |
| `--loudness FLOAT` | `ZONOS3_LOUDNESS` | unset | Optional `zonos3-cli --loudness` LUFS conditioning value |
| `--fmax FLOAT` | `ZONOS3_FMAX` | unset | Optional `zonos3-cli --fmax` Hz conditioning value (`> 0`) |
| `--silence-prefill INT` | `ZONOS3_SILENCE_PREFILL` | unset | Optional `zonos3-cli --silence-prefill` codec-silence frames (`>= 0`) |
| `--headroom-db FLOAT` | `ZONOS3_HEADROOM_DB` | unset | Optional `zonos3-cli --headroom-db` attenuation (`0..24`) |
| `--seed INT` | `ZONOS3_SEED` | `2` | Passed to `zonos3-cli --seed` |
| `--max-chunk-words INT` | `ZONOS3_MAX_CHUNK_WORDS` | `100` | Word threshold for sentence-boundary splitting (`>= 1`) |
| `--safe-max-frames INT` | `ZONOS3_SAFE_MAX_FRAMES` | `1800` | Hard upper cap on `--max` at 15 fps (`>= 1`; 1800 = 120s) |
| `--pause-ms INT` | `ZONOS3_PAUSE_MS` | `200` | Silence inserted between stitched chunks in ms (`>= 0`) |
| `--no-time-fit` | — | off | Disable `atempo` WPM pacing pass completely |
| `--lock-file PATH` | `ZONOS3_LOCK_FILE` | `/tmp/zonos3.lock` | `flock` file path to serialize CPU renders |
| `--lock-timeout INT` | `ZONOS3_LOCK_TIMEOUT` | `3600` | Seconds to wait for `flock` (`>= 0`) |
| `--no-lock` | — | off | Disable `flock` locking |
| `--fallback-cmd CMD` | `ZONOS3_FALLBACK_CMD` | — | Optional shell fallback receiving `ZONOS3_TEXT` and `ZONOS3_OUT` |
| `--dry-run` / `--json` | — | off | Print chunking and frame plan without running `zonos3-cli` |
| `-v, --verbose` | — | off | Log shell-quoted commands to stderr |

### macOS & multi-user Linux notes

- **macOS:** `flock` is not installed by default on macOS. Pass `--no-lock` (or set `ZONOS3_LOCK_FILE=""` for both `zonos3-speak` and `scripts/extract-embedding.sh`), or install `flock` via Homebrew.
- **Multi-user Linux hosts:** The default lock path `/tmp/zonos3.lock` is shared across users and may hit permission errors if another user owns it. Override it per user with `--lock-file "/tmp/zonos3-$USER.lock"` or `export ZONOS3_LOCK_FILE="/tmp/zonos3-$USER.lock"`.

## Style & emotion steering (`steer.gguf`)

If you download Zyphra's `gguf/steer.gguf` from `Zyphra/ZONOS3-Mini` and place it beside `backbone-ptq.gguf` (or pass `--steer /path/to/steer.gguf`), `zonos3-speak` passes native hidden-space and raw-space steering directions directly to `zonos3-cli`:

```bash
./bin/zonos3-speak \
  --embedding ./speaker.npy \
  --style expressive \
  --control delivery.conversational=1.5 \
  --control emotions.happy=2.0 \
  --control-span "28:38:emphasis_nv_nodur.emphasis=4,mood.arousal=1" \
  --text "Imagine all those stockings, and not a single pair that matches." \
  --out ./steered.mp3
```

- **Global controls (`--control ID=DOSE`, repeatable):** Steer delivery (`delivery.conversational`, `delivery.whisper`, `delivery.loud`, `delivery.tempo`), expressiveness (`expressive.expressive`), mood axes (`mood.valence`, `mood.arousal`), and named emotions (`emotions.happy`, `emotions.serene`, `emotions.sad`, `emotions.relieved`, `emotions.adoring`, `emotions.distressed`, etc.).
- **Phrase spans (`--control-span START:END:ID=DOSE[,...]`, repeatable):** Apply hidden-space controls over a specific code-point range `[START,END)` of the rendered chunk (best used on single-chunk lines or with `--max-chunk-words` set above the line length).
- **Steer-then-hold (`--steer-hold`, `--steer-onset`, `--steer-ramp`):** Pass through to `zonos3-cli` when your `steer.gguf` includes a `steer_release` schedule.
## How dynamic `--max` and truncation recovery work

ZONOS3-Mini generates audio at **15 frames per second**, and stops automatically as soon as it emits end-of-speech (`eos_frame`). Because `--max` is a ceiling rather than a forced duration, `zonos3-speak` computes:

```text
est_seconds = (words / WPM) * 60
max_frames  = clamp(ceil((est_seconds * 1.6 + 6) * 15), 300, safe_max_frames)
```

- **Safety margin:** 1.6x estimated duration plus a 6-second pause buffer, floored at 300 frames (20s) and capped at `safe_max_frames` (default `1800` = 120s, safely below `backbone-ptq.gguf`'s `32768` context window).
- **Truncation detection:** After each chunk, `zonos3-speak` parses `tts: <N> frames, eos_frame=<E>` from `zonos3-cli`'s log.
- **Automatic recovery:** If `eos_frame == -1`, it retries once at `min(safe_max_frames, ceil(max_frames * 1.5))`. If it still hits the ceiling (and the chunk has at least 8 words, up to depth 2), it splits the chunk in half and renders each half before stitching.

## Running tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE). Upstream ZONOS3-Mini is copyright Zyphra, Inc. and licensed under the MIT License.
