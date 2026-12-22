#!/usr/bin/env bash
# Run a voice assistant on V100s around adventists-ai/Sophon-Realtime-v2-29B. It hears you, decides when you have
# finished, thinks, and answers in speech; you can interrupt it. Everything runs on this machine. Only web searches
# leave it (DuckDuckGo and Bing, through a local SearXNG), and only when search is on.
#
#   browser page / realtime API :8000   the gateway: turn-taking, the reply, its pacing (Sophon's gateway.py, patched)
#     |- thinker        :8001           hears, decides, writes what is said (scripts/serve_sophon_realtime_v100.sh)
#     |- talker         :8002           Sophon-TTS-Flash, the voice, on sglang-omni, one GPU
#     |- recognizer     :8004           Qwen3-ASR-0.6B, one GPU (scripts/serve_sophon_realtime_v100.sh asr)
#     |- back office    :11435          optional, four more GPUs: Qwen4-35B-A3B thinks for it and uses the web
#     '- web search     :8005           optional: SearXNG
#
# Usage (from the repo root; once before: bash scripts/sophon/setup_voice.sh):
#   SOPHON_ROOT=~/models/Sophon-Realtime-v2-29B-voice SOPHON_THINKER_ROOT=~/models/Sophon-Realtime-v2-29B-4bit \
#   QWEN4_MODEL=~/models/Qwen4-35B-A3B-NVFP4-QAD bash scripts/serve_sophon_voice_v100.sh up
#   then open http://localhost:8000 (from another computer: ssh -L 8000:localhost:8000 <this host>)
#
# Modes:
#   up        start all of it in the background, in the right order, and wait until it answers
#   down      stop what `up` started
#   status    what runs, and on which port
#   talker | gateway | search     one of these in the foreground
#
# Env overrides:
#   SOPHON_ROOT=/path/to/Sophon-Realtime-v2-29B-voice   (required: talker/, gateway.py, prompts/ and live/ of
#                                                     Sophon-Realtime-v2-29B; "sophon-voice" in fetch_weights_v100.py,
#                                                     or a full checkout at that revision)
#   SOPHON_THINKER_ROOT=$SOPHON_ROOT                 (the thinker's weights; the 4-bit build is twice as fast)
#   SGLANG_V100_FETCH_WEIGHTS=1                      (download what is missing, scripts/v100_weights.json)
#   SOPHON_VOICE_HOME=$HOME/sophon-voice             (what setup_voice.sh installed)
#   SOPHON_BACKOFFICE=1                              (up: 0 = four GPUs only, the thinker thinks for itself, no web)
#   SOPHON_SEARCH=1                                  (up: 0 = the back office has no web access)
#   SOPHON_GPUS=0,1,2,3  QWEN4_GPUS=4,5,6,7          (one NVLink quad each; the talker and the recognizer share the
#   SOPHON_TALKER_GPU=  SOPHON_ASR_GPU=               back office's cards, without one the thinker's)
#   SOPHON_LANG=en                                   (language of a session that names none: en|de|zh)
#   SOPHON_GATEWAY_HOST=127.0.0.1  SOPHON_GATEWAY_PORT=8000   (there is no login: keep it local, or put a proxy with
#                                                     TLS and a login in front and name its origin in SOPHON_ORIGINS)
#   SOPHON_ORIGINS=                                  (web pages allowed besides the gateway's own: https://name,...)
#   SOPHON_PROMPTS=                                  (a directory whose *.txt replace the ones in prompts/: about.txt =
#                                                     what it knows about itself, system_en.txt|system_de.txt = how it talks)
#   SOPHON_IDENTITY=0                                (1: Sophon's identity LoRA for what is said; SOPHON_ROOT must be the full checkout)
#   SOPHON_VOICES=                                   (talker: a directory of cloned voices, clone_<name>.wav, 3-12 s of one
#                                                     speaker who agreed; see voices/README.md in the model's repository)
#   SOPHON_VOICE=chelsie  SOPHON_VOICE_DE=           (the voice, and another one for German: a built-in one; for German
#                                                     also clone_<name>)
#   SOPHON_THOUGHT_URL=  SOPHON_THOUGHT_MODEL=qwen4-35b-a3b  SOPHON_SEARCH_URL=   (gateway: the back office, any
#                                                     OpenAI-compatible server, and SearXNG; `up` sets both)
#   SOPHON_TZ=                                       (time zone told to the back office, e.g. Europe/Paris; empty: this host's)
#   SOPHON_AUDIO_LOG=                                (a directory: keep every turn's audio there; empty: nothing is kept)
#   SOPHON_TALKER_MEM_FRACTION=  SOPHON_ASR_MEM_FRACTION=   (share of the memory that is free when they start)
#   SOPHON_THINKER_MEM_FRACTION=                     (four GPUs only: 0.60, so that the talker fits beside the thinker.
#                                                     A new value builds kernels again, some minutes at the next start)
#   SOPHON_THINK_WAIT=6  SOPHON_BARGE_S=0.8  SOPHON_TTS_TEMPERATURE=0.3 ...   (see "gateway" below)
#   SOPHON_RUN_DIR=$HOME/.cache/sophon-v100          (logs/, pid files, the patched gateway)
set -euo pipefail

MODE="${1:-}"
case "$MODE" in up|down|status|talker|gateway|search) ;; *) echo "usage: $0 up|down|status|talker|gateway|search" >&2; exit 2;; esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="${SOPHON_RUN_DIR:-$HOME/.cache/sophon-v100}"
VOICE_HOME="${SOPHON_VOICE_HOME:-$HOME/sophon-voice}"
VPY="$VOICE_HOME/venv-voice/bin/python"
TALKER_PORT="${SOPHON_TALKER_PORT:-8002}" ASR_PORT="${SOPHON_ASR_PORT:-8004}" THINKER_PORT="${SOPHON_THINKER_PORT:-8001}"
SEARCH_PORT="${SOPHON_SEARCH_PORT:-8005}" GW_HOST="${SOPHON_GATEWAY_HOST:-127.0.0.1}" GW_PORT="${SOPHON_GATEWAY_PORT:-8000}"
QWEN4_PORT="${SGLANG_V100_PORT:-11435}"
PARTS=(gateway search asr talker thinker backoffice)   # the order they stop in
die() { echo "$*" >&2; exit 1; }
mkdir -p "$RUN/logs" "$RUN/pids"
chmod 700 "$RUN/logs"   # the turn log holds what was said

# ---------------------------------------------------------------- up, down, status
# Every part runs in its own session (setsid), so its process group is its pid; the file keeps the start time too,
# because a pid can be reused.
started_at() { awk '{print $22}' "/proc/$1/stat" 2>/dev/null || true; }
running() {  # part -> its pid, if it is still the process we started
  local pid at; [[ -f "$RUN/pids/$1" ]] || return 1
  read -r pid at < "$RUN/pids/$1"; [[ -n "$at" && "$(started_at "$pid")" == "$at" ]] || return 1
  echo "$pid"
}
answers() { "$VPY" -I -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)' "$1" >/dev/null 2>&1; }
launch() {  # part command...
  local part="$1" pid; shift
  if running "$part" >/dev/null; then echo "  $part already runs"; return; fi
  setsid "$@" > "$RUN/logs/$part.log" 2>&1 < /dev/null &
  pid=$!; echo "$pid $(started_at "$pid")" > "$RUN/pids/$part"
}
wait_for() {  # part url seconds
  local part="$1" t0=$SECONDS
  until answers "$2"; do
    running "$part" >/dev/null || { tail -n 15 "$RUN/logs/$part.log" >&2; die "$part stopped; log: $RUN/logs/$part.log (then: $0 down)"; }
    (( SECONDS - t0 < $3 )) || die "$part does not answer after $3 s; log: $RUN/logs/$part.log (then: $0 down)"
    sleep 2
  done
  echo "  $part ready after $(( SECONDS - t0 )) s"
}

if [[ "$MODE" == status ]]; then
  for p in "${PARTS[@]}"; do
    if pid="$(running "$p")"; then echo "$p: running, pid $pid, log $RUN/logs/$p.log"; else echo "$p: not running"; fi
  done
  exit 0
fi

end_group() {  # pid of the group's first process
  kill -0 -- "-$1" 2>/dev/null || return 0
  kill -TERM -- "-$1" 2>/dev/null || true; sleep 5; kill -KILL -- "-$1" 2>/dev/null || true
}

if [[ "$MODE" == down ]]; then
  for p in "${PARTS[@]}"; do
    if pid="$(running "$p")"; then
      echo "stopping $p"; kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      for _ in $(seq 5); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 1; done
      # what the main process left behind (ranks of an engine that was still loading)
      end_group "$pid"
    elif [[ -f "$RUN/pids/$p" ]] && read -r pid _ < "$RUN/pids/$p" && [[ -n "$pid" && ! -e "/proc/$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
      echo "stopping what $p left behind"; end_group "$pid"   # its main process ended by itself, its children did not
    fi
    rm -f "$RUN/pids/$p"
  done
  exit 0
fi

ROOT="${SOPHON_ROOT:-}"
if [[ "$MODE" != search ]]; then
  [[ -n "$ROOT" ]] || die "set SOPHON_ROOT to the directory with Sophon's talker/, gateway.py and prompts/"
  if [[ ! -e "$ROOT" && "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]]; then
    "${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}/bin/python" -I "$REPO/scripts/fetch_weights_v100.py" sophon-voice "$ROOT"
  fi
  [[ -f "$ROOT/talker/config.json" && -f "$ROOT/gateway.py" && -d "$ROOT/prompts" ]] || die "no talker/, gateway.py and prompts/ in $ROOT (the 4-bit repository does not have them): python -I scripts/fetch_weights_v100.py sophon-voice <dir>"
  ROOT="$(cd "$ROOT" && pwd)"
fi
[[ -x "$VPY" && -d "$VOICE_HOME/sglang-omni/sglang_omni" && -d "$VOICE_HOME/talker-engine/python/sglang" ]] || die "nothing installed in $VOICE_HOME: run bash scripts/sophon/setup_voice.sh"
export SOPHON_TTS_MAILBOX="${SOPHON_TTS_MAILBOX:-/dev/shm/sophon_tts_$(id -un)}"   # the reply's text, on its way to the talker

if [[ "$MODE" == up ]]; then
  export SOPHON_ROOT="$ROOT" SOPHON_VOICE_HOME="$VOICE_HOME" SOPHON_RUN_DIR="$RUN" SOPHON_THINKER_ROOT="${SOPHON_THINKER_ROOT:-$ROOT}"
  # The thinker script wants its weights in SOPHON_ROOT; only the identity LoRA comes from the full checkout.
  thinker_root="$SOPHON_THINKER_ROOT"; if [[ "${SOPHON_IDENTITY:-0}" == 1 ]]; then thinker_root="$ROOT"; fi
  [[ -d "$thinker_root/thinker" || "${SGLANG_V100_FETCH_WEIGHTS:-0}" == 1 ]] || die "no thinker/ in $thinker_root: set SOPHON_THINKER_ROOT to the Sophon-Realtime-v2-29B-4bit checkout"
  IFS=, read -ra tg <<< "${SOPHON_GPUS:-0,1,2,3}"; IFS=, read -ra qg <<< "${QWEN4_GPUS:-4,5,6,7}"
  self="$REPO/scripts/serve_sophon_voice_v100.sh"; engine="$REPO/scripts/serve_sophon_realtime_v100.sh"
  if [[ "${SOPHON_BACKOFFICE:-1}" == 1 ]]; then
    [[ -n "${QWEN4_MODEL:-}" ]] || die "set QWEN4_MODEL to the Qwen4-35B-A3B-NVFP4 checkout, or SOPHON_BACKOFFICE=0"
    if [[ "${SOPHON_SEARCH:-1}" == 1 ]]; then
      [[ -x "$VOICE_HOME/venv-searxng/bin/python" ]] || die "SearXNG is not installed in $VOICE_HOME: run setup_voice.sh without NO_SEARCH, or set SOPHON_SEARCH=0"
      export SOPHON_SEARCH_URL="http://127.0.0.1:$SEARCH_PORT"
      launch search bash "$self" search
    fi
    export SOPHON_THOUGHT_URL="http://127.0.0.1:$QWEN4_PORT"
    export SOPHON_TALKER_GPU="${SOPHON_TALKER_GPU:-${qg[1]}}" SOPHON_ASR_GPU="${SOPHON_ASR_GPU:-${qg[2]}}"
    # Qwen4 leaves room for the talker and the recognizer, and starts first: they take shares of what is left.
    echo "starting the thinker and the back office (a few minutes; the first start on a machine builds kernels, over 15 minutes)"
    QWEN4_GPUS="$(IFS=,; echo "${qg[*]}")" QWEN4_MEM_FRACTION="${QWEN4_MEM_FRACTION:-0.55}" SGLANG_V100_HOST=127.0.0.1 \
      launch backoffice bash "$REPO/scripts/serve_qwen4_35b_a3b_v100.sh" dflash
    SOPHON_ROOT="$thinker_root" launch thinker bash "$engine" thinker
    wait_for backoffice "$SOPHON_THOUGHT_URL/health" 1800
    wait_for thinker "http://127.0.0.1:$THINKER_PORT/health" 1800
    export SOPHON_TALKER_MEM_FRACTION="${SOPHON_TALKER_MEM_FRACTION:-0.70}" SOPHON_ASR_MEM_FRACTION="${SOPHON_ASR_MEM_FRACTION:-0.25}"
  else
    export SOPHON_TALKER_GPU="${SOPHON_TALKER_GPU:-${tg[3]}}" SOPHON_ASR_GPU="${SOPHON_ASR_GPU:-${tg[2]}}"
    echo "starting the thinker (a few minutes; the first start on a machine builds kernels, about 10 minutes)"
    # The talker and the recognizer share cards with the thinker here, so it takes less than its own default.
    export SOPHON_THINKER_MEM_FRACTION="${SOPHON_THINKER_MEM_FRACTION:-0.60}"
    SOPHON_ROOT="$thinker_root" launch thinker bash "$engine" thinker
    wait_for thinker "http://127.0.0.1:$THINKER_PORT/health" 1800
    export SOPHON_TALKER_MEM_FRACTION="${SOPHON_TALKER_MEM_FRACTION:-0.60}" SOPHON_ASR_MEM_FRACTION="${SOPHON_ASR_MEM_FRACTION:-0.35}"
  fi
  launch talker bash "$self" talker
  launch asr bash "$engine" asr
  wait_for asr "http://127.0.0.1:$ASR_PORT/health" 900
  wait_for talker "http://127.0.0.1:$TALKER_PORT/health" 900
  launch gateway bash "$self" gateway
  wait_for gateway "http://127.0.0.1:$GW_PORT/health" 60
  echo "The assistant is up: http://localhost:$GW_PORT   (logs: $RUN/logs, stop: $0 down)"
  exit 0
fi

# ---------------------------------------------------------------- search
if [[ "$MODE" == search ]]; then
  # A clean environment (SearXNG reads SEARXNG_* and FLASK_* overrides), a private run dir as working directory and
  # TMPDIR for its caches, bytecode kept out of the checkout, a fresh secret on no command line.
  SXVENV="$VOICE_HOME/venv-searxng" SXRUN="$RUN/searxng" SXSET="$REPO/scripts/sophon/searxng/settings.yml"
  [[ -x "$SXVENV/bin/python" ]] || die "SearXNG is not installed in $VOICE_HOME: run bash scripts/sophon/setup_voice.sh"
  mkdir -p "$SXRUN/tmp" "$SXRUN/pycache"; chmod 700 "$SXRUN"
  SEARXNG_SECRET="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"; export SEARXNG_SECRET
  SXPATH="$VOICE_HOME/searxng"
  echo "SearXNG: http://127.0.0.1:$SEARCH_PORT/search?q=...&format=json"
  cd "$SXRUN"
  for v in $(compgen -e); do case "$v" in HOME|SEARXNG_SECRET) ;; *) unset "$v" 2>/dev/null || true;; esac; done
  export PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR="$SXRUN/tmp" SEARXNG_SETTINGS_PATH="$SXSET" SEARXNG_PORT="$SEARCH_PORT" SEARXNG_BIND_ADDRESS=127.0.0.1
  exec "$SXVENV/bin/python" -I -X pycache_prefix="$SXRUN/pycache" -c \
    'import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module("searx.webapp", run_name="__main__")' "$SXPATH"
fi

mkdir -p "$SOPHON_TTS_MAILBOX"; chmod 700 "$SOPHON_TTS_MAILBOX"

# ---------------------------------------------------------------- gateway
if [[ "$MODE" == gateway ]]; then
  # Sophon's gateway runs from a patched copy (gateway_patch.py lists what is changed and why).
  APP="$RUN/app"
  rm -rf "$APP"; mkdir -p "$APP"
  cp -r "$ROOT/gateway.py" "$ROOT/prompts" "$APP/"
  cp "$REPO/scripts/sophon/prompts/"*.txt "$APP/prompts/"
  cp "$REPO/scripts/sophon/voice_page.html" "$APP/"
  if [[ -n "${SOPHON_PROMPTS:-}" ]]; then cp "$SOPHON_PROMPTS"/*.txt "$APP/prompts/"; fi
  "$VPY" -I "$REPO/scripts/sophon/gateway_patch.py" "$APP/gateway.py"
  export LLM="http://127.0.0.1:$THINKER_PORT" LLM_MODEL=sophon-thinker HOST="$GW_HOST" PORT="$GW_PORT"
  export TTS="ws://127.0.0.1:$TALKER_PORT/v1/audio/speech/stream" ASR_URL="http://127.0.0.1:$ASR_PORT"
  export ORIGINS="${SOPHON_ORIGINS:-}" LOG="${SOPHON_GATEWAY_LOG:-$RUN/logs/gateway_turns.log}" AUDIO_LOG="${SOPHON_AUDIO_LOG:-}"
  export SESSION_LANG="${SOPHON_LANG:-en}" VOICE="${SOPHON_VOICE:-chelsie}" VOICE_DE="${SOPHON_VOICE_DE:-}"
  SPEAK_MODEL=""; if [[ "${SOPHON_IDENTITY:-0}" == 1 ]]; then SPEAK_MODEL=sophon-thinker:sophon-identity; fi; export SPEAK_MODEL
  # Thinking: the first clause waits up to THINK_WAIT s for the thought, with a short filler line after THINK_WAIT_FILL s
  # (0 = Sophon's own way: speak while thinking). A back office thinks on every turn (TH 2); the 27B skips easy ones.
  export THOUGHT_URL="${SOPHON_THOUGHT_URL:-}" THOUGHT_MODEL="${SOPHON_THOUGHT_MODEL:-qwen4-35b-a3b}"
  export THOUGHT_THINK="${SOPHON_THOUGHT_THINK:-1}" THOUGHT_MAX="${SOPHON_THOUGHT_MAX:-800}"
  if [[ -n "$THOUGHT_URL" ]]; then _th=2; else _th=0.7; fi
  export TH="${SOPHON_THINK_LEVEL:-$_th}" BUDGET="${SOPHON_THINK_BUDGET:-120}" THINK_CUT="${SOPHON_THINK_CUT:-speak}"
  export THINK_WAIT="${SOPHON_THINK_WAIT:-6}" THINK_WAIT_FILL="${SOPHON_THINK_WAIT_FILL:-2.0}" THINK_BRIEF="${SOPHON_THINK_BRIEF:-}"
  # Web: SearXNG's results, up to PAGE_MAX of their pages, no new round after RESEARCH_S s; then a pass that drops what
  # the sources do not state. SEARCH_SAFE 0|1|2: safe search off, moderate, strict.
  export SEARCH_URL="${SOPHON_SEARCH_URL:-}" SEARCH_SAFE="${SOPHON_SEARCH_SAFE:-1}" SEARCH_WAIT="${SOPHON_SEARCH_WAIT:-15}"
  export PAGE_MAX="${SOPHON_PAGE_MAX:-3}" TOOL_ROUNDS="${SOPHON_TOOL_ROUNDS:-4}" RESEARCH_S="${SOPHON_RESEARCH_S:-10}"
  export GROUND_CHECK="${SOPHON_GROUND_CHECK:-1}" TZ_LOCAL="${SOPHON_TZ:-}"
  # Voice: one synthesis per reply and a low temperature keep it even; the filler lines are made once and checked.
  export ONE_SEG="${SOPHON_ONE_SEG:-1}" TTS_TEMPERATURE="${SOPHON_TTS_TEMPERATURE:-0.3}" CANNED_FILL="${SOPHON_CANNED_FILL:-1}"
  export CANNED_DIR="${SOPHON_CANNED_DIR:-$RUN/canned}"
  # Interruptions: while a reply plays, "mhm" and noise do not stop it, BARGE_S s of speech or a real objection does.
  # A frame counts as speech only when Silero VAD (in Sophon's repository, MIT) agrees.
  export PLAY_GUARD="${SOPHON_PLAY_GUARD:-1}" BARGE_S="${SOPHON_BARGE_S:-0.8}" BC_PB="${SOPHON_BC_PB:-0.5}" BC_EARLY="${SOPHON_BC_EARLY:-0.4}"
  export FILLER_SKIP="${SOPHON_FILLER_SKIP:-1}" VAD_ON="${SOPHON_VAD_ON:-0.5}" VAD_OFF="${SOPHON_VAD_OFF:-0.35}"
  _silero="$ROOT/live/sophon_live_v2/silero_vad.onnx"; [[ -f "$_silero" ]] || _silero=""
  export VAD_SILERO="${SOPHON_VAD_SILERO-$_silero}" CUDA_VISIBLE_DEVICES=""
  umask 077
  echo "Sophon gateway: http://$GW_HOST:$GW_PORT/ and ws://$GW_HOST:$GW_PORT/v1/realtime"
  cd "$APP"
  exec "$VPY" gateway.py
fi

# ---------------------------------------------------------------- talker
VENV="${SGLANG_V100_VENV:-$HOME/sglang-v100-venv}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
# The compiler block all serve scripts share (see serve_sophon_realtime_v100.sh).
for _v in 14 13 12; do
  if [[ -x "/usr/bin/g++-$_v" ]] && ls /usr/libexec/gcc/*/$_v/cc1plus >/dev/null 2>&1; then
    export CC="/usr/bin/gcc-$_v" CXX="/usr/bin/g++-$_v" CUDAHOSTCXX="/usr/bin/g++-$_v"
    export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-$_v"
    break
  fi
done
export TORCH_CUDA_ARCH_LIST=7.0 FLASHINFER_DISABLE_VERSION_CHECK=1 SGLANG_SM70_FORCE_FP16=1 SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
OMNI="$VOICE_HOME/sglang-omni"
# The talker runs on the engine version sglang-omni fits (setup_voice.sh), not on this tree. Its own cache directory
# keeps the two versions from rebuilding each other's kernels.
TALKER_ENGINE="$VOICE_HOME/talker-engine/python"
export SGLANG_CACHE_DIR="$VOICE_HOME/cache"
export CUDA_VISIBLE_DEVICES="${SOPHON_TALKER_GPU:-3}" PYTHONPATH="$TALKER_ENGINE:$OMNI" SOPHON_VOICES="${SOPHON_VOICES:-}"
# A synthesis waits up to 1 s for more text, ends after 8 quiet frames once its text is done, and starts without silence.
export SOPHON_TTS_STARVE_WAIT="${SOPHON_TTS_STARVE_WAIT:-1.0}" SOPHON_TTS_SILENCE_EOS="${SOPHON_TTS_SILENCE_EOS:-8}" SOPHON_TTS_LEAD_MASK="${SOPHON_TTS_LEAD_MASK:-2}"
targs=(
  serve
  --model-path "$ROOT/talker"
  --config "$OMNI/examples/configs/qwen3_tts_1_7b_customvoice.yaml"
  --host 127.0.0.1
  --port "$TALKER_PORT"
  --model-name sophon-tts
  # V100 has no BF16 tensor cores.
  --tts_engine.factory.dtype float16
  --vocoder.factory.dtype float16
  --mem-fraction-static "${SOPHON_TALKER_MEM_FRACTION:-0.25}"
  # One listener: sglang-omni's defaults (64 running and 64 waiting syntheses) cost several GiB more.
  --tts_engine.engine.max_running_requests 4
  --tts_engine.engine.max_queued_requests 12
  --vocoder.factory.initial_max_batch_size 4
  --vocoder.factory.followup_max_batch_size 4
)
if [[ -n "${SOPHON_TALKER_EXTRA_ARGS:-}" ]]; then
  read -r -a extra_args <<<"$SOPHON_TALKER_EXTRA_ARGS"
  targs+=("${extra_args[@]}")
fi
echo "Sophon talker: GPU $CUDA_VISIBLE_DEVICES, 127.0.0.1:$TALKER_PORT"
cd "$REPO"
exec "$VPY" -m sglang_omni.cli "${targs[@]}"
