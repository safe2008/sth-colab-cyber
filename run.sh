#!/usr/bin/env bash
# One-shot end-to-end launcher:
#   Workstation preflight -> Google Colab GPU (H100 / G4 / A100 / L4 / T4)
#   -> Google Drive cache mount -> Local SSH tunnel (127.0.0.1:8000) -> Claude Code (colabccc)
#
# Quickstart:
#   ./run.sh                                      # Cyber-Frost-35B (Qwen4) across H100->G4->A100->L4 -> Claude Code
#   ./run.sh --gpu A100                           # Pin A100 (80G -> 40G)
#   ./run.sh --gpu L4                             # Instant midday fallback on L4 (24 GB, 3.5bpw EXL3)
#   ./run.sh --profile qwen4                      # Stock Qwen4-35B-A3B across H100->G4->A100->L4
#   ./run.sh --profile qwen4-th --gpu G4          # Thai lm_head repair (Qwen4-35B-A3B-TH-FP8) on H100/G4
#   ./run.sh --profile qwen38-flash-next          # Qwen3.8-Flash-Next NVFP4 on G4 (96 GB Blackwell)
#   ./run.sh --cache-weights                      # Also mirror HF weights into Google Drive
#   ./run.sh --rm                                 # Auto-stop Colab VM immediately when exiting Claude Code
#   ./run.sh --up-only                            # Start API + SSH tunnel only (for OpenAI SDK / Cursor / curl)
#   ./run.sh -- -p "audit this repository"        # One-shot Claude Code prompt
#   ./run.sh down                                 # Close tunnel and stop Colab VM (verify 0 active sessions)

set -euo pipefail

if [[ -d "${HOME}/.local/bin" && ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPERATE_SH="$SCRIPT_DIR/operate.sh"
COLABCCC_BIN="$SCRIPT_DIR/colabccc"

log()  { printf '[colab-run] %s\n' "$*"; }
warn() { printf '[colab-run] WARN: %s\n' "$*" >&2; }
die()  { printf '[colab-run] ERROR: %s\n' "$*" >&2; exit 1; }
usage_die() { printf '[colab-run] ERROR: %s\n' "$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
Usage:
  ./run.sh [OPTIONS] [-- CLAUDE_ARGS...]
  ./run.sh [OPTIONS] <up|down|status|smoke|plan|check-account|adopt|print-ssh-config|install-ssh-config|print-claude-hook|install-skill|code>

One-shot end-to-end options:
  --profile <name>    Model profile (default: cyber):
                        cyber                 Cyber-Frost-35B (H100/G4 FP8 -> A100/L4/T4 EXL3, ungated)
                        qwen4                 Stock Qwen4-35B-A3B (H100/G4 FP8 -> A100/L4/T4 EXL3, ungated)
                        cyber-frost-35b-fp8   Strict H100 & G4 TensorFold FP8 + DFlash2
                        qwen4-35b-fp8         Strict H100 & G4 TensorFold FP8 + DFlash2
                        qwen4-th-fp8          Thai lm_head repair (H100 & G4 FP8 only; alias: qwen4-th)
                        cyber-frost-35b-exl3  A100/L4/T4 ExLlamaV3 v1.7.0 + MTP
                        qwen4-35b-exl3        A100/L4/T4 ExLlamaV3 v1.7.0 + MTP
                        qwen38-flash-next     Strict G4 (96 GB Blackwell) NVFP4 + ABLIT=1
                        auto                  G4 -> H100 -> A100 -> L4
  --gpu <gpu>         Pin a Colab GPU: T4 | L4 | G4 | A100 | H100 | auto
  --wait <minutes>    Retry budget on HTTP 503 pool exhaustion (default: 20)
  --port <port>       Local tunnel + remote loopback port (default: 8000)
  --session <name>    Colab session name (default: llm)
  --cache-weights     Mirror downloaded Hugging Face weights into Google Drive
  --no-drive          Skip Google Drive mount (local NVMe only)
  --restart           Restart existing remote tmux server in place (hot-reload)
  --smoke             Run end-to-end smoke checks (401 + math + tool + Anthropic) before Claude Code
  --up-only           Bring up Colab server + SSH tunnel only (do not launch Claude Code)
  --yolo              Launch Claude Code with --dangerously-skip-permissions (default: acceptEdits + Shift+Tab toggle)
  --rm, --auto-down   Automatically stop the Colab VM & tunnel when Claude Code exits (zero idle burn)
  -h, --help          Show this help

Examples:
  ./run.sh                                          # Default Cyber-Frost-35B -> Claude Code
  ./run.sh --rm                                     # Same, auto-stopping VM on exit
  ./run.sh --gpu A100 --cache-weights               # Pin A100 & mirror weights on Google Drive
  ./run.sh --gpu L4                                 # Fast ~3-5 CU/hr L4 (24 GB, 3.5bpw EXL3)
  ./run.sh --profile qwen4 --up-only                # Stock Qwen4 API on http://127.0.0.1:8000/v1
  ./run.sh --profile qwen4-th --gpu G4              # Thai lm_head repair (9meo/Qwen4-35B-A3B-TH-FP8; H100/G4)
  HF_TOKEN=... ./run.sh --profile qwen38-flash-next # Qwen3.8-Flash-Next (ABLIT=1) on G4 96 GB
  ./run.sh -- -p "Review auth.py for IDOR bugs"     # One-shot Claude Code prompt
  ./run.sh down                                     # Stop Colab VM & verify zero active sessions
EOF
}

RUN_SMOKE="${COLAB_SMOKE:-0}"
UP_ONLY=0
AUTO_DOWN="${COLAB_AUTO_DOWN:-0}"
AUTO_BOOTSTRAP="${AUTO_BOOTSTRAP:-1}"
AUTO_SSH_KEY="${AUTO_SSH_KEY:-1}"
WAIT_MINUTES_VAL="${COLAB_WAIT_MINUTES:-20}"

PASSTHROUGH_CMD=""
PASSTHROUGH_ARGS=()
CLAUDE_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help|help)
      usage
      exit 0
      ;;
    --profile)
      [[ $# -ge 2 ]] || usage_die "--profile requires a value"
      export MODEL_PROFILE="$2"
      shift 2
      ;;
    --profile=*)
      export MODEL_PROFILE="${1#--profile=}"
      shift
      ;;
    --gpu)
      [[ $# -ge 2 ]] || usage_die "--gpu requires a value (T4 | L4 | G4 | A100 | H100 | auto)"
      export COLAB_GPU="$2"
      shift 2
      ;;
    --gpu=*)
      export COLAB_GPU="${1#--gpu=}"
      shift
      ;;
    --wait)
      [[ $# -ge 2 ]] || usage_die "--wait requires a non-negative integer (minutes)"
      WAIT_MINUTES_VAL="$2"
      shift 2
      ;;
    --wait=*)
      WAIT_MINUTES_VAL="${1#--wait=}"
      shift
      ;;
    --port)
      [[ $# -ge 2 ]] || usage_die "--port requires a port number (1..65535)"
      export COLAB_PORT="$2"
      shift 2
      ;;
    --port=*)
      export COLAB_PORT="${1#--port=}"
      shift
      ;;
    --session)
      [[ $# -ge 2 ]] || usage_die "--session requires a session name"
      export COLAB_SESSION="$2"
      shift 2
      ;;
    --session=*)
      export COLAB_SESSION="${1#--session=}"
      shift
      ;;
    --cache-weights)
      export CACHE_WEIGHTS_ON_DRIVE=1
      shift
      ;;
    --no-drive)
      export NO_DRIVE=1
      shift
      ;;
    --restart)
      export COLAB_RESTART=1
      shift
      ;;
    --smoke)
      RUN_SMOKE=1
      shift
      ;;
    --up-only)
      UP_ONLY=1
      shift
      ;;
    --yolo)
      export COLABCCC_SKIP_PERMISSIONS=1
      shift
      ;;
    --rm|--auto-down)
      AUTO_DOWN=1
      shift
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        CLAUDE_ARGS+=("$1")
        shift
      done
      break
      ;;
    up|down|status|smoke|plan|check-account|adopt|print-ssh-config|install-ssh-config|print-claude-hook|install-skill|code)
      PASSTHROUGH_CMD="$1"
      shift
      while [[ $# -gt 0 ]]; do
        PASSTHROUGH_ARGS+=("$1")
        shift
      done
      break
      ;;
    *)
      while [[ $# -gt 0 ]]; do
        CLAUDE_ARGS+=("$1")
        shift
      done
      break
      ;;
  esac
done

export COLAB_WAIT_MINUTES="$WAIT_MINUTES_VAL"
export AUTO_SSH_KEY

if [[ -n "$PASSTHROUGH_CMD" ]]; then
  exec "$OPERATE_SH" "$PASSTHROUGH_CMD" ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}
fi

for req in python3 curl ssh ssh-keygen; do
  command -v "$req" >/dev/null 2>&1 || die "Required workstation tool '$req' was not found on PATH"
done

# Fail fast before touching Colab if Claude Code is required but not installed (0 CU burned).
if (( UP_ONLY == 0 )); then
  claude_bin="${CLAUDE_BIN_OVERRIDE:-$(command -v claude 2>/dev/null || true)}"
  if [[ -z "$claude_bin" ]]; then
    cat >&2 <<'EOF'
[colab-run] ERROR: Claude Code CLI (`claude`) was not found on PATH.
[colab-run] Install Claude Code first (0 Colab Compute Units were spent):
[colab-run]   curl -fsSL https://claude.ai/install.sh | bash
[colab-run]   # or: npm install -g @anthropic-ai/claude-code
[colab-run] Tip: to start only the OpenAI/Anthropic server on http://127.0.0.1:8000/v1, run:
[colab-run]   ./run.sh --up-only
EOF
    exit 127
  fi
fi

# Ensure google-colab-cli (`colab`) is available, installing automatically when possible.
colab_bin="${COLAB_BIN_OVERRIDE:-$(command -v colab 2>/dev/null || true)}"
if [[ -z "$colab_bin" ]]; then
  if [[ "$AUTO_BOOTSTRAP" == "1" ]]; then
    if command -v uv >/dev/null 2>&1; then
      log "Installing google-colab-cli via uv"
      uv tool install -U google-colab-cli
    elif command -v pipx >/dev/null 2>&1; then
      log "Installing google-colab-cli via pipx"
      pipx install google-colab-cli
    else
      cat >&2 <<'EOF'
[colab-run] ERROR: google-colab-cli (`colab`) is not installed and neither `uv` nor `pipx` was found.
[colab-run] Install uv + google-colab-cli in two lines:
[colab-run]   curl -LsSf https://astral.sh/uv/install.sh | sh
[colab-run]   uv tool install -U google-colab-cli
EOF
      exit 127
    fi
    if [[ -d "${HOME}/.local/bin" && ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
      export PATH="${HOME}/.local/bin:${PATH}"
    fi
    colab_bin=$(command -v colab 2>/dev/null || true)
    [[ -n "$colab_bin" ]] || die "Installed google-colab-cli, but 'colab' is still not on PATH (check ~/.local/bin)"
  else
    die "google-colab-cli ('colab') not found on PATH. Install with: uv tool install -U google-colab-cli"
  fi
fi

"$OPERATE_SH" up

if [[ "$RUN_SMOKE" == "1" ]]; then
  "$OPERATE_SH" smoke
fi

PORT_SHOW="${COLAB_PORT:-8000}"
SESSION_SHOW="${COLAB_SESSION:-llm}"

if (( UP_ONLY == 1 )); then
  log "Server + SSH tunnel ready:"
  log "  OpenAI / Anthropic base URL : http://127.0.0.1:${PORT_SHOW}/v1"
  log "  API key file (mode 0600)    : ${COLAB_API_KEY_FILE:-${HOME}/.config/colab-cyber/api_key}"
  log "  Launch Claude Code anytime  : ./colabccc"
  log "  Stop Colab VM & billing     : ./run.sh down"
  exit 0
fi

cleanup_on_exit() {
  local rc=$?
  if [[ "$AUTO_DOWN" == "1" ]]; then
    log "--rm enabled: closing SSH tunnel and stopping Colab session '${SESSION_SHOW}'"
    "$OPERATE_SH" down || warn "Automatic teardown encountered an issue; verify with: colab sessions"
  else
    log "Colab session '${SESSION_SHOW}' is still running (warm) and consuming Compute Units."
    log "  Re-enter Claude Code instantly : ./colabccc"
    log "  Stop VM & billing when done    : ./run.sh down"
  fi
  return "$rc"
}
trap cleanup_on_exit EXIT

log "Launching Claude Code (./colabccc) against http://127.0.0.1:${PORT_SHOW}"
"$COLABCCC_BIN" ${CLAUDE_ARGS[@]+"${CLAUDE_ARGS[@]}"}
