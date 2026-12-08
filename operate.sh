#!/usr/bin/env bash
# Workstation driver for GPU inference on Google Colab (H100 / G4 / A100 / L4 / T4)
# via google-colab-cli:
#   - cyber                : Cyber-Frost-35B across H100 -> G4 (FP8 TensorFold) -> A100 -> L4 (EXL3) [CYBER=1]
#   - qwen4                : Qwen4-35B-A3B across H100 -> G4 (FP8 TensorFold) -> A100 -> L4 (EXL3)
#   - cyber-frost-35b-fp8  : Blackfrost-AI/Cyber-Frost-35B-FP8 + Cyber-Frost-35B-DFlash2 (strict H100 & G4)
#   - qwen4-35b-fp8        : Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2 (strict H100 & G4)
#   - qwen4-th-fp8         : 9meo/Qwen4-35B-A3B-TH-FP8 (Thai lm_head repair) + RadixArk/Qwen4-35B-A3B-Dflash2 (strict H100 & G4)
#   - cyber-frost-35b-exl3 : Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw} (ExLlamaV3 v1.7.0, A100/L4/T4)
#   - qwen4-35b-exl3       : Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw} (ExLlamaV3 v1.7.0, A100/L4/T4)
#   - qwen38-flash-next    : nvidia/Qwen3.8-Flash-Next-FP4-Local + ABLIT=1 overlay (strict G4 only)
#
# Usage:
#   operate.sh [--profile <name>] [--gpu <gpu>] plan               # read-only local preflight
#   operate.sh [--profile <name>] [--gpu <gpu>] check-account      # read-only balance, eligibleGpus, active/orphan sessions
#   operate.sh [--profile <name>] [--gpu <gpu>] adopt              # adopt an unindexed [?] orphan runtime as $SESSION
#   operate.sh [--profile <name>] [--gpu <gpu>] print-ssh-config   # emit ~/.ssh/config stanzas
#   operate.sh [--profile <name>] [--gpu <gpu>] install-ssh-config # idempotently append Host stanza to ~/.ssh/config
#   operate.sh print-claude-hook                                   # emit Claude Code Stop hook JSON
#   operate.sh install-skill [claude|codex|agents|project-agents|all]
#   operate.sh [--profile <name>] [--gpu <gpu>] up                 # provision GPU (fast 31s waterfall), launch tmux server, open tunnel
#   operate.sh [--profile <name>] [--gpu <gpu>] code [args...]     # provision GPU + tunnel, then launch ./colabccc (Claude Code)
#   operate.sh status                                              # tunnel, session, GPU, and /health check
#   operate.sh smoke                                               # wrong-key 401 + random math + tool + Anthropic (auto-detects model)
#   operate.sh down                                                # close tunnel, stop VM, verify zero sessions
#
# Environment overrides:
#   MODEL_PROFILE=cyber           cyber (default) | qwen4 | auto | cyber-frost-35b-fp8 | qwen4-35b-fp8 |
#                                 qwen4-th-fp8 | cyber-frost-35b-exl3 | qwen4-35b-exl3 | qwen38-flash-next
#                                 (aliases: cyber-frost, qwen4-fp8, cyber-exl3, qwen4-exl3, qwen38, flash-next)
#   CYBER=1|0                     1 (default) -> Cyber-Frost-35B; set CYBER=0 without MODEL_PROFILE for stock Qwen4-35B
#   COLAB_SESSION=llm             Colab session name
#   COLAB_GPU=auto                auto | T4 | L4 | G4 | A100 | H100 (strict enum)
#   COLAB_GPU_ORDER               Optional comma-separated waterfall (e.g. H100,G4,A100,L4)
#   COLAB_HIGH_MEM=auto           0 | 1 | auto (auto tries A100 --high-mem then standard A100; never on G4/H100/L4/T4)
#   COLAB_WAIT_MINUTES=0          Retry duration in minutes when GPU pool returns HTTP 503 (0 = single cycle)
#   COLAB_WAIT_INTERVAL=30        Seconds between retry cycles when COLAB_WAIT_MINUTES > 0
#   COLAB_CLI_ASSIGN_RETRIES=0    Internal colab-cli retries per GPU probe (0 = ~31s fast probe vs default 3 = ~201s)
#   COLAB_CLI_REQUEST_TIMEOUT=90  HTTP timeout (seconds) for google-colab-cli /tun/m/assign calls
#   COLAB_SSH_ALIAS=colab-cyber   ~/.ssh/config Host alias (falls back to direct ProxyCommand if unconfigured)
#   COLAB_PORT=8000               LocalForward + remote loopback port
#   COLAB_SSH_KEY                 SSH private or .pub key path (ed25519 or ecdsa only)
#   AUTO_SSH_KEY=0                Set 1 to auto-generate ~/.ssh/id_ed25519_colab if no ed25519/ecdsa key exists
#   COLAB_AUTH                    oauth2 | adc (auto-selects adc if isolated ADC file exists)
#   COLAB_ADC_FILE                Isolated ADC JSON (default ~/.config/colab-cli/gcloud/application_default_credentials.json)
#   COLAB_CONFIG                  Optional --config <path> for parallel worker isolation
#   ABLIT=1                       qwen38-flash-next only: 1 (default, gated Keys overlay) or 0 (stock NVFP4)
#   DFLASH=1                      qwen4 FP8 profiles: 1 (default, DFlash2 drafter) or 0 (built-in MTP)
#   EXL3_CACHE_QUANT=4            EXL3 integer KV cache bits (e.g. 4, 8, or 8,4; never "fp8")
#   EXL3_DRAFT=mtp                EXL3 drafting mode (mtp | none | <dir>)
#   EXL3_GRID_GB                  EXL3 VRAM budget in GB (auto-sized from free VRAM minus 1.5 GiB)
#   TENSORFOLD_API_KEY            Shared secret for /v1/* auth (auto-generated 256-bit secret in ~/.config/colab-cyber/api_key, mode 0600)
#   COLAB_API_KEY_FILE            Path to persisted 0600 API key file (default ~/.config/colab-cyber/api_key)
#   HF_TOKEN                      Hugging Face token forwarded to VM tmpfs (/run); optional for Cyber-Frost/Qwen4
#   NO_DRIVE=0                    Set 1 to skip interactive colab drivemount
#   COLAB_RESTART=0               Set 1 to restart an existing tmux colab-cyber server in place (hot-reload scripts)
#   COLAB_SMOKE=0                 Set 1 to run smoke checks before launching Claude Code in `code` subcommand

set -euo pipefail

if [[ -d "${HOME}/.local/bin" && ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVE_SCRIPT="$SCRIPT_DIR/colab-serve.sh"
GATEWAY_SCRIPT="$SCRIPT_DIR/exl3_gateway.py"
COLABCCC_SCRIPT="$SCRIPT_DIR/colabccc"

log()  { printf '[colab-op] %s\n' "$*"; }
warn() { printf '[colab-op] WARN: %s\n' "$*" >&2; }
die()  { printf '[colab-op] ERROR: %s\n' "$*" >&2; exit 1; }
usage_die() { printf '[colab-op] ERROR: %s\n' "$*" >&2; exit 2; }

PROFILE_CLI=""
GPU_CLI=""
POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      [[ $# -ge 2 ]] || usage_die "--profile requires a value (cyber | qwen4 | auto | cyber-frost-35b-fp8 | qwen4-35b-fp8 | qwen4-th-fp8 | cyber-frost-35b-exl3 | qwen4-35b-exl3 | qwen38-flash-next)"
      PROFILE_CLI="$2"
      shift 2
      ;;
    --profile=*)
      PROFILE_CLI="${1#--profile=}"
      shift
      ;;
    --gpu)
      [[ $# -ge 2 ]] || usage_die "--gpu requires a value (auto | T4 | L4 | G4 | A100 | H100)"
      GPU_CLI="$2"
      shift 2
      ;;
    --gpu=*)
      GPU_CLI="${1#--gpu=}"
      shift
      ;;
    --)
      POSITIONAL+=("$@")
      break
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done
if (( ${#POSITIONAL[@]} > 0 )); then
  set -- "${POSITIONAL[@]}"
else
  set --
fi

SESSION="${COLAB_SESSION:-llm}"
GPU_RAW="${GPU_CLI:-${COLAB_GPU:-auto}}"
GPU_ORDER_RAW="${COLAB_GPU_ORDER:-}"
HIGH_MEM="${COLAB_HIGH_MEM:-auto}"
WAIT_MINUTES="${COLAB_WAIT_MINUTES:-0}"
WAIT_INTERVAL="${COLAB_WAIT_INTERVAL:-30}"
ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-0}"
REQUEST_TIMEOUT="${COLAB_CLI_REQUEST_TIMEOUT:-90}"
SSH_ALIAS="${COLAB_SSH_ALIAS:-colab-cyber}"
PORT="${COLAB_PORT:-8000}"
ABLIT="${ABLIT:-1}"
CYBER_EXPLICIT=0
[[ -n "${CYBER+set}" ]] && CYBER_EXPLICIT=1
CYBER="${CYBER:-1}"
NO_DRIVE="${NO_DRIVE:-0}"
COLAB_RESTART="${COLAB_RESTART:-0}"
AUTO_SSH_KEY="${AUTO_SSH_KEY:-0}"
COLAB_SMOKE="${COLAB_SMOKE:-0}"
TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:-}"
API_KEY_FILE="${COLAB_API_KEY_FILE:-${HOME}/.config/colab-cyber/api_key}"

file_mode_octal() {
  if stat -c '%a' "$1" >/dev/null 2>&1; then
    stat -c '%a' "$1"
  else
    stat -f '%Lp' "$1"
  fi
}

file_uid() {
  if stat -c '%u' "$1" >/dev/null 2>&1; then
    stat -c '%u' "$1"
  else
    stat -f '%u' "$1"
  fi
}

resolve_or_create_api_key() {
  if [[ -n "$TENSORFOLD_API_KEY" ]]; then
    return 0
  fi
  if [[ -f "$API_KEY_FILE" ]]; then
    local mode owner me
    mode=$(file_mode_octal "$API_KEY_FILE")
    owner=$(file_uid "$API_KEY_FILE")
    me=$(id -u)
    if [[ "$owner" != "$me" ]] || [[ "$mode" != "600" && "$mode" != "400" ]]; then
      die "$API_KEY_FILE must be owned by uid $me with mode 0600 (got uid $owner mode $mode); run: chmod 600 '$API_KEY_FILE'"
    fi
    TENSORFOLD_API_KEY=$(tr -d '\r\n' < "$API_KEY_FILE")
    [[ -n "$TENSORFOLD_API_KEY" ]] || die "$API_KEY_FILE is empty; delete it to auto-generate a new 256-bit key or set TENSORFOLD_API_KEY"
    return 0
  fi
  local key_dir
  key_dir=$(dirname "$API_KEY_FILE")
  mkdir -p "$key_dir"
  chmod 700 "$key_dir"
  (
    umask 077
    tmp_key=$(mktemp "${API_KEY_FILE}.tmp.XXXXXX")
    if ! python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$tmp_key"; then
      rm -f "$tmp_key"
      exit 1
    fi
    chmod 600 "$tmp_key"
    mv -f "$tmp_key" "$API_KEY_FILE"
  )
  TENSORFOLD_API_KEY=$(tr -d '\r\n' < "$API_KEY_FILE")
  [[ -n "$TENSORFOLD_API_KEY" ]] || die "Failed to generate API key at $API_KEY_FILE"
  log "Generated per-user 256-bit API key at $API_KEY_FILE (mode 0600)"
}

if [[ -n "$PROFILE_CLI" ]]; then
  MODEL_PROFILE_RAW="$PROFILE_CLI"
elif [[ -n "${MODEL_PROFILE:-}" ]]; then
  MODEL_PROFILE_RAW="$MODEL_PROFILE"
elif (( CYBER_EXPLICIT == 1 )) && [[ "$CYBER" == "0" ]]; then
  MODEL_PROFILE_RAW="qwen4"
else
  MODEL_PROFILE_RAW="cyber"
fi

case "$MODEL_PROFILE_RAW" in
  auto)
    MODEL_PROFILE="auto"
    ;;
  cyber|cyber-frost)
    MODEL_PROFILE="cyber"
    CYBER=1
    ;;
  qwen4)
    MODEL_PROFILE="qwen4"
    CYBER=0
    ;;
  cyber-frost-35b-fp8)
    MODEL_PROFILE="cyber-frost-35b-fp8"
    CYBER=1
    ;;
  qwen4-35b-fp8|qwen4-fp8)
    MODEL_PROFILE="qwen4-35b-fp8"
    CYBER=0
    ;;
  qwen4-th-fp8|qwen4-th|th|thai)
    MODEL_PROFILE="qwen4-th-fp8"
    CYBER=0
    ;;
  cyber-frost-35b-exl3|cyber-exl3)
    MODEL_PROFILE="cyber-frost-35b-exl3"
    CYBER=1
    ;;
  qwen4-35b-exl3|qwen4-exl3)
    MODEL_PROFILE="qwen4-35b-exl3"
    CYBER=0
    ;;
  qwen38-flash-next|qwen38|flash-next)
    MODEL_PROFILE="qwen38-flash-next"
    CYBER=0
    ;;
  *)
    usage_die "Unknown MODEL_PROFILE='$MODEL_PROFILE_RAW' (expected: auto | cyber | qwen4 | cyber-frost-35b-fp8 | qwen4-35b-fp8 | qwen4-th-fp8 | cyber-frost-35b-exl3 | qwen4-35b-exl3 | qwen38-flash-next)"
    ;;
esac

validate_gpu_enum() {
  local val=$1
  local label=$2
  case "$val" in
    T4|L4|G4|A100|H100) ;;
    *) usage_die "Unsupported $label='$val'. Must be strictly one of: T4, L4, G4, A100, H100 (google-colab-cli silently falls back to A100 on unknown strings)" ;;
  esac
}

if [[ "$GPU_RAW" != "auto" ]]; then
  validate_gpu_enum "$GPU_RAW" "COLAB_GPU"
fi

case "$HIGH_MEM" in
  0|1|auto) ;;
  *) usage_die "COLAB_HIGH_MEM must be 0, 1, or auto, not '$HIGH_MEM'" ;;
esac
[[ "$WAIT_MINUTES" =~ ^[0-9]+$ ]] || usage_die "COLAB_WAIT_MINUTES must be a non-negative integer, not '$WAIT_MINUTES'"
[[ "$WAIT_INTERVAL" =~ ^[1-9][0-9]*$ ]] || usage_die "COLAB_WAIT_INTERVAL must be a positive integer, not '$WAIT_INTERVAL'"
[[ "$ASSIGN_RETRIES" =~ ^[0-9]+$ ]] || usage_die "COLAB_CLI_ASSIGN_RETRIES must be a non-negative integer, not '$ASSIGN_RETRIES'"
[[ "$REQUEST_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || usage_die "COLAB_CLI_REQUEST_TIMEOUT must be a positive integer, not '$REQUEST_TIMEOUT'"
[[ "$ABLIT" =~ ^[01]$ ]] || usage_die "ABLIT must be 0 or 1, not '$ABLIT'"
[[ "$CYBER" =~ ^[01]$ ]] || usage_die "CYBER must be 0 or 1, not '$CYBER'"
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || usage_die "COLAB_PORT must be 1..65535, not '$PORT'"

# Validate explicit profile vs explicit GPU compatibility early.
validate_profile_gpu() {
  local prof=$1
  local gpu=$2
  case "$prof" in
    qwen38-flash-next)
      if [[ "$gpu" != "G4" ]]; then
        usage_die "MODEL_PROFILE=qwen38-flash-next requires G4 (Blackwell sm_120 + 96 GB VRAM), not '$gpu'. For H100 (80 GB sm_90), use MODEL_PROFILE=cyber-frost-35b-fp8; for A100/L4/T4, use MODEL_PROFILE=cyber (or cyber-frost-35b-exl3)."
      fi
      ;;
    cyber-frost-35b-fp8|qwen4-35b-fp8|qwen4-th-fp8)
      case "$gpu" in
        H100|G4) ;;
        *) usage_die "MODEL_PROFILE=$prof requires FP8 tensor cores and >=52 GiB VRAM (H100 or G4), not '$gpu'. Use --profile cyber (or cyber-frost-35b-exl3) to run on A100/L4/T4." ;;
      esac
      ;;
  esac
}

if [[ "$HIGH_MEM" == "1" ]]; then
  case "$GPU_RAW" in
    G4|L4|H100|T4)
      usage_die "COLAB_HIGH_MEM=1 is rejected by Colab (HTTP 400) on single-shape '$GPU_RAW' accelerators; use COLAB_HIGH_MEM=auto or 0 (only A100 supports --high-mem)."
      ;;
  esac
fi

GPU_CANDIDATES=()
if [[ -n "$GPU_ORDER_RAW" ]]; then
  IFS=',' read -r -a _raw_order <<<"$GPU_ORDER_RAW"
  for _g in "${_raw_order[@]}"; do
    _g=$(printf '%s' "$_g" | tr -d '[:space:]')
    [[ -n "$_g" ]] || continue
    validate_gpu_enum "$_g" "COLAB_GPU_ORDER entry"
    validate_profile_gpu "$MODEL_PROFILE" "$_g"
    GPU_CANDIDATES+=("$_g")
  done
  (( ${#GPU_CANDIDATES[@]} > 0 )) || usage_die "COLAB_GPU_ORDER='$GPU_ORDER_RAW' produced an empty GPU list"
elif [[ "$GPU_RAW" != "auto" ]]; then
  validate_profile_gpu "$MODEL_PROFILE" "$GPU_RAW"
  GPU_CANDIDATES=("$GPU_RAW")
else
  case "$MODEL_PROFILE" in
    cyber|qwen4)
      GPU_CANDIDATES=(H100 G4 A100 L4)
      ;;
    cyber-frost-35b-fp8|qwen4-35b-fp8|qwen4-th-fp8)
      GPU_CANDIDATES=(H100 G4)
      ;;
    cyber-frost-35b-exl3|qwen4-35b-exl3)
      GPU_CANDIDATES=(A100 L4 T4)
      ;;
    qwen38-flash-next)
      GPU_CANDIDATES=(G4)
      ;;
    auto)
      GPU_CANDIDATES=(G4 H100 A100 L4)
      ;;
  esac
fi
PRIMARY_GPU="${GPU_CANDIDATES[0]}"
GPU_WATERFALL_STR=$(IFS=','; printf '%s' "${GPU_CANDIDATES[*]}")
ALLOCATED_GPU=""

# Preserve any default gcloud ADC (~/.config/gcloud/application_default_credentials.json)
# by honouring an isolated personal Colab ADC file when present.
DEFAULT_ADC_FILE="${HOME}/.config/colab-cli/gcloud/application_default_credentials.json"
ADC_FILE="${COLAB_ADC_FILE:-}"
if [[ -z "$ADC_FILE" && -f "$DEFAULT_ADC_FILE" ]]; then
  ADC_FILE="$DEFAULT_ADC_FILE"
fi
AUTH_MODE="${COLAB_AUTH:-}"
if [[ -n "$ADC_FILE" ]]; then
  export GOOGLE_APPLICATION_CREDENTIALS="$ADC_FILE"
  [[ -n "$AUTH_MODE" ]] || AUTH_MODE="adc"
fi
if [[ -n "$AUTH_MODE" && "$AUTH_MODE" != "adc" && "$AUTH_MODE" != "oauth2" ]]; then
  usage_die "COLAB_AUTH must be 'adc' or 'oauth2', not '$AUTH_MODE'"
fi

resolve_colab_bin() {
  if [[ -n "${COLAB_BIN_OVERRIDE:-}" ]]; then
    printf '%s\n' "$COLAB_BIN_OVERRIDE"
    return 0
  fi
  command -v colab 2>/dev/null || return 1
}

colab_python() {
  if [[ -n "${COLAB_PYTHON_OVERRIDE:-}" ]]; then
    printf '%s\n' "$COLAB_PYTHON_OVERRIDE"
    return 0
  fi
  local bin first interp
  bin=$(resolve_colab_bin) || return 1
  first=$(head -n 1 "$bin" 2>/dev/null || true)
  if [[ "$first" == '#!'*python* ]]; then
    interp=$(printf '%s\n' "${first#\#!}" | awk '{print $1}')
    if [[ -x "$interp" ]]; then
      printf '%s\n' "$interp"
      return 0
    fi
  fi
  return 1
}

colab_cmd() {
  local bin
  bin=$(resolve_colab_bin) || die "colab CLI not found. Install with: uv tool install -U google-colab-cli"
  local -a args=()
  [[ -n "$AUTH_MODE" ]] && args+=("--auth=$AUTH_MODE")
  [[ -n "${COLAB_CONFIG:-}" ]] && args+=(--config "$COLAB_CONFIG")
  if (( ${#args[@]} > 0 )); then
    COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT" "$bin" "${args[@]}" "$@"
  else
    COLAB_CLI_REQUEST_TIMEOUT="$REQUEST_TIMEOUT" "$bin" "$@"
  fi
}

# Returns private_key_path|key_type via stdout; rejects ssh-rsa (HTTP 400 from Colab).
resolve_ssh_key() {
  local candidate="${COLAB_SSH_KEY:-}"
  if [[ -z "$candidate" ]]; then
    if [[ -f "${HOME}/.ssh/id_ed25519" || -f "${HOME}/.ssh/id_ed25519.pub" ]]; then
      candidate="${HOME}/.ssh/id_ed25519"
    elif [[ -f "${HOME}/.ssh/id_ed25519_colab" || -f "${HOME}/.ssh/id_ed25519_colab.pub" ]]; then
      candidate="${HOME}/.ssh/id_ed25519_colab"
    elif [[ -f "${HOME}/.ssh/id_ecdsa" || -f "${HOME}/.ssh/id_ecdsa.pub" ]]; then
      candidate="${HOME}/.ssh/id_ecdsa"
    elif [[ "$AUTO_SSH_KEY" == "1" ]]; then
      mkdir -p "${HOME}/.ssh"
      chmod 700 "${HOME}/.ssh"
      candidate="${HOME}/.ssh/id_ed25519_colab"
      log "Generating dedicated ed25519 SSH key for Colab ($candidate)" >&2
      ssh-keygen -q -t ed25519 -f "$candidate" -N "" -C "colab-cyber"
    elif [[ -f "${HOME}/.ssh/id_rsa" || -f "${HOME}/.ssh/id_rsa.pub" ]]; then
      usage_die "Only an RSA key (~/.ssh/id_rsa) was found; Colab SSH rejects ssh-rsa with HTTP 400. Generate an ed25519 key: ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N \"\" (or set AUTO_SSH_KEY=1)"
    else
      usage_die "No ed25519 or ecdsa SSH key found under ~/.ssh. Generate one: ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N \"\" (or set AUTO_SSH_KEY=1)"
    fi
  fi

  local priv_path pub_path key_line key_type
  if [[ "$candidate" == *.pub ]]; then
    pub_path="$candidate"
    priv_path="${candidate%.pub}"
  else
    priv_path="$candidate"
    pub_path="${candidate}.pub"
  fi

  if [[ -f "$pub_path" ]]; then
    key_line=$(head -n 1 "$pub_path")
  elif [[ -f "$priv_path" ]]; then
    key_line=$(ssh-keygen -y -f "$priv_path" 2>/dev/null || true)
  else
    usage_die "SSH key not found: $candidate"
  fi

  key_type=$(awk '{print $1}' <<<"$key_line")
  case "$key_type" in
    ssh-ed25519|ecdsa-sha2-nistp256|ecdsa-sha2-nistp384|ecdsa-sha2-nistp521)
      printf '%s|%s\n' "$priv_path" "$key_type"
      ;;
    ssh-rsa)
      usage_die "SSH key '$candidate' is ssh-rsa, which Colab SSH rejects with HTTP 400. Generate an ed25519 key: ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N \"\""
      ;;
    *)
      usage_die "Unsupported SSH key type '${key_type:-unknown}' in '$candidate'. Colab requires ssh-ed25519 or ecdsa-sha2-nistp{256,384,521}"
      ;;
  esac
}

ssh_alias_configured() {
  if [[ -z "${COLAB_SSH_ALIAS:-}" && ( "$SESSION" != "llm" || "$PORT" != "8000" ) ]]; then
    return 1
  fi
  ssh -G "$SSH_ALIAS" 2>/dev/null | grep -qi '^proxycommand '
}

# Run ssh using configured $SSH_ALIAS when present, or a self-contained ProxyCommand ControlMaster otherwise.
run_ssh_tunnel() {
  mkdir -p "${HOME}/.ssh"
  chmod 700 "${HOME}/.ssh"
  if ssh_alias_configured; then
    ( umask 077; exec ssh "$@" -- "$SSH_ALIAS" )
    return
  fi
  local bin key_info priv_key auth_flag=""
  bin=$(resolve_colab_bin) || die "colab CLI not found"
  key_info=$(resolve_ssh_key)
  priv_key=${key_info%%|*}
  [[ -n "$AUTH_MODE" ]] && auth_flag="--auth=$AUTH_MODE "
  (
    umask 077
    exec ssh \
      -S "${HOME}/.ssh/cm-colab-${SESSION}" \
      -i "$priv_key" \
      -o IdentitiesOnly=yes \
      -o ControlMaster=auto \
      -o ControlPersist=10m \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      -o LogLevel=ERROR \
      -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -o "ProxyCommand=${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION} -i ${priv_key}" \
      -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" \
      "$@" \
      root@colab-runtime
  )
}

run_ssh_remote() {
  if ssh_alias_configured; then
    # shellcheck disable=SC2029
    ssh -T "$SSH_ALIAS" "$@"
    return $?
  fi
  local bin key_info priv_key auth_flag=""
  bin=$(resolve_colab_bin) || die "colab CLI not found"
  key_info=$(resolve_ssh_key)
  priv_key=${key_info%%|*}
  [[ -n "$AUTH_MODE" ]] && auth_flag="--auth=$AUTH_MODE "
  # shellcheck disable=SC2029
  ssh -T \
    -S "${HOME}/.ssh/cm-colab-${SESSION}" \
    -i "$priv_key" \
    -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o LogLevel=ERROR \
    -o "ProxyCommand=${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION} -i ${priv_key}" \
    root@colab-runtime "$@"
}

# Multiplex over an existing ControlMaster when active so idempotent re-runs avoid
# Colab's concurrent-SSH HTTP 429 limit and keep the user's open tunnel alive.
vm_ssh() {
  if run_ssh_tunnel -O check >/dev/null 2>&1; then
    run_ssh_remote "$@"
  else
    colab_cmd ssh -s "$SESSION" -- "$@"
  fi
}

describe_profile() {
  case "$MODEL_PROFILE" in
    cyber)
      echo "Cyber-Frost-35B (H100/G4 -> FP8 TensorFold + DFlash2; A100/L4/T4 -> EXL3 ExLlamaV3 v1.7.0 + MTP, ungated)"
      ;;
    qwen4)
      echo "Qwen4-35B-A3B (H100/G4 -> FP8 TensorFold + DFlash2; A100/L4/T4 -> EXL3 ExLlamaV3 v1.7.0 + MTP, ungated)"
      ;;
    cyber-frost-35b-fp8)
      echo "Blackfrost-AI/Cyber-Frost-35B-FP8 + Cyber-Frost-35B-DFlash2 (MiaAI Qwen4 TensorFold, CYBER=1, ungated)"
      ;;
    qwen4-35b-fp8)
      echo "Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2 (MiaAI Qwen4 TensorFold, ungated)"
      ;;
    cyber-frost-35b-exl3)
      echo "Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw} (ExLlamaV3 v1.7.0 + exl3_gateway.py, ungated)"
      ;;
    qwen4-35b-exl3)
      echo "Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw} (ExLlamaV3 v1.7.0 + exl3_gateway.py, ungated)"
      ;;
    qwen38-flash-next)
      echo "nvidia/Qwen3.8-Flash-Next-FP4-Local (TensorFold Zig v1.1.4 + 25 patches) | ABLIT=$ABLIT"
      ;;
    auto)
      echo "auto (G4 -> Qwen3.8-Flash-Next ABLIT=$ABLIT or Cyber-Frost-35B-FP8; H100 -> Cyber-Frost-35B-FP8; A100/L4/T4 -> Cyber-Frost-35B-EXL3)"
      ;;
  esac
}

cmd_plan() {
  local bin key_info priv_key key_type
  if bin=$(resolve_colab_bin); then
    log "colab binary: $bin"
  else
    warn "colab binary: NOT INSTALLED (run: uv tool install -U google-colab-cli)"
    bin="/ABSOLUTE/PATH/TO/colab"
  fi
  if key_info=$(resolve_ssh_key 2>&1); then
    priv_key=${key_info%%|*}
    key_type=${key_info#*|}
    log "SSH key: $priv_key ($key_type)"
  else
    warn "$key_info"
    priv_key="${HOME}/.ssh/id_ed25519"
  fi
  log "Session: $SESSION | Profile: $MODEL_PROFILE | GPU waterfall: $GPU_WATERFALL_STR | SSH alias: $SSH_ALIAS | Port: 127.0.0.1:$PORT"
  log "Model: $(describe_profile)"
  log "Auth mode: ${AUTH_MODE:-oauth2 (default)} | Isolated ADC file: ${ADC_FILE:-<not set>} | Timeout: ${REQUEST_TIMEOUT}s | Assign retries: ${ASSIGN_RETRIES}"
  case "$MODEL_PROFILE" in
    cyber|qwen4|cyber-frost-35b-fp8|qwen4-35b-fp8|cyber-frost-35b-exl3|qwen4-35b-exl3)
      log "HF_TOKEN: $([[ -n "${HF_TOKEN:-}" ]] && echo '<set>' || echo '<unset; optional — checkpoint and drafter are public Apache-2.0>')"
      ;;
    *)
      log "HF_TOKEN: $([[ -n "${HF_TOKEN:-}" ]] && echo '<set>' || echo '<unset; required on first G4 ABLIT=1 run unless cached on Drive; optional for H100/A100/L4 Cyber-Frost>')"
      ;;
  esac
  cat <<EOF

Planned workflow (read-only dry plan; no Colab session was created):
  1. $0 print-ssh-config              # add to ~/.ssh/config (uses $bin and $priv_key)
  2. $0 install-skill all             # install colab-operator SKILL.md for Claude/Codex/.agents
  3. $0 up                            # allocate ($GPU_WATERFALL_STR), mount Drive, start tmux server, open tunnel
  4. $0 smoke                         # verify 401 negative control, random math, tool call, /v1/messages
  5. $0 down                          # close SSH ControlMaster and colab stop -s $SESSION
EOF
}

cmd_print_ssh_config() {
  local bin key_info priv_key auth_flag="" adc_env_prefix=""
  bin=$(resolve_colab_bin) || die "colab CLI not found (set COLAB_BIN_OVERRIDE or run: uv tool install -U google-colab-cli)"
  [[ "$bin" == /* ]] || die "colab binary path must be absolute for OpenSSH ProxyCommand (got '$bin')"
  key_info=$(resolve_ssh_key)
  priv_key=${key_info%%|*}
  [[ -n "$AUTH_MODE" ]] && auth_flag="--auth=$AUTH_MODE "
  if [[ -n "$ADC_FILE" && "$AUTH_MODE" == "adc" ]]; then
    adc_env_prefix="/usr/bin/env GOOGLE_APPLICATION_CREDENTIALS=${ADC_FILE} "
  fi

  cat <<EOF
# Persistent ${PRIMARY_GPU} session (connects to existing '${SESSION}' session regardless of active GPU; stop with \`colab stop -s ${SESSION}\`)
Host ${SSH_ALIAS}
    User root
    IdentityFile ${priv_key}
    IdentitiesOnly yes
    ProxyCommand ${adc_env_prefix}${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION} --gpu ${PRIMARY_GPU} -i ${priv_key}
    LocalForward 127.0.0.1:${PORT} 127.0.0.1:${PORT}
    ExitOnForwardFailure yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    LogLevel ERROR
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/cm-%C
    ControlPersist 10m

# Ephemeral ${PRIMARY_GPU} variant: \`--rm\` catches SIGHUP on disconnect and auto-destroys the VM
Host ${SSH_ALIAS}-rm
    User root
    IdentityFile ${priv_key}
    IdentitiesOnly yes
    ProxyCommand ${adc_env_prefix}${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION}-rm --gpu ${PRIMARY_GPU} --rm -i ${priv_key}
    LocalForward 127.0.0.1:${PORT} 127.0.0.1:${PORT}
    ExitOnForwardFailure yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    LogLevel ERROR
    ServerAliveInterval 30
    ServerAliveCountMax 3
EOF

  if [[ "$SSH_ALIAS" == "colab-cyber" && "$PRIMARY_GPU" == "H100" ]]; then
    cat <<EOF

# Persistent G4 (RTX PRO 6000 Blackwell 96 GB) variant sharing session '${SESSION}'
Host colab-g4
    User root
    IdentityFile ${priv_key}
    IdentitiesOnly yes
    ProxyCommand ${adc_env_prefix}${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION} --gpu G4 -i ${priv_key}
    LocalForward 127.0.0.1:${PORT} 127.0.0.1:${PORT}
    ExitOnForwardFailure yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    LogLevel ERROR
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/cm-%C
    ControlPersist 10m
EOF
  elif [[ "$SSH_ALIAS" == "colab-g4" && "$PRIMARY_GPU" == "G4" ]]; then
    cat <<EOF

# Persistent H100 variant (shares session '${SESSION}'; ideal for Cyber-Frost-35B-FP8 / Qwen4-35B-FP8)
Host colab-h100
    User root
    IdentityFile ${priv_key}
    IdentitiesOnly yes
    ProxyCommand ${adc_env_prefix}${bin} ${auth_flag}ssh --proxy-mode -s ${SESSION} --gpu H100 -i ${priv_key}
    LocalForward 127.0.0.1:${PORT} 127.0.0.1:${PORT}
    ExitOnForwardFailure yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    LogLevel ERROR
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ControlMaster auto
    ControlPath ~/.ssh/cm-%C
    ControlPersist 10m
EOF
  fi
}

cmd_install_ssh_config() {
  local ssh_dir="${HOME}/.ssh"
  local cfg="${ssh_dir}/config"
  mkdir -p "$ssh_dir"
  chmod 700 "$ssh_dir"
  if [[ -f "$cfg" ]] && grep -Eq "^[[:space:]]*Host[[:space:]]+(.*[[:space:]])?${SSH_ALIAS}([[:space:]]|\$)" "$cfg" 2>/dev/null; then
    log "SSH alias '${SSH_ALIAS}' already exists in $cfg (no changes made)"
    return 0
  fi
  local block had_content=0
  [[ -s "$cfg" ]] && had_content=1
  block=$(cmd_print_ssh_config)
  {
    if (( had_content == 1 )); then
      printf '\n'
    fi
    printf '%s\n' "$block"
  } >> "$cfg"
  chmod 600 "$cfg"
  log "Installed SSH Host '${SSH_ALIAS}' into $cfg"
}

cmd_print_claude_hook() {
  cat <<'EOF'
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "bash -c 'export PATH=\"$HOME/.local/bin:$PATH\"; ADC=\"${COLAB_ADC_FILE:-$HOME/.config/colab-cli/gcloud/application_default_credentials.json}\"; if [ -f \"$ADC\" ]; then export GOOGLE_APPLICATION_CREDENTIALS=\"$ADC\"; OUT=$(colab --auth=adc sessions 2>/dev/null); else OUT=$(colab sessions 2>/dev/null); fi; if echo \"$OUT\" | grep -Eq \"T4|L4|G4|A100|H100|CPU|TPU\"; then echo \"WARNING: Active Colab VM still running - run colab stop before finishing:\" >&2; echo \"$OUT\" >&2; fi'"
          }
        ]
      }
    ]
  }
}
EOF
}

cmd_install_skill() {
  local target="${1:-all}"
  local bin skill_content
  bin=$(resolve_colab_bin) || die "colab CLI not found. Install with: uv tool install -U google-colab-cli"
  skill_content=$("$bin" skill)
  [[ -n "$skill_content" ]] || die "colab skill returned empty output"

  write_skill() {
    local dir=$1
    mkdir -p "$dir"
    printf '%s\n' "$skill_content" > "$dir/SKILL.md"
    log "Installed colab-operator skill -> $dir/SKILL.md"
  }

  case "$target" in
    claude)         write_skill "${HOME}/.claude/skills/colab-operator" ;;
    codex)          write_skill "${HOME}/.codex/skills/colab-operator" ;;
    agents)         write_skill "${HOME}/.agents/skills/colab-operator" ;;
    project-agents) write_skill ".agents/skills/colab-operator" ;;
    all)
      write_skill "${HOME}/.claude/skills/colab-operator"
      write_skill "${HOME}/.codex/skills/colab-operator"
      write_skill "${HOME}/.agents/skills/colab-operator"
      ;;
    *) usage_die "Unknown install-skill target '$target' (expected: claude | codex | agents | project-agents | all)" ;;
  esac
}

cmd_check_account() {
  log "Checking active Compute Unit balance and server sessions"
  colab_cmd usage
  colab_cmd sessions
  local py
  if py=$(colab_python); then
    COLAB_AUTH_MODE="$AUTH_MODE" COLAB_CONFIG_PATH="${COLAB_CONFIG:-}" TARGET_GPUS="$GPU_WATERFALL_STR" "$py" - <<'PY' || true
import os
from urllib.parse import urljoin
from colab_cli.auth import AuthProvider
from colab_cli.client import TUN_ENDPOINT
from colab_cli.common import state

if os.environ.get("COLAB_AUTH_MODE") == "adc":
    state.auth_provider = AuthProvider.ADC
if os.environ.get("COLAB_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CONFIG_PATH"]

url = urljoin(state.client.colab_domain, f"{TUN_ENDPOINT}/ccu-info")
info = state.client._issue_request(url, schema=dict) or {}
gpus = info.get("eligibleGpus") or []
tpus = info.get("eligibleTpus") or []
targets = [g for g in os.environ.get("TARGET_GPUS", "G4,H100").split(",") if g]
print(f"[colab-op] Eligible GPUs: {', '.join(gpus) if gpus else '(none reported)'}")
print(f"[colab-op] Eligible TPUs: {', '.join(tpus) if tpus else '(none reported)'}")
for target in targets:
    if target in gpus:
        print(f"[colab-op] Entitlement check OK: '{target}' is enabled on this account (HTTP 503 on allocate means regional unreserved pool exhaustion, not Terms-of-Service or missing entitlement).")
    else:
        print(f"[colab-op] WARN: '{target}' is not listed in eligibleGpus.")
PY
  fi
}

try_adopt_orphan() {
  local want_gpu="${1:-$PRIMARY_GPU}"
  local py adopted
  py=$(colab_python) || return 1
  if adopted=$(COLAB_AUTH_MODE="$AUTH_MODE" COLAB_CONFIG_PATH="${COLAB_CONFIG:-}" \
    TARGET_GPU="$want_gpu" TARGET_SESSION="$SESSION" "$py" - <<'PY' 2>/dev/null
import os
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.state import SessionState

if os.environ.get("COLAB_AUTH_MODE") == "adc":
    state.auth_provider = AuthProvider.ADC
if os.environ.get("COLAB_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CONFIG_PATH"]

target_gpu = os.environ["TARGET_GPU"]
session_name = os.environ["TARGET_SESSION"]
sessions, assignments = state.sync_sessions()
tracked = {s.endpoint for s in sessions.values()}
for a in assignments:
    if a.endpoint not in tracked and a.accelerator.value == target_gpu:
        s = SessionState(
            name=session_name,
            token=a.runtime_proxy_info.token,
            url=a.runtime_proxy_info.url,
            endpoint=a.endpoint,
            token_expires_at=a.runtime_proxy_info.expires_at(),
            variant=a.variant.name,
            accelerator=a.accelerator.value,
            machine_shape=a.machine_shape.name,
        )
        state.store.add(s)
        print(f"{a.endpoint} ({a.accelerator.value}, {a.machine_shape.name})")
        sys.exit(0)
sys.exit(1)
PY
  ); then
    ALLOCATED_GPU="$want_gpu"
    log "Adopted unindexed server-side $want_gpu runtime as session '$SESSION': $adopted"
    return 0
  fi
  return 1
}

cmd_adopt() {
  local cand
  for cand in "${GPU_CANDIDATES[@]}"; do
    if try_adopt_orphan "$cand"; then
      return 0
    fi
  done
  die "No unindexed [?] server-side runtime matching (${GPU_WATERFALL_STR}) found to adopt as '$SESSION' (check: colab sessions)"
}

parse_session_gpu() {
  local sess_list=$1
  local line hw=""
  line=$(grep -F "[$SESSION]" <<<"$sess_list" | head -n 1 || true)
  if [[ "$line" =~ Hardware:[[:space:]]*([A-Za-z0-9]+) ]]; then
    hw=${BASH_REMATCH[1]}
  fi
  printf '%s\n' "$hw"
}

allocate_session() {
  local deadline=$(( SECONDS + WAIT_MINUTES * 60 ))
  local attempt=0 out="" rc=0 sess_list="" seen_503=0

  while true; do
    attempt=$(( attempt + 1 ))
    sess_list=$(colab_cmd sessions 2>&1 || true)
    if grep -Fq "[$SESSION]" <<<"$sess_list"; then
      ALLOCATED_GPU=$(parse_session_gpu "$sess_list")
      [[ -n "$ALLOCATED_GPU" ]] || ALLOCATED_GPU="$PRIMARY_GPU"
      log "Reusing existing session '$SESSION' (Hardware: $ALLOCATED_GPU)"
      return 0
    fi

    local idx=0 cand_gpu=""
    local total=${#GPU_CANDIDATES[@]}
    for (( idx=0; idx<total; idx++ )); do
      cand_gpu="${GPU_CANDIDATES[$idx]}"
      if try_adopt_orphan "$cand_gpu"; then
        return 0
      fi

      # Never pass --high-mem on single-shape G4/H100/L4/T4 (Colab rejects G4+shape=hm with HTTP 400).
      # On A100 with COLAB_HIGH_MEM=auto, try 80 GB (--high-mem) first, then standard 40 GB before moving on.
      local -a shape_attempts=()
      if [[ "$cand_gpu" == "A100" && "$HIGH_MEM" == "auto" ]]; then
        shape_attempts=("high-mem" "standard")
      elif [[ "$HIGH_MEM" == "1" ]]; then
        shape_attempts=("high-mem")
      else
        shape_attempts=("standard")
      fi

      local shape=""
      for shape in "${shape_attempts[@]}"; do
        local -a new_args=(new -s "$SESSION" --gpu "$cand_gpu")
        local shape_label=""
        if [[ "$shape" == "high-mem" ]]; then
          new_args+=(--high-mem)
          shape_label=" --high-mem"
        fi

        log "Allocating session '$SESSION' on --gpu ${cand_gpu}${shape_label} (cycle $attempt, retries=$ASSIGN_RETRIES)"
        rc=0
        out=$(COLAB_CLI_ASSIGN_RETRIES="$ASSIGN_RETRIES" colab_cmd "${new_args[@]}" 2>&1) || rc=$?
        printf '%s\n' "$out"
        if (( rc == 0 )); then
          ALLOCATED_GPU="$cand_gpu"
          return 0
        fi
        if grep -Eq 'HTTP 503|Service Unavailable' <<<"$out"; then
          seen_503=1
        fi

        # Guard against Issue #263: a timed-out POST /tun/m/assign can still finish asynchronously.
        if try_adopt_orphan "$cand_gpu"; then
          return 0
        fi

        if [[ "$shape" == "high-mem" && "$cand_gpu" == "A100" && "$HIGH_MEM" == "auto" ]]; then
          warn "A100 --high-mem (80 GB) unavailable; trying standard A100 (40 GB)"
        fi
      done

      if (( idx + 1 < total )); then
        warn "$cand_gpu allocation unavailable; trying next accelerator in waterfall (${GPU_CANDIDATES[$((idx + 1))]})"
      fi
    done

    if (( WAIT_MINUTES > 0 && SECONDS < deadline )); then
      local remain=$(( deadline - SECONDS ))
      warn "All candidate GPUs (${GPU_WATERFALL_STR}) unavailable; waiting ${WAIT_INTERVAL}s before retry (~${remain}s budget left)"
      sleep "$WAIT_INTERVAL"
      continue
    fi

    if (( seen_503 == 1 )); then
      cat >&2 <<EOF
[colab-op] Diagnosis: Colab's unreserved (${GPU_WATERFALL_STR}) pool returned HTTP 503 on POST /tun/m/assign.
[colab-op]   - On an already-active Pro+/Ultra account, colab-cli's canned Terms-of-Service
[colab-op]     hint is a generic 503 message, NOT a missing ToS acceptance.
[colab-op]   - Verify entitlement & zero leaked orphans: $0 check-account
[colab-op]   - Auto-poll across H100 -> G4 (FP8) -> A100 -> L4 (EXL3) for Cyber-Frost-35B (ungated):
[colab-op]       COLAB_WAIT_MINUTES=20 CYBER=1 $0 up
[colab-op]   - Or jump straight to L4 (24 GB, 3.5bpw EXL3, ~3-5 CU/hr, high midday availability):
[colab-op]       COLAB_GPU=L4 CYBER=1 $0 up
[colab-op]   - Tip: if a GPU connects via https://colab.research.google.com/ UI, $0 up auto-adopts the [?] runtime.
EOF
    fi
    return 1
  done
}

resolve_effective_profile() {
  local prof=$1
  local gpu=$2
  case "$prof" in
    auto)
      case "$gpu" in
        H100) echo "cyber-frost-35b-fp8" ;;
        A100|L4|T4) echo "cyber-frost-35b-exl3" ;;
        *) echo "auto" ;;
      esac
      ;;
    cyber)
      case "$gpu" in
        H100|G4) echo "cyber-frost-35b-fp8" ;;
        *) echo "cyber-frost-35b-exl3" ;;
      esac
      ;;
    qwen4)
      case "$gpu" in
        H100|G4) echo "qwen4-35b-fp8" ;;
        *) echo "qwen4-35b-exl3" ;;
      esac
      ;;
    *)
      echo "$prof"
      ;;
  esac
}

cmd_up() {
  [[ -x "$SERVE_SCRIPT" ]] || die "Missing executable $SERVE_SCRIPT"
  [[ -f "$GATEWAY_SCRIPT" ]] || die "Missing $GATEWAY_SCRIPT"
  resolve_ssh_key >/dev/null
  resolve_or_create_api_key

  log "Checking active Compute Unit balance"
  colab_cmd usage || warn "colab usage check failed; continuing"

  allocate_session || die "Failed to allocate session '$SESSION' on (${GPU_WATERFALL_STR})"

  local effective_profile
  effective_profile=$(resolve_effective_profile "$MODEL_PROFILE" "$ALLOCATED_GPU")
  validate_profile_gpu "$effective_profile" "$ALLOCATED_GPU"
  log "Allocated $ALLOCATED_GPU; launching MODEL_PROFILE=$effective_profile"

  if [[ "$NO_DRIVE" != 1 ]]; then
    if vm_ssh test -d /content/drive/MyDrive </dev/null >/dev/null 2>&1; then
      log "Google Drive already mounted at /content/drive/MyDrive"
    elif [[ -t 0 && -t 1 ]]; then
      log "Mounting Google Drive interactively (colab drivemount -s $SESSION)"
      colab_cmd drivemount -s "$SESSION"
    else
      die "Google Drive is not mounted and stdin/stdout is not a TTY. Run 'colab drivemount -s $SESSION' interactively first, or re-run with NO_DRIVE=1"
    fi
  fi

  log "Uploading colab-serve.sh and exl3_gateway.py to VM"
  # shellcheck disable=SC2016
  vm_ssh 'mkdir -p /content/colab-cyber && tmp=/content/colab-cyber/.serve.sh.tmp.$$ && cat > "$tmp" && chmod 0755 "$tmp" && mv -f "$tmp" /content/colab-cyber/serve.sh' < "$SERVE_SCRIPT"
  # shellcheck disable=SC2016
  vm_ssh 'mkdir -p /content/colab-cyber && tmp=/content/colab-cyber/.exl3_gateway.py.tmp.$$ && cat > "$tmp" && chmod 0755 "$tmp" && mv -f "$tmp" /content/colab-cyber/exl3_gateway.py' < "$GATEWAY_SCRIPT"

  log "Writing runtime environment to VM tmpfs (/run/colab-cyber.env, mode 0600)"
  {
    printf 'MODEL_PROFILE=%q\n' "$effective_profile"
    printf 'CYBER=%q\n' "$CYBER"
    printf 'ABLIT=%q\n' "$ABLIT"
    printf 'HOST=%q\n' "127.0.0.1"
    printf 'PORT=%q\n' "$PORT"
    printf 'TENSORFOLD_API_KEY=%q\n' "$TENSORFOLD_API_KEY"
    if [[ -n "${WORK_ROOT:-}" ]]; then printf 'WORK_ROOT=%q\n' "$WORK_ROOT"; fi
    if [[ -n "${DRIVE_ROOT:-}" ]]; then printf 'DRIVE_ROOT=%q\n' "$DRIVE_ROOT"; fi
    if [[ -n "${HF_TOKEN:-}" ]]; then printf 'HF_TOKEN=%q\n' "$HF_TOKEN"; fi
    if [[ -n "${YARN:-}" ]]; then printf 'YARN=%q\n' "$YARN"; fi
    if [[ -n "${PARALLEL:-}" ]]; then printf 'PARALLEL=%q\n' "$PARALLEL"; fi
    if [[ -n "${CONTEXT:-}" ]]; then printf 'CONTEXT=%q\n' "$CONTEXT"; fi
    if [[ -n "${THINKING:-}" ]]; then printf 'THINKING=%q\n' "$THINKING"; fi
    if [[ -n "${VISION:-}" ]]; then printf 'VISION=%q\n' "$VISION"; fi
    if [[ -n "${DFLASH:-}" ]]; then printf 'DFLASH=%q\n' "$DFLASH"; fi
    if [[ -n "${EXL3_CACHE_QUANT:-}" ]]; then printf 'EXL3_CACHE_QUANT=%q\n' "$EXL3_CACHE_QUANT"; fi
    if [[ -n "${EXL3_DRAFT:-}" ]]; then printf 'EXL3_DRAFT=%q\n' "$EXL3_DRAFT"; fi
    if [[ -n "${EXL3_GRID_GB:-}" ]]; then printf 'EXL3_GRID_GB=%q\n' "$EXL3_GRID_GB"; fi
    if [[ -n "${LOOP_PASSES:-}" ]]; then printf 'LOOP_PASSES=%q\n' "$LOOP_PASSES"; fi
    if [[ -n "${LOOP_CD_OMEGA:-}" ]]; then printf 'LOOP_CD_OMEGA=%q\n' "$LOOP_CD_OMEGA"; fi
    if [[ -n "${KV_DTYPE:-}" ]]; then printf 'KV_DTYPE=%q\n' "$KV_DTYPE"; fi
    if [[ -n "${KV_PAGES:-}" ]]; then printf 'KV_PAGES=%q\n' "$KV_PAGES"; fi
    if [[ -n "${PROMPT_CACHE_GIB:-}" ]]; then printf 'PROMPT_CACHE_GIB=%q\n' "$PROMPT_CACHE_GIB"; fi
    if [[ -n "${MEMORY_RESERVE_GIB:-}" ]]; then printf 'MEMORY_RESERVE_GIB=%q\n' "$MEMORY_RESERVE_GIB"; fi
    if [[ -n "${CACHE_WEIGHTS_ON_DRIVE:-}" ]]; then printf 'CACHE_WEIGHTS_ON_DRIVE=%q\n' "$CACHE_WEIGHTS_ON_DRIVE"; fi
    :
  } | {
    # shellcheck disable=SC2016
    vm_ssh 'umask 077 && tmp=/run/.colab-cyber.env.tmp.$$ && cat > "$tmp" && chmod 0600 "$tmp" && mv -f "$tmp" /run/colab-cyber.env'
  }

  if [[ "$COLAB_RESTART" == 1 ]]; then
    log "Restarting existing tmux session 'colab-cyber' (COLAB_RESTART=1)"
    vm_ssh "if tmux has-session -t colab-cyber 2>/dev/null; then tmux kill-session -t colab-cyber; for _i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do ss -ltn 'sport = :${PORT}' 2>/dev/null | grep -q LISTEN || break; sleep 1; done; fi" </dev/null
  fi

  log "Ensuring tmux session 'colab-cyber' is running on VM"
  vm_ssh 'command -v tmux >/dev/null || (DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends tmux); umask 077; mkdir -p -m 0700 /run/colab-cyber /content/colab-cyber; chmod 0700 /run/colab-cyber; touch /run/colab-cyber/serve.log && chmod 0600 /run/colab-cyber/serve.log; rm -f /content/colab-cyber/serve.log && ln -s /run/colab-cyber/serve.log /content/colab-cyber/serve.log; if tmux has-session -t colab-cyber 2>/dev/null; then rm -f /run/colab-cyber.env; echo "tmux colab-cyber already running"; else tmux new-session -d -s colab-cyber "bash -lc '\''umask 077; set -a; source /run/colab-cyber.env; rm -f /run/colab-cyber.env; set +a; exec /content/colab-cyber/serve.sh serve 2>&1 | tee -a /run/colab-cyber/serve.log'\''"; echo "started tmux colab-cyber"; fi' </dev/null

  if ! run_ssh_tunnel -O check >/dev/null 2>&1; then
    log "Opening multiplexed SSH tunnel (-> 127.0.0.1:$PORT on $ALLOCATED_GPU)"
    if ! run_ssh_tunnel -fN; then
      if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" \
          -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" >/dev/null 2>&1; then
        warn "127.0.0.1:${PORT} is already forwarding an authenticated tunnel; continuing"
      else
        die "Failed to bind local tunnel port 127.0.0.1:${PORT} (port already in use by another local process? Retry with: COLAB_PORT=8001 ./run.sh)"
      fi
    fi
  else
    log "SSH ControlMaster tunnel is already active"
  fi

  local default_wait_timeout=1800
  [[ "$ALLOCATED_GPU" == "T4" ]] && default_wait_timeout=3600
  local wait_timeout="${WAIT_TIMEOUT:-$default_wait_timeout}"
  local start=$SECONDS next_log=15
  log "Waiting for http://127.0.0.1:${PORT}/health (timeout ${wait_timeout}s)"
  until curl -sf --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if (( SECONDS - start >= wait_timeout )); then
      die "Timed out after ${wait_timeout}s waiting for http://127.0.0.1:${PORT}/health (inspect with: colab ssh -s $SESSION -- 'tail -40 /content/colab-cyber/serve.log')"
    fi
    if (( SECONDS - start >= next_log )); then
      local cache_sz=""
      cache_sz=$(run_ssh_remote 'du -sh /content/colab-cyber/hf-cache 2>/dev/null | cut -f1 || true' </dev/null || true)
      log "... $((SECONDS - start))s elapsed${cache_sz:+ (hf-cache: $cache_sz)}; latest remote log:"
      run_ssh_remote 'tail -5 /content/colab-cyber/serve.log 2>/dev/null || true' </dev/null | sed 's/^/  | /' || true
      next_log=$((next_log + 15))
    fi
    sleep 3
  done
  if ! curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" \
      -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" >/dev/null 2>&1; then
    die "Authenticated check on http://127.0.0.1:${PORT}/v1/models failed (running tmux session may be using a rotated API key). Re-run with: ./run.sh --restart"
  fi
  log "READY: http://127.0.0.1:${PORT}/v1 (OpenAI + Anthropic /v1/messages) on $ALLOCATED_GPU ($effective_profile) live after $((SECONDS - start))s"
}

cmd_code() {
  [[ -x "$COLABCCC_SCRIPT" ]] || die "Missing executable $COLABCCC_SCRIPT"
  local claude_bin="${CLAUDE_BIN_OVERRIDE:-$(command -v claude 2>/dev/null || true)}"
  if [[ -z "$claude_bin" ]]; then
    die "Claude Code CLI ('claude') was not found on PATH. Install it first (curl -fsSL https://claude.ai/install.sh | bash) or run '$0 up' for server-only mode."
  fi
  cmd_up
  if [[ "$COLAB_SMOKE" == "1" ]]; then
    cmd_smoke
  fi
  COLAB_PORT="$PORT" TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" "$COLABCCC_SCRIPT" "$@"
}

cmd_status() {
  log "SSH ControlMaster ($SSH_ALIAS):"
  if run_ssh_tunnel -O check 2>&1; then
    :
  else
    warn "SSH tunnel for $SSH_ALIAS is not active"
  fi
  log "Colab session status ($SESSION):"
  colab_cmd status -s "$SESSION" || true
  colab_cmd usage || true
  log "Local tunneled /health:"
  curl -sS --max-time 3 "http://127.0.0.1:${PORT}/health" || echo "unreachable"
  printf '\n'
}

cmd_smoke() {
  resolve_or_create_api_key
  local base="http://127.0.0.1:${PORT}"
  log "Running end-to-end smoke checks against $base"

  local served_model="${SMOKE_MODEL:-}"
  if [[ -z "$served_model" ]]; then
    served_model=$(curl -sf --max-time 10 "${base}/v1/models" \
      -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" | \
      python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or []; print(d[0]["id"] if d else "")' 2>/dev/null || true)
    [[ -n "$served_model" ]] || die "Failed to discover active model ID from ${base}/v1/models (set SMOKE_MODEL or verify tunnel + TENSORFOLD_API_KEY)"
  fi
  log "Active served model: $served_model"

  # 1. Negative control: bogus API key must be rejected with HTTP 401 on both OpenAI and Anthropic paths.
  local code_oai code_anth
  code_oai=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "${base}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer wrong-key-negative-control" \
    -d "{\"model\":\"${served_model}\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}")
  [[ "$code_oai" == "401" ]] || die "Negative control failed on /v1/chat/completions: expected HTTP 401 with bogus key, got $code_oai"

  code_anth=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "${base}/v1/messages" \
    -H "Content-Type: application/json" \
    -H "x-api-key: wrong-key-negative-control" \
    -H "anthropic-version: 2023-06-01" \
    -d "{\"model\":\"${served_model}\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}")
  [[ "$code_anth" == "401" ]] || die "Negative control failed on /v1/messages: expected HTTP 401 with bogus key, got $code_anth"
  log "PASS negative control: bogus key rejected with HTTP 401 on /v1/chat/completions and /v1/messages"

  # 2-4. Real unpredictable random math, structured tool call, and Anthropic /v1/messages checks.
  BASE_URL="$base" API_KEY="$TENSORFOLD_API_KEY" SERVED_MODEL="$served_model" python3 - <<'PY'
import json
import os
import random
import re
import sys
import urllib.request

base = os.environ["BASE_URL"]
key = os.environ["API_KEY"]
model = os.environ["SERVED_MODEL"]

def post(path, payload, headers):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200, f"{path}: HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))

# Check 2: OpenAI /v1/chat/completions random arithmetic (thinking enabled, sufficient max_tokens)
a = random.randint(1200, 9800)
b = random.randint(120, 980)
want = str(a * b)
r1 = post(
    "/v1/chat/completions",
    {
        "model": model,
        "temperature": 0,
        "max_tokens": 2048,
        "messages": [
            {"role": "user", "content": f"Compute {a} * {b}. Reply with only the integer product."}
        ],
    },
    {"Authorization": f"Bearer {key}"},
)
text1 = (r1["choices"][0]["message"].get("content") or "").strip()
digits1 = re.sub(r"[^0-9]", "", text1)
if want not in digits1:
    sys.exit(f"OpenAI arithmetic check failed: expected {want} for {a}*{b}, got {text1!r}")
print(f"[colab-op] PASS OpenAI arithmetic ({model}): {a} * {b} = {want}")

# Check 3: OpenAI structured tool call with random ticket id
ticket = f"TCK-{random.randint(10000, 99999)}"
r2 = post(
    "/v1/chat/completions",
    {
        "model": model,
        "temperature": 0,
        "max_tokens": 2048,
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_ticket",
                    "description": "Look up a support ticket by ID.",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticket_id": {"type": "string"}},
                        "required": ["ticket_id"],
                    },
                },
            }
        ],
        "messages": [{"role": "user", "content": f"Use lookup_ticket to inspect ticket {ticket}."}],
    },
    {"Authorization": f"Bearer {key}"},
)
tool_calls = r2["choices"][0]["message"].get("tool_calls") or []
if not tool_calls:
    sys.exit(f"Tool-call check failed: no tool_calls returned ({r2['choices'][0]['message']!r})")
fn = tool_calls[0]["function"]
args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
if fn["name"] != "lookup_ticket" or args.get("ticket_id") != ticket:
    sys.exit(f"Tool-call mismatch: expected lookup_ticket({ticket}), got {fn!r}")
print(f"[colab-op] PASS OpenAI tool call ({model}): lookup_ticket(ticket_id={ticket})")

# Check 4: Anthropic /v1/messages compatibility (for colabccc / Claude Code)
c = random.randint(200, 900)
d = random.randint(11, 99)
want2 = str(c * d)
r3 = post(
    "/v1/messages",
    {
        "model": model,
        "max_tokens": 2048,
        "temperature": 0,
        "messages": [{"role": "user", "content": f"Compute {c} * {d}. Reply with only the integer product."}],
    },
    {"x-api-key": key, "anthropic-version": "2023-06-01"},
)
blocks = [blk.get("text", "") for blk in r3.get("content", []) if blk.get("type") == "text"]
text3 = " ".join(blocks).strip()
digits3 = re.sub(r"[^0-9]", "", text3)
if want2 not in digits3:
    sys.exit(f"Anthropic /v1/messages check failed: expected {want2} for {c}*{d}, got {text3!r}")
print(f"[colab-op] PASS Anthropic /v1/messages ({model}): {c} * {d} = {want2}")
PY
}

cmd_down() {
  log "Closing multiplexed SSH master ($SSH_ALIAS)"
  ssh -O exit "$SSH_ALIAS" 2>/dev/null || true
  ssh -S "${HOME}/.ssh/cm-colab-${SESSION}" -O exit root@colab-runtime 2>/dev/null || true
  log "Stopping Colab session '$SESSION'"
  colab_cmd stop -s "$SESSION"
  local remaining
  remaining=$(colab_cmd sessions 2>&1 || true)
  printf '%s\n' "$remaining"
  if grep -Fq "[$SESSION]" <<<"$remaining"; then
    die "Session '$SESSION' still appears in 'colab sessions' after stop!"
  fi
  if grep -Fq '[?]' <<<"$remaining"; then
    warn "Unindexed orphan [?] Colab runtime(s) are still active and burning compute units!"
    warn "Stop each orphan by endpoint: colab stop -s <endpoint> (or colab stop --all)"
  fi
  log "Verified zero remaining '$SESSION' runtime."
}

case "${1:-}" in
  plan)               cmd_plan ;;
  check-account)      cmd_check_account ;;
  adopt)              cmd_adopt ;;
  print-ssh-config)   cmd_print_ssh_config ;;
  install-ssh-config) cmd_install_ssh_config ;;
  print-claude-hook)  cmd_print_claude_hook ;;
  install-skill)      shift; cmd_install_skill "${1:-all}" ;;
  up)                 cmd_up ;;
  code)               shift; [[ "${1:-}" == "--" ]] && shift; cmd_code "$@" ;;
  status)             cmd_status ;;
  smoke)              cmd_smoke ;;
  down)               cmd_down ;;
  -h|--help|help|"")
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    ;;
  *)
    usage_die "Unknown subcommand '$1' (expected: plan | check-account | adopt | print-ssh-config | install-ssh-config | print-claude-hook | install-skill | up | code | status | smoke | down)"
    ;;
esac
