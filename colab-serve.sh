#!/usr/bin/env bash
# Native Google Colab GPU launcher (H100/G4 TensorFold Zig + A100/L4/T4 ExLlamaV3)
# with zero nested dockerd required:
#   - cyber-frost-35b-fp8  : Blackfrost-AI/Cyber-Frost-35B-FP8 + Cyber-Frost-35B-DFlash2
#                            (MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark CYBER=1; ungated; H100 & G4)
#   - qwen4-35b-fp8        : Qwen/Qwen4-35B-A3B-FP8 + RadixArk/Qwen4-35B-A3B-Dflash2
#                            (MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark CYBER=0; ungated; H100 & G4)
#   - qwen4-th-fp8         : 9meo/Qwen4-35B-A3B-TH-FP8 (Thai lm_head repair) + RadixArk
#                            /Qwen4-35B-A3B-Dflash2 (CYBER=0 base + 1 swapped tensor; ungated; H100 & G4)
#   - cyber-frost-35b-exl3 : Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw} via
#                            ExLlamaV3 v1.7.0 prebuilt wheel + exl3_gateway.py (A100, L4, T4; ungated)
#   - qwen4-35b-exl3       : Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw} via
#                            ExLlamaV3 v1.7.0 prebuilt wheel + exl3_gateway.py (A100, L4, T4; ungated)
#   - qwen38-flash-next    : nvidia/Qwen3.8-Flash-Next-FP4-Local + ABLIT=1 overlay
#                            (MiaAI-Lab/Qwen3.8-Flash-Next-RTX-PRO-6000-TernsorFold; G4 only)
#
# Persists the compiled /opt/tensorfold bundle (-Dcpu=x86_64_v3), prebuilt ExLlamaV3
# wheel cache, pinned recipe mirrors, uv cache, CUDA JIT cache, Qwen4 tokenizer-compat
# files, and ~190 MB gated ABLIT sidecar on Google Drive while keeping HF_CACHE on
# local NVMe (/content/colab-cyber) for POSIX symlinks and live SSD n-gram/PLE pread().
#
# Usage:
#   colab-serve.sh [serve|prepare|dry-run] [-- extra engine serve args...]
#
# Environment overrides (or $DRIVE_ROOT/local.env with mode 0600):
#   MODEL_PROFILE            qwen38-flash-next | cyber-frost-35b-fp8 | qwen4-35b-fp8 |
#                            qwen4-th-fp8 | cyber-frost-35b-exl3 | qwen4-35b-exl3 | auto
#                            (aliases: qwen38, flash-next, cyber, cyber-frost, qwen4,
#                             qwen4-th, th, thai, cyber-exl3, qwen4-exl3)
#   CYBER=0|1                Shorthand for Cyber-Frost (FP8 on H100/G4; EXL3 on A100/L4/T4)
#   ABLIT=1|0                qwen38-flash-next only: 1 (default, gated Keys overlay) or 0
#   DFLASH=1|0               qwen4 FP8 profiles: 1 (default, DFlash2 drafter) or 0 (built-in MTP)
#   EXL3_CACHE_QUANT=4       EXL3 integer KV cache bits (e.g. 4, 8, or 8,4; never "fp8")
#   EXL3_DRAFT=mtp           EXL3 speculative drafting mode: mtp (default) | none | <dir>
#   EXL3_GRID_GB             EXL3 VRAM budget in GB (auto-sized from free VRAM minus 1.5 GiB)
#   HOST=127.0.0.1           Loopback-only default for SSH LocalForward tunnel
#   PORT=8000                LocalForward port
#   TENSORFOLD_API_KEY       Bearer / x-api-key secret (env-only, never in argv)
#   HF_TOKEN                 Hugging Face read token (required on first ABLIT=1 run; optional for Qwen4/Cyber-Frost)
#   PARALLEL                 Concurrent streams (FP8 qwen4: 8 on H100, 12 on G4; qwen38: 3->2 on G4)
#   CONTEXT                  Context window (FP8 qwen4: 524288..1048576; EXL3: 524288/262144/131072/65536; qwen38: 262144)
#   YARN=0|1                 qwen38 only: static YaRN x4 1M-token single-stream mode
#   KV_DTYPE=fp8|bf16        TensorFold profiles only: default fp8
#   KV_PAGES=256             qwen4 FP8 only: paged KV pool page size in tokens
#   THINKING=1|0             Default 1
#   DRAFTS=1|0               Default 1
#   VISION=1|0               Default 1
#   WITH_VIDEO=1|0           Default 1 on qwen38, 0 on qwen4/exl3 (static FFmpeg 9.0.2 + libtfvideo.so)
#   LOOP_PASSES=2|3          qwen4 FP8 opt-in Looped-Qwen4-35B-A3B recurrent depth
#   ZIG_CPU=x86_64_v3        Portable x86_64 target across Colab host CPUs
#   CUDA_SM                  SASS target (auto -> 90 on H100 / 120 on G4 for qwen4; 120 for qwen38)
#   DRIVE_ROOT               Persistent Drive cache dir (/content/drive/MyDrive/colab-cyber)
#   WORK_ROOT                Local NVMe working dir (/content/colab-cyber)
#   HF_CACHE                 Local NVMe HF cache ($WORK_ROOT/hf-cache; Drive FUSE refused)
#   CACHE_WEIGHTS_ON_DRIVE   0 (default) or 1 to mirror weight snapshots to $DRIVE_ROOT/hf-mirror
#   DRY_RUN=1                Validate and print resolved launch command without changing state

set -euo pipefail

export PATH="/usr/local/cuda/bin:/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

restore_loggers() {
  log()  { printf '[colab-serve] %s\n' "$*"; }
  warn() { printf '[colab-serve] WARN: %s\n' "$*" >&2; }
  die()  { printf '[colab-serve] ERROR: %s\n' "$*" >&2; exit 1; }
}
restore_loggers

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

sha256_tool() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

verify_sha256() {
  local expected=$1
  local target=$2
  local actual
  actual=$(sha256_tool "$target" | awk '{print $1}')
  [[ "$actual" == "$expected" ]] || die "SHA-256 mismatch for $target (expected $expected, got $actual)"
}

drive_mounted() {
  local base
  base=$(dirname "$DRIVE_ROOT")
  [[ -d /content/drive/MyDrive ]] || [[ "${DRIVE_ALLOW_LOCAL:-0}" == 1 && -d "$base" ]]
}

load_local_env() {
  local env_file="$DRIVE_ROOT/local.env"
  [[ -f "$env_file" ]] || return 0
  local mode owner me
  mode=$(file_mode_octal "$env_file")
  owner=$(file_uid "$env_file")
  me=$(id -u)
  if [[ "$owner" != "$me" ]] || [[ "$mode" != "600" && "$mode" != "400" ]]; then
    die "$env_file must be owned by uid $me with mode 0600 (got uid $owner mode $mode)"
  fi
  local line key val
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key=${BASH_REMATCH[2]}
    val=${BASH_REMATCH[3]}
    if [[ "$val" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$val" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      val=${BASH_REMATCH[1]}
    else
      val=${val%%#*}
      val=${val%"${val##*[![:space:]]}"}
    fi
    [[ -n "${!key+set}" ]] || export "$key=$val"
  done < "$env_file"
}

check_not_drive_fuse() {
  local candidate=$1
  local resolved
  resolved=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$candidate" 2>/dev/null || printf '%s' "$candidate")
  local p
  for p in "$candidate" "$resolved"; do
    case "$p" in
      /content/drive|/content/drive/*|/gdrive|/gdrive/*)
        die "HF_CACHE ($candidate) must live on local POSIX NVMe (e.g. $WORK_ROOT/hf-cache), not Google Drive FUSE: ablit_view.py requires relative POSIX symlinks (Drive FUSE returns EOPNOTSUPP) and TensorFold pread()s the multi-GiB n-gram/PLE table live during decode"
        ;;
    esac
  done
}

detect_compute_cap() {
  if [[ -n "${COMPUTE_CAP_OVERRIDE:-}" ]]; then
    printf '%s\n' "$COMPUTE_CAP_OVERRIDE"
    return 0
  fi
  if [[ "${SKIP_HW_CHECK:-0}" != 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]'
  fi
}

compute_cap_to_sm() {
  local raw=$1
  raw=$(printf '%s' "$raw" | tr -d '[:space:]')
  if [[ "$raw" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    printf '%d\n' $(( 10#${BASH_REMATCH[1]} * 10 + 10#${BASH_REMATCH[2]} ))
  elif [[ "$raw" =~ ^[0-9]+$ ]]; then
    printf '%d\n' "$(( 10#$raw ))"
  else
    printf '\n'
  fi
}

query_gpu_free_mib() {
  if [[ -n "${FREE_MIB_OVERRIDE:-}" ]]; then
    printf '%s\n' "$FREE_MIB_OVERRIDE"
    return 0
  fi
  if [[ "${SKIP_HW_CHECK:-0}" != 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]'
  fi
}

resolve_hf_token() {
  if [[ -n "${HF_TOKEN:-}" ]]; then
    return 0
  fi
  local drive_tok="$DRIVE_ROOT/.hf_token"
  if [[ -f "$drive_tok" ]]; then
    local mode owner me
    mode=$(file_mode_octal "$drive_tok")
    owner=$(file_uid "$drive_tok")
    me=$(id -u)
    if [[ "$owner" != "$me" ]] || [[ "$mode" != "600" && "$mode" != "400" ]]; then
      die "$drive_tok must be owned by uid $me with mode 0600 (got uid $owner mode $mode); run chmod 600 $drive_tok"
    fi
    HF_TOKEN=$(tr -d '\r\n' < "$drive_tok")
    [[ -n "$HF_TOKEN" ]] && export HF_TOKEN
    return 0
  fi
  local home_tok="${HOME}/.cache/huggingface/token"
  if [[ -f "$home_tok" ]]; then
    HF_TOKEN=$(tr -d '\r\n' < "$home_tok")
    [[ -n "$HF_TOKEN" ]] && export HF_TOKEN
  fi
  return 0
}

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

MODE=serve
if [[ $# -gt 0 ]]; then
  case "$1" in
    serve|prepare|dry-run)
      MODE=$1
      shift
      ;;
    -h|--help|help)
      usage
      exit 0
      ;;
    --)
      shift
      ;;
  esac
fi
if [[ "${1:-}" == "--" ]]; then
  shift
fi
EXTRA_ARGS=("$@")
[[ "${DRY_RUN:-0}" == 1 ]] && MODE=dry-run

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/colab-cyber}"
WORK_ROOT="${WORK_ROOT:-/content/colab-cyber}"

load_local_env
resolve_hf_token

PARALLEL_EXPLICIT=0
[[ -n "${PARALLEL+set}" ]] && PARALLEL_EXPLICIT=1
PROMPT_CACHE_EXPLICIT=0
[[ -n "${PROMPT_CACHE_GIB+set}" ]] && PROMPT_CACHE_EXPLICIT=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

DETECTED_CAP=$(detect_compute_cap || true)
DETECTED_SM=""
[[ -n "$DETECTED_CAP" ]] && DETECTED_SM=$(compute_cap_to_sm "$DETECTED_CAP")
DETECTED_FREE_MIB=$(query_gpu_free_mib || true)

gpu_needs_exl3() {
  if [[ -n "$DETECTED_SM" ]] && (( DETECTED_SM < 89 )); then
    return 0
  fi
  if [[ -n "$DETECTED_FREE_MIB" ]] && (( DETECTED_FREE_MIB < 50000 )); then
    return 0
  fi
  return 1
}

MODEL_PROFILE_RAW="${MODEL_PROFILE:-}"
CYBER_RAW="${CYBER:-}"
COLAB_AUTO_FALLBACK_CYBER="${COLAB_AUTO_FALLBACK_CYBER:-1}"

if [[ -z "$MODEL_PROFILE_RAW" ]]; then
  if [[ "$CYBER_RAW" == "1" ]]; then
    if gpu_needs_exl3; then
      MODEL_PROFILE="cyber-frost-35b-exl3"
    else
      MODEL_PROFILE="cyber-frost-35b-fp8"
    fi
  elif gpu_needs_exl3; then
    MODEL_PROFILE="cyber-frost-35b-exl3"
  elif [[ -n "$DETECTED_SM" ]] && (( DETECTED_SM < 120 )); then
    MODEL_PROFILE="cyber-frost-35b-fp8"
  else
    MODEL_PROFILE="qwen38-flash-next"
  fi
elif [[ "$MODEL_PROFILE_RAW" == "auto" ]]; then
  if [[ "$CYBER_RAW" == "1" ]]; then
    if gpu_needs_exl3; then
      MODEL_PROFILE="cyber-frost-35b-exl3"
    else
      MODEL_PROFILE="cyber-frost-35b-fp8"
    fi
  elif gpu_needs_exl3; then
    MODEL_PROFILE="cyber-frost-35b-exl3"
  elif [[ -n "$DETECTED_SM" ]] && (( DETECTED_SM < 120 )); then
    MODEL_PROFILE="cyber-frost-35b-fp8"
  elif [[ "${ABLIT:-1}" == "1" ]] && [[ -z "${HF_TOKEN:-}" ]] && \
       [[ ! -s "$DRIVE_ROOT/ablit/c44f5b92ee3d307b82aab1c55f4cc4ae1d440344/house-qsa-oproj-mxfp8-L3-47.safetensors" ]] && \
       [[ "$COLAB_AUTO_FALLBACK_CYBER" == "1" ]]; then
    warn "MODEL_PROFILE=auto with no HF_TOKEN or cached ABLIT sidecar; selecting ungated cyber-frost-35b-fp8"
    MODEL_PROFILE="cyber-frost-35b-fp8"
  else
    MODEL_PROFILE="qwen38-flash-next"
  fi
else
  case "$MODEL_PROFILE_RAW" in
    qwen38-flash-next|qwen38|flash-next)
      MODEL_PROFILE="qwen38-flash-next"
      ;;
    cyber-frost-35b-fp8)
      MODEL_PROFILE="cyber-frost-35b-fp8"
      ;;
    qwen4-35b-fp8|qwen4-fp8)
      MODEL_PROFILE="qwen4-35b-fp8"
      ;;
    qwen4-th-fp8|qwen4-th|th|thai)
      MODEL_PROFILE="qwen4-th-fp8"
      ;;
    cyber-frost-35b-exl3|cyber-exl3)
      MODEL_PROFILE="cyber-frost-35b-exl3"
      ;;
    qwen4-35b-exl3|qwen4-exl3)
      MODEL_PROFILE="qwen4-35b-exl3"
      ;;
    cyber-frost|cyber)
      if gpu_needs_exl3; then
        MODEL_PROFILE="cyber-frost-35b-exl3"
      else
        MODEL_PROFILE="cyber-frost-35b-fp8"
      fi
      ;;
    qwen4)
      if gpu_needs_exl3; then
        MODEL_PROFILE="qwen4-35b-exl3"
      else
        MODEL_PROFILE="qwen4-35b-fp8"
      fi
      ;;
    *)
      die "Unknown MODEL_PROFILE='$MODEL_PROFILE_RAW' (expected: qwen38-flash-next | cyber-frost-35b-fp8 | qwen4-35b-fp8 | qwen4-th-fp8 | cyber-frost-35b-exl3 | qwen4-35b-exl3 | auto)"
      ;;
  esac
fi

TH=0
case "$MODEL_PROFILE" in
  qwen38-flash-next)
    RECIPE_FAMILY="qwen38"
    CYBER=0
    ;;
  cyber-frost-35b-fp8)
    RECIPE_FAMILY="qwen4"
    CYBER=1
    ;;
  qwen4-35b-fp8)
    RECIPE_FAMILY="qwen4"
    CYBER=0
    ;;
  qwen4-th-fp8)
    RECIPE_FAMILY="qwen4"
    CYBER=0
    TH=1
    ;;
  cyber-frost-35b-exl3)
    RECIPE_FAMILY="exl3"
    CYBER=1
    ;;
  qwen4-35b-exl3)
    RECIPE_FAMILY="exl3"
    CYBER=0
    ;;
esac

if [[ -n "$DETECTED_SM" ]]; then
  if [[ "$RECIPE_FAMILY" == "qwen38" ]] && (( DETECTED_SM < 120 )); then
    die "MODEL_PROFILE=qwen38-flash-next requires Blackwell sm_120+ (G4, compute capability >= 12.0; got ${DETECTED_CAP}). On H100 (sm_90), use MODEL_PROFILE=cyber-frost-35b-fp8; on A100/L4/T4, use MODEL_PROFILE=cyber-frost-35b-exl3 (or CYBER=1)."
  fi
  if [[ "$RECIPE_FAMILY" == "qwen4" ]] && (( DETECTED_SM < 89 )); then
    die "MODEL_PROFILE=$MODEL_PROFILE requires FP8 tensor cores (compute capability >= 8.9, e.g. H100 sm_90 or G4 sm_120; got ${DETECTED_CAP}). A100 (sm_80) and T4 (sm_75) lack hardware FP8; use MODEL_PROFILE=cyber-frost-35b-exl3 or qwen4-35b-exl3."
  fi
  if [[ "$RECIPE_FAMILY" == "exl3" ]] && (( DETECTED_SM < 75 )); then
    die "MODEL_PROFILE=$MODEL_PROFILE requires Turing sm_75+ (T4, L4, A100, H100, or G4; got ${DETECTED_CAP})."
  fi
fi

PREFIX_DIR="${PREFIX_DIR:-/opt/tensorfold}"
HF_CACHE="${HF_CACHE:-$WORK_ROOT/hf-cache}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
ZIG_CPU="${ZIG_CPU:-x86_64_v3}"
CACHE_WEIGHTS_ON_DRIVE="${CACHE_WEIGHTS_ON_DRIVE:-0}"
TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY:-${VLLM_API_KEY:-}}"
QWEN4_MODEL_REVISION="${QWEN4_MODEL_REVISION:-4d35041fcd017a5608bd83bb65388757919d029c}"

if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
  RECIPE_URL="${RECIPE_URL:-https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-RTX-PRO-6000-TernsorFold.git}"
  RECIPE_SHA="${RECIPE_SHA:-57d815c2c2415fcc4f3cc5470e23746199c0abc1}"
  RECIPE_DIR="${RECIPE_DIR:-$WORK_ROOT/recipe}"
  DRIVE_RECIPE_DIR="$DRIVE_ROOT/recipe"
  ABLIT="${ABLIT:-1}"
  CUDA_SM="${CUDA_SM:-120}"
  [[ "$CUDA_SM" == "auto" ]] && CUDA_SM="${DETECTED_SM:-120}"
  WITH_VIDEO="${WITH_VIDEO:-1}"
elif [[ "$RECIPE_FAMILY" == "qwen4" ]]; then
  RECIPE_URL="${RECIPE_URL:-https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark.git}"
  RECIPE_SHA="${RECIPE_SHA:-9d5ad0d9143afea23876a37e557eddc2b4670fc4}"
  RECIPE_DIR="${RECIPE_DIR:-$WORK_ROOT/recipes/qwen4}"
  DRIVE_RECIPE_DIR="$DRIVE_ROOT/recipes/qwen4"
  ABLIT="${ABLIT:-0}"
  if [[ -z "${CUDA_SM:-}" || "${CUDA_SM:-}" == "auto" ]]; then
    CUDA_SM="${DETECTED_SM:-90}"
  fi
  WITH_VIDEO="${WITH_VIDEO:-0}"
  CYBER_MODEL_REVISION="${CYBER_MODEL_REVISION:-dd99f578ab0e88d2e55eed13ee297dd5662b9953}"
  QWEN4_DFLASH_REVISION="${QWEN4_DFLASH_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
  # Thai FP8 (qwen4-th-fp8): Qwen/Qwen4-35B-A3B-FP8 with a repaired lm_head that
  # stops foreign-script tokens leaking into Thai answers; shares the base
  # RadixArk DFlash2 drafter (only lm_head differs from the stock base).
  TH_MODEL_ID="${TH_MODEL_ID:-9meo/Qwen4-35B-A3B-TH-FP8}"
  TH_MODEL_REVISION="${TH_MODEL_REVISION:-d733c54f3393eb6d22518c79962630e02f46d8bf}"
  CYBER_DFLASH_REVISION="${CYBER_DFLASH_REVISION:-25e32e51fafed76458fcd12c9581183178f2f0f5}"
  ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
  ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
  LIBJPEG_TURBO_VERSION="${LIBJPEG_TURBO_VERSION:-3.1.4.1}"
  LIBJPEG_TURBO_SHA256="${LIBJPEG_TURBO_SHA256:-ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022}"
  LIBWEBP_VERSION="${LIBWEBP_VERSION:-1.6.0}"
  LIBWEBP_SHA256="${LIBWEBP_SHA256:-e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564}"
  XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar.git}"
  XGRAMMAR_TAG="${XGRAMMAR_TAG:-v0.2.8}"
  XGRAMMAR_SHA="${XGRAMMAR_SHA:-97787376faee5ed8466cfad57c99855e4ce2f6aa}"
else
  # exl3 family: ExLlamaV3 v1.7.0 prebuilt wheel + MiaAI serve_openai.py wrapped by exl3_gateway.py
  EXL3_KIT_URL="${EXL3_KIT_URL:-https://github.com/MiaAI-Lab/Qwen3.8-27B-16gb-NVIDIA-GPUs-one-click-install.git}"
  EXL3_KIT_SHA="${EXL3_KIT_SHA:-bbb11db4b7ff688a62841c68e0892fa099bc3362}"
  RECIPE_URL="$EXL3_KIT_URL"
  RECIPE_SHA="$EXL3_KIT_SHA"
  EXL3_KIT_DIR="${EXL3_KIT_DIR:-$WORK_ROOT/recipes/exl3-kit}"
  DRIVE_EXL3_KIT_DIR="$DRIVE_ROOT/recipes/exl3-kit"
  EXLLAMAV3_VERSION="${EXLLAMAV3_VERSION:-1.7.0}"
  EXL3_CACHE_QUANT="${EXL3_CACHE_QUANT:-4}"
  EXL3_DRAFT="${EXL3_DRAFT:-mtp}"
  GATEWAY_SCRIPT="${GATEWAY_SCRIPT:-$SCRIPT_DIR/exl3_gateway.py}"
  EXL3_PYTHON="${EXL3_PYTHON:-$WORK_ROOT/exl3-venv/bin/python}"
  ABLIT="${ABLIT:-0}"
  VISION="${VISION:-1}"
  WITH_VIDEO="${WITH_VIDEO:-0}"
  if [[ -z "${CUDA_SM:-}" || "${CUDA_SM:-}" == "auto" ]]; then
    CUDA_SM="${DETECTED_SM:-80}"
  fi
fi

export HF_CACHE ABLIT CYBER HOST PORT ZIG_CPU CUDA_SM TENSORFOLD_API_KEY

[[ "$ABLIT" =~ ^[01]$ ]] || die "ABLIT must be 0 or 1, not $ABLIT"
[[ "$CYBER" =~ ^[01]$ ]] || die "CYBER must be 0 or 1, not $CYBER"
[[ "$WITH_VIDEO" =~ ^[01]$ ]] || die "WITH_VIDEO must be 0 or 1, not $WITH_VIDEO"
[[ "$PORT" =~ ^[1-9][0-9]*$ && "$PORT" -le 65535 ]] || die "PORT must be 1..65535, not $PORT"

check_not_drive_fuse "$HF_CACHE"

ensure_recipe() {
  if [[ "${SKIP_RECIPE_GIT:-0}" == 1 ]]; then
    [[ -f "$RECIPE_DIR/scripts/config.sh" ]] || die "SKIP_RECIPE_GIT=1 but $RECIPE_DIR/scripts/config.sh is missing"
    return 0
  fi
  mkdir -p "$(dirname "$RECIPE_DIR")"
  if [[ ! -d "$RECIPE_DIR/.git" ]]; then
    if [[ -d "$DRIVE_RECIPE_DIR/.git" ]]; then
      log "Restoring pinned $RECIPE_FAMILY recipe from Drive cache ($DRIVE_RECIPE_DIR)"
      cp -a "$DRIVE_RECIPE_DIR" "$RECIPE_DIR"
    else
      log "Fetching pinned $RECIPE_FAMILY recipe $RECIPE_URL @ ${RECIPE_SHA:0:12}"
      git init -q "$RECIPE_DIR"
      git -C "$RECIPE_DIR" remote add origin "$RECIPE_URL"
    fi
  fi
  local cur_sha
  cur_sha=$(git -C "$RECIPE_DIR" rev-parse HEAD 2>/dev/null || true)
  if [[ "$cur_sha" != "$RECIPE_SHA" ]]; then
    git -C "$RECIPE_DIR" fetch -q --depth 1 origin "$RECIPE_SHA"
    git -C "$RECIPE_DIR" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
  fi
  [[ "$(git -C "$RECIPE_DIR" rev-parse HEAD)" == "$RECIPE_SHA" ]] || die "Recipe HEAD mismatch (expected $RECIPE_SHA)"
  if drive_mounted; then
    local drive_sha=""
    [[ -d "$DRIVE_RECIPE_DIR/.git" ]] && drive_sha=$(git -C "$DRIVE_RECIPE_DIR" rev-parse HEAD 2>/dev/null || true)
    if [[ "$drive_sha" != "$RECIPE_SHA" ]]; then
      mkdir -p "$(dirname "$DRIVE_RECIPE_DIR")"
      rm -rf "${DRIVE_RECIPE_DIR}.tmp"
      cp -a "$RECIPE_DIR" "${DRIVE_RECIPE_DIR}.tmp"
      rm -rf "$DRIVE_RECIPE_DIR"
      mv "${DRIVE_RECIPE_DIR}.tmp" "$DRIVE_RECIPE_DIR"
    fi
  fi
}

if [[ "$RECIPE_FAMILY" != "exl3" ]]; then
  ensure_recipe

  # Source upstream scripts/config.sh from inside RECIPE_DIR so all pinned
  # revisions, checksums, and tuning defaults stay authoritative with zero drift.
  ( cd "$RECIPE_DIR" && test -f scripts/config.sh ) || die "missing $RECIPE_DIR/scripts/config.sh"
  _ORIG_PWD=$PWD
  cd "$RECIPE_DIR"
  # shellcheck disable=SC1091
  source ./scripts/config.sh
  cd "$_ORIG_PWD"
  unset _ORIG_PWD

  # Restore our logger prefix (upstream config.sh defines its own log/warn/die).
  restore_loggers
fi

# Host RAM sizing for pinned prompt cache (TensorFold recipes).
avail_gib=0
if [[ -n "${MEM_AVAIL_GIB_OVERRIDE:-}" ]]; then
  avail_gib=$MEM_AVAIL_GIB_OVERRIDE
elif [[ -r /proc/meminfo ]]; then
  avail_gib=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
fi
if (( PROMPT_CACHE_EXPLICIT == 0 && avail_gib > 0 )) && [[ -n "${PROMPT_CACHE_GIB:-}" ]] && (( PROMPT_CACHE_GIB > avail_gib / 2 )); then
  new_cache=$(( avail_gib / 3 ))
  warn "Host MemAvailable is ${avail_gib} GiB; capping PROMPT_CACHE_GIB from ${PROMPT_CACHE_GIB} to ${new_cache} GiB"
  PROMPT_CACHE_GIB=$new_cache
fi

free_mib=""
if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
  if [[ -n "${FREE_MIB_OVERRIDE:-}" ]]; then
    free_mib=$FREE_MIB_OVERRIDE
  elif [[ "${SKIP_HW_CHECK:-0}" != 1 ]]; then
    free_mib=$(gpu_free_mib || true)
  fi
else
  free_mib="$DETECTED_FREE_MIB"
fi

ENGINE_BIN="$PREFIX_DIR/native/bin/tensorfold-native"
SERVE_ARGS=()
DFLASH_PATH=""

if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
  CACHED_SIDECAR="$DRIVE_ROOT/ablit/$ABLIT_REVISION/$(basename "$ABLIT_SIDECAR")"
  LOCAL_SIDECAR="$(ablit_cache_dir)/snapshots/$ABLIT_REVISION/$ABLIT_SIDECAR"

  if [[ "$ABLIT" == 1 ]] && [[ ! -s "$CACHED_SIDECAR" ]] && [[ ! -s "$LOCAL_SIDECAR" ]] && [[ -z "${HF_TOKEN:-}" ]]; then
    die "ABLIT=1 requires gated overlay $ABLIT_ID @ ${ABLIT_REVISION:0:12}. Accept its Responsible Use Agreement at https://huggingface.co/$ABLIT_ID and export HF_TOKEN (or store it in $DRIVE_ROOT/.hf_token with chmod 600, or run ABLIT=0 for stock NVIDIA FP4-Local, or MODEL_PROFILE=cyber-frost-35b-fp8 for ungated Cyber-Frost-35B-FP8)"
  fi

  # GPU VRAM sizing & Colab G4 auto-stepdown (3 -> 2 streams if 91,870..96,844 MiB free).
  if [[ -n "$free_mib" ]]; then
    need_mib=${GPU_NEED_MIB:-$(gpu_need_mib "$CONTEXT" "$PARALLEL")}
    if (( PARALLEL_EXPLICIT == 0 && YARN == 0 && PARALLEL == 3 && free_mib < need_mib )); then
      need2=$(gpu_need_mib "$CONTEXT" 2)
      if (( free_mib >= need2 )); then
        warn "GPU ${GPU:-0} has ${free_mib} MiB free (< ${need_mib} MiB for PARALLEL=3); auto-stepping down to PARALLEL=2 (needs ~${need2} MiB)"
        PARALLEL=2
        need_mib=$need2
      fi
    fi
    if (( free_mib < need_mib )); then
      msg="GPU ${GPU:-0} has ${free_mib} MiB free; PARALLEL=$PARALLEL at CONTEXT=$CONTEXT needs ~${need_mib} MiB"
      if [[ "${MEM_CHECK:-1}" == 0 ]]; then
        warn "$msg (continuing because MEM_CHECK=0)"
      else
        die "$msg (lower PARALLEL/CONTEXT or set MEM_CHECK=0 to override)"
      fi
    fi
  fi

  SERVE_ARGS=(
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
  )
  if [[ "$THINKING" == 1 ]]; then
    SERVE_ARGS+=(--thinking)
  else
    SERVE_ARGS+=(--no-thinking)
  fi
  [[ "$DRAFTS" == 1 ]] || SERVE_ARGS+=(--no-drafts)
  SERVE_ARGS+=(--kv-cache "$KV_DTYPE" --prompt-cache-gib "$PROMPT_CACHE_GIB")
  if [[ "$VISION" == 1 ]]; then
    SERVE_ARGS+=(
      --vision
      --vision-max-images "$TENSORFOLD_MAX_IMAGES"
      --vision-max-videos "$MAX_VIDEOS"
      --vision-image-tokens "$TENSORFOLD_IMAGE_TOKENS"
      --vision-video-tokens "$TENSORFOLD_VIDEO_TOKENS"
    )
    [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  fi
  MODEL_PATH="$HF_CACHE/$(model_sub)"
elif [[ "$RECIPE_FAMILY" == "qwen4" ]]; then
  # qwen4 family: Cyber-Frost-35B-FP8 (CYBER=1), Qwen/Qwen4-35B-A3B-FP8 (CYBER=0),
  # or 9meo/Qwen4-35B-A3B-TH-FP8 Thai lm_head repair (TH=1, CYBER=0).
  if [[ "$CYBER" == 1 ]]; then
    MODEL_REVISION="${MODEL_REVISION:-$CYBER_MODEL_REVISION}"
    DFLASH_REVISION="${DFLASH_REVISION:-$CYBER_DFLASH_REVISION}"
  elif [[ "$TH" == 1 ]]; then
    # Override the stock MODEL_ID/SERVED_NAME set by the upstream recipe config.sh.
    MODEL_ID="$TH_MODEL_ID"
    SERVED_NAME="Qwen4-35B-TH-FP8"
    MODEL_REVISION="${MODEL_REVISION:-$TH_MODEL_REVISION}"
    DFLASH_REVISION="${DFLASH_REVISION:-$QWEN4_DFLASH_REVISION}"
  else
    MODEL_REVISION="${MODEL_REVISION:-$QWEN4_MODEL_REVISION}"
    DFLASH_REVISION="${DFLASH_REVISION:-$QWEN4_DFLASH_REVISION}"
  fi

  # Upstream PARALLEL=16 targets 128 GB DGX Spark; scale defaults for 80 GB H100 / 96 GB G4.
  if (( PARALLEL_EXPLICIT == 0 )); then
    if [[ -n "$free_mib" ]]; then
      if (( free_mib < 88000 )); then
        PARALLEL=8
      elif (( free_mib < 110000 )); then
        PARALLEL=12
      fi
    elif [[ "$CUDA_SM" == "90" ]]; then
      PARALLEL=8
    elif [[ "$CUDA_SM" == "120" ]]; then
      PARALLEL=12
    fi
  fi

  # DFlash2 external drafter is single-GPU only and incompatible with TF_FLASHNEXT_DECODE_GRAPH=1.
  if [[ "${DFLASH:-1}" == "1" ]]; then
    DECODE_GRAPH=0
  fi

  if [[ -n "$free_mib" ]]; then
    kv_bytes_per_tok=15176
    [[ "$KV_DTYPE" == bf16 ]] && kv_bytes_per_tok=30352
    stream0_mib=$(( kv_bytes_per_tok * CONTEXT / 1048576 ))
    dflash_mib=0
    [[ "${DFLASH:-1}" == 1 ]] && dflash_mib=768
    reserve_mib=$(awk -v g="${MEMORY_RESERVE_GIB:-2}" 'BEGIN { printf "%d", g * 1024 }')
    extra_pool_mib=0
    (( PARALLEL > 1 )) && extra_pool_mib=2048
    need_mib=${GPU_NEED_MIB:-$(( 41984 + dflash_mib + reserve_mib + stream0_mib + extra_pool_mib ))}
    if (( free_mib < need_mib )); then
      msg="GPU has ${free_mib} MiB free; $MODEL_PROFILE at CONTEXT=$CONTEXT KV=$KV_DTYPE needs ~${need_mib} MiB (80 GB H100 or 96 GB G4 required)"
      if [[ "${MEM_CHECK:-1}" == 0 ]]; then
        warn "$msg (continuing because MEM_CHECK=0)"
      else
        die "$msg (lower CONTEXT or set MEM_CHECK=0 to override)"
      fi
    fi
  fi

  MODEL_PATH="$HF_CACHE/hub/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"
  if [[ "${DFLASH:-1}" == "1" ]]; then
    if [[ -n "${DFLASH_DIR:-}" ]]; then
      DFLASH_PATH="$DFLASH_DIR"
    elif [[ "$CYBER" == "1" ]]; then
      DFLASH_PATH="$MODEL_PATH/dflash2"
    else
      DFLASH_PATH="$HF_CACHE/hub/models--${DFLASH_MODEL//\//--}/snapshots/$DFLASH_REVISION"
    fi
  fi

  if [[ -n "${LOOP_PASSES:-}" ]]; then
    case "$LOOP_PASSES" in
      1|2|3) ;;
      *) die "Invalid LOOP_PASSES=$LOOP_PASSES (expected: 1, 2, or 3)" ;;
    esac
  fi

  # Export all TF_FLASHNEXT_* tuning knobs matching upstream MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/start.sh.
  export TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB"
  export TF_FLASHNEXT_KV_PAGES="$KV_PAGES"
  export TF_FLASHNEXT_KV_PAGES_ALL="$KV_PAGES_ALL"
  export TF_FLASHNEXT_CONFIDENCE="$MTP_CONFIDENCE"
  export TF_FLASHNEXT_DRAFTS="$MTP_DRAFTS"
  export TF_FLASHNEXT_DRAFTS_GREEDY="$MTP_DRAFTS_GREEDY"
  export TF_FLASHNEXT_GRAPH_TAIL="$GRAPH_TAIL"
  export TF_FLASHNEXT_DECODE_GRAPH="$DECODE_GRAPH"
  export TF_FLASHNEXT_WINDOW_GRAPH_PARITY="$WINDOW_GRAPH_PARITY"
  export TF_FLASHNEXT_GATHER_EARLY="$GATHER_EARLY"
  export TF_FLASHNEXT_PREFILL_MTP_LEAN="$PREFILL_MTP_LEAN"
  export TF_FLASHNEXT_GDN_CHAIN_TPR="$GDN_CHAIN_TPR"
  export TF_FLASHNEXT_WARM_AHEAD="$WARM_AHEAD"
  export TF_FLASHNEXT_FUSED_SPLIT="$FUSED_SPLIT"
  export TF_FLASHNEXT_ATTN_LANES="$ATTN_LANES"
  export TF_FLASHNEXT_DENSE_FP8="$DENSE_FP8"
  export TF_FLASHNEXT_HC_FP8="$HC_FP8"
  export TF_FLASHNEXT_HEAD_FP8="$HEAD_FP8"
  export TF_FLASHNEXT_POOLED_FP8="${POOLED_FP8:-1}"
  export TF_FLASHNEXT_MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
  export TF_QMMF_HALF_BN="$QMMF_HALF_BN"
  export TF_FLASHNEXT_CHUNK="$CHUNK"
  export TENSORFOLD_PREFILL_SHARE="$PREFILL_SHARE"
  [[ -n "${PREFILL_BUDGET:-}" ]] && export TENSORFOLD_PREFILL_BUDGET="$PREFILL_BUDGET"
  if [[ "${DFLASH:-1}" == "1" ]]; then
    export TF_FLASHNEXT_TAP="${DFLASH_TAP:-6}"
  fi
  if [[ "${LOOP_PASSES:-1}" != "1" ]] || [[ -n "${LOOP_DIR:-}" ]]; then
    export TF_FLASHNEXT_LOOP_DIR="${LOOP_DIR:-$HF_CACHE/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${LOOP_PASSES}}"
    [[ -n "${LOOP_PASSES:-}" ]] && export TF_FLASHNEXT_LOOP_PASSES="$LOOP_PASSES"
    [[ -n "${LOOP_CD_OMEGA:-}" ]] && export TF_FLASHNEXT_LOOP_CD_OMEGA="$LOOP_CD_OMEGA"
  fi

  SERVE_ARGS=(
    --context "$CONTEXT"
    --kv-cache "$KV_DTYPE"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --backend cuda
  )
  [[ -n "${PROMPT_CACHE_GIB:-}" ]] && SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
  if [[ "$THINKING" == 1 ]]; then
    SERVE_ARGS+=(--thinking)
  else
    SERVE_ARGS+=(--no-thinking)
  fi
  [[ "$DRAFTS" == 1 ]] || SERVE_ARGS+=(--no-drafts)
  if [[ "${VISION:-1}" == 1 ]]; then
    SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES")
  fi
  if [[ "${DFLASH:-1}" == 1 ]]; then
    SERVE_ARGS+=(--drafter "$DFLASH_PATH")
  fi
else
  # exl3 family: Mia-AiLab/Cyber-Frost-35B-EXL3-* or Qwen4-35B-A3B-EXL3-* on A100/L4/T4
  if [[ ! "$EXL3_CACHE_QUANT" =~ ^[0-9]+(,[0-9]+)?$ ]]; then
    die "EXL3_CACHE_QUANT must be integer bitrates (e.g. 4, 8, or 8,4), not '$EXL3_CACHE_QUANT' (ExLlamaV3 v1.7.0 parses -cq with int())"
  fi
  if [[ -n "$free_mib" ]] && (( free_mib < 14000 )); then
    msg="GPU has ${free_mib} MiB free; EXL3 2.0bpw minimum requires >= 14000 MiB (T4 16 GB+)"
    if [[ "${MEM_CHECK:-1}" == 0 ]]; then
      warn "$msg (continuing because MEM_CHECK=0)"
    else
      die "$msg (set MEM_CHECK=0 to override)"
    fi
  fi

  EXL3_TIER=""
  EXL3_MIN_DISK_GB=68
  default_exl3_ctx=262144
  if [[ -z "$free_mib" ]] || (( free_mib >= 32000 )); then
    EXL3_TIER="24GB"
    EXL3_MIN_DISK_GB=68
    if [[ -n "$free_mib" ]] && (( free_mib >= 70000 )); then
      default_exl3_ctx=524288
    else
      default_exl3_ctx=262144
    fi
    if [[ "$CYBER" == 1 ]]; then
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Cyber-Frost-35B-EXL3-24GB}"
      MODEL_REVISION="${MODEL_REVISION:-a6926b7e733dc832dd752a706078f3545ac72f99}"
    else
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB}"
      MODEL_REVISION="${MODEL_REVISION:-9db95bc0262e15e2eb0d1efe5330fbe5aebd86b1}"
    fi
  elif (( free_mib >= 20000 )); then
    EXL3_TIER="3.5bpw"
    EXL3_MIN_DISK_GB=65
    default_exl3_ctx=131072
    if [[ "$CYBER" == 1 ]]; then
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw}"
      MODEL_REVISION="${MODEL_REVISION:-297ce0b3b9ee94b34f59fe441c65da8cc33548f6}"
    else
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw}"
      MODEL_REVISION="${MODEL_REVISION:-df3d72290f7ea7bacfc71d673806552536b80e21}"
    fi
  else
    EXL3_TIER="2.0bpw"
    EXL3_MIN_DISK_GB=60
    default_exl3_ctx=65536
    if [[ "$CYBER" == 1 ]]; then
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw}"
      MODEL_REVISION="${MODEL_REVISION:-5aa672cf18dd901fdde529066e79654e71f5b2a2}"
    else
      MODEL_ID="${MODEL_ID:-Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw}"
      MODEL_REVISION="${MODEL_REVISION:-6d9443886679227410c938d8654bedc0a6cfd12c}"
    fi
  fi

  CONTEXT="${CONTEXT:-$default_exl3_ctx}"
  [[ "$CONTEXT" =~ ^[1-9][0-9]*$ ]] || die "CONTEXT must be a positive integer, not '$CONTEXT'"
  CONTEXT=$(( (CONTEXT / 256) * 256 ))
  (( CONTEXT >= 256 )) || die "CONTEXT must be >= 256 for ExLlamaV3 -cs, got $CONTEXT"

  if [[ -z "${EXL3_GRID_GB:-}" ]]; then
    if [[ -n "$free_mib" ]]; then
      EXL3_GRID_GB=$(awk -v m="$free_mib" 'BEGIN { g = m / 1024.0 - 1.5; if (g < 13.5) g = 13.5; printf "%.1f", g }')
    else
      EXL3_GRID_GB="36.0"
    fi
  fi

  if [[ "$CYBER" == 1 ]]; then
    SERVED_NAME="${SERVED_NAME:-Cyber-Frost-35B-EXL3}"
  else
    SERVED_NAME="${SERVED_NAME:-Qwen4-35B-EXL3}"
  fi
  PARALLEL="${PARALLEL:-1}"
  KV_DTYPE="q${EXL3_CACHE_QUANT}"
  MODEL_PATH="$HF_CACHE/hub/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"
  EXL3_VISION_FLAG="off"
  [[ "$VISION" == 1 ]] && EXL3_VISION_FLAG="auto"

  SERVE_ARGS=(
    --kit-dir "$EXL3_KIT_DIR"
    -m "$MODEL_PATH"
    --model_id "$SERVED_NAME"
    --host "$HOST"
    --port "$PORT"
    -dm "$EXL3_DRAFT"
    -gs "$EXL3_GRID_GB"
    -cs "$CONTEXT"
    -cq "$EXL3_CACHE_QUANT"
    --vision "$EXL3_VISION_FLAG"
    --ui off
  )
fi

if [[ "$MODE" == dry-run ]]; then
  printf 'MODEL_PROFILE=%s\n' "$MODEL_PROFILE"
  printf 'RECIPE_FAMILY=%s\n' "$RECIPE_FAMILY"
  printf 'RECIPE_SHA=%s\n' "$RECIPE_SHA"
  printf 'MODEL_ID=%s\n' "$MODEL_ID"
  printf 'MODEL_REVISION=%s\n' "$MODEL_REVISION"
  printf 'SERVED_NAME=%s\n' "$SERVED_NAME"
  if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
    printf 'ABLIT=%s\n' "$ABLIT"
    printf 'ABLIT_ID=%s\n' "$ABLIT_ID"
    printf 'ABLIT_REVISION=%s\n' "$ABLIT_REVISION"
  elif [[ "$RECIPE_FAMILY" == "qwen4" ]]; then
    printf 'CYBER=%s\n' "$CYBER"
    printf 'DFLASH=%s\n' "${DFLASH:-1}"
    printf 'DECODE_GRAPH=%s\n' "$DECODE_GRAPH"
    printf 'DFLASH_MODEL=%s\n' "${DFLASH_MODEL:-}"
    printf 'DFLASH_PATH=%s\n' "$DFLASH_PATH"
  else
    printf 'CYBER=%s\n' "$CYBER"
    printf 'EXL3_TIER=%s\n' "$EXL3_TIER"
    printf 'EXLLAMAV3_VERSION=%s\n' "$EXLLAMAV3_VERSION"
    printf 'EXL3_DRAFT=%s\n' "$EXL3_DRAFT"
    printf 'EXL3_CACHE_QUANT=%s\n' "$EXL3_CACHE_QUANT"
    printf 'EXL3_GRID_GB=%s\n' "$EXL3_GRID_GB"
    printf 'EXL3_KIT_DIR=%s\n' "$EXL3_KIT_DIR"
    printf 'GATEWAY_SCRIPT=%s\n' "$GATEWAY_SCRIPT"
  fi
  printf 'MODEL_PATH=%s\n' "$MODEL_PATH"
  printf 'HOST=%s\n' "$HOST"
  printf 'PORT=%s\n' "$PORT"
  printf 'PARALLEL=%s\n' "$PARALLEL"
  printf 'CONTEXT=%s\n' "$CONTEXT"
  printf 'KV_DTYPE=%s\n' "$KV_DTYPE"
  printf 'PROMPT_CACHE_GIB=%s\n' "${PROMPT_CACHE_GIB:-}"
  printf 'ZIG_CPU=%s\n' "$ZIG_CPU"
  printf 'CUDA_SM=%s\n' "$CUDA_SM"
  printf 'WITH_VIDEO=%s\n' "$WITH_VIDEO"
  printf 'DRIVE_ROOT=%s\n' "$DRIVE_ROOT"
  printf 'HF_CACHE=%s\n' "$HF_CACHE"
  printf 'HF_TOKEN=%s\n' "$([[ -n "${HF_TOKEN:-}" ]] && echo '<set>' || echo '<unset>')"
  printf 'TENSORFOLD_API_KEY=%s\n' "$([[ -n "${TENSORFOLD_API_KEY:-}" ]] && echo '<set>' || echo '<unset>')"
  if [[ "$RECIPE_FAMILY" == "exl3" ]]; then
    cmd=(
      "$EXL3_PYTHON" "$GATEWAY_SCRIPT"
      "${SERVE_ARGS[@]}"
    )
  else
    cmd=(
      "$ENGINE_BIN" serve "$MODEL_PATH"
      --name "$SERVED_NAME"
      --host "$HOST"
      --port "$PORT"
      "${SERVE_ARGS[@]}"
    )
  fi
  if (( ${#EXTRA_ARGS[@]} > 0 )); then
    cmd+=("${EXTRA_ARGS[@]}")
  fi
  printf '[dry-run] '
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

if [[ "$MODE" == serve && -z "${TENSORFOLD_API_KEY:-}" && "${ALLOW_UNAUTHENTICATED:-0}" != "1" ]]; then
  die "TENSORFOLD_API_KEY must be non-empty when starting server (or set ALLOW_UNAUTHENTICATED=1)"
fi

compute_engine_key() {
  local cuda_rel
  cuda_rel=$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -1 || echo "cuda-unknown")
  if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
    (
      cd "$RECIPE_DIR"
      cat patches/*.patch 2>/dev/null || true
      printf 'qwen38 %s %s zig-%s %s sm-%s cpu-%s video-%s jpeg-%s-%s webp-%s-%s grammar-%s-%s %s\n' \
        "$TF_REPO" "$TF_REF" "$ZIG_VERSION" "$ZIG_SHA256" "$CUDA_SM" "$ZIG_CPU" "$WITH_VIDEO" \
        "$LIBJPEG_TURBO_VERSION" "$LIBJPEG_TURBO_SHA256" \
        "$LIBWEBP_VERSION" "$LIBWEBP_SHA256" \
        "$TF_RELEASE_VERSION" "$TF_RELEASE_X86_64_SHA256" "$cuda_rel"
    ) | sha256_tool | cut -c1-12
  else
    printf 'qwen4 %s zig-%s %s sm-%s cpu-%s video-%s jpeg-%s-%s webp-%s-%s xgrammar-%s %s\n' \
      "$RECIPE_SHA" "$ZIG_VERSION" "$ZIG_SHA256" "$CUDA_SM" "$ZIG_CPU" "$WITH_VIDEO" \
      "$LIBJPEG_TURBO_VERSION" "$LIBJPEG_TURBO_SHA256" \
      "$LIBWEBP_VERSION" "$LIBWEBP_SHA256" \
      "$XGRAMMAR_SHA" "$cuda_rel" | sha256_tool | cut -c1-12
  fi
}

verify_engine_tree() {
  [[ -x "$PREFIX_DIR/native/bin/tensorfold-native" ]] || die "missing $PREFIX_DIR/native/bin/tensorfold-native"
  [[ -s "$PREFIX_DIR/native/lib/libtfgrammar.so" ]] || die "missing $PREFIX_DIR/native/lib/libtfgrammar.so"
  [[ -e "$PREFIX_DIR/lib/libturbojpeg.so.0" ]] || die "missing $PREFIX_DIR/lib/libturbojpeg.so.0"
  [[ -e "$PREFIX_DIR/lib/libwebpdecoder.so.3" ]] || die "missing $PREFIX_DIR/lib/libwebpdecoder.so.3"
  if [[ "$WITH_VIDEO" == 1 ]]; then
    [[ -s "$PREFIX_DIR/native/lib/libtfvideo.so" ]] || die "missing $PREFIX_DIR/native/lib/libtfvideo.so"
  fi
}

ensure_engine() {
  [[ "$(uname -m)" == x86_64 ]] || die "TensorFold Colab recipe requires x86_64 (got $(uname -m))"
  command -v nvcc >/dev/null 2>&1 || die "nvcc not found on PATH ($PATH); CUDA toolkit is required"

  local engine_key tarball sha_file
  engine_key=$(compute_engine_key)
  tarball="$DRIVE_ROOT/engine/tensorfold-${engine_key}.tar.zst"
  sha_file="${tarball}.sha256"

  if [[ -f "$PREFIX_DIR/.engine_key" ]] && [[ "$(cat "$PREFIX_DIR/.engine_key")" == "$engine_key" ]]; then
    verify_engine_tree
    log "Engine already installed at $PREFIX_DIR (key $engine_key)"
    return 0
  fi

  if drive_mounted && [[ -f "$tarball" && -f "$sha_file" ]]; then
    log "Restoring compiled TensorFold engine from Drive ($tarball)"
    local expected_sha
    expected_sha=$(awk '{print $1}' "$sha_file")
    verify_sha256 "$expected_sha" "$tarball"
    command -v zstd >/dev/null 2>&1 || {
      DEBIAN_FRONTEND=noninteractive apt-get update -qq
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends zstd
    }
    rm -rf "$PREFIX_DIR"
    mkdir -p "$PREFIX_DIR"
    tar --zstd -xf "$tarball" -C "$PREFIX_DIR"
    ln -sf "$PREFIX_DIR/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
    verify_engine_tree
    log "Restored TensorFold engine (key $engine_key) from Drive cache"
    return 0
  fi

  log "Building TensorFold Zig engine ($RECIPE_FAMILY, key $engine_key, sm_$CUDA_SM, cpu=$ZIG_CPU)"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    build-essential cmake ninja-build nasm autoconf automake libtool pkg-config \
    xz-utils zstd perl ca-certificates git curl

  local build_dir="$WORK_ROOT/build"
  rm -rf "$build_dir"
  mkdir -p "$build_dir" "$PREFIX_DIR/lib" "$PREFIX_DIR/native/lib" "$PREFIX_DIR/share/doc/tensorfold"

  # Ensure build scratch is always cleaned so local NVMe stays free for model weights.
  cleanup_build() { rm -rf -- "$build_dir"; }
  trap cleanup_build RETURN

  # 1. libjpeg-turbo
  log "Building libjpeg-turbo $LIBJPEG_TURBO_VERSION"
  curl -fsSL --retry 3 -o "$build_dir/jt.tar.gz" \
    "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz"
  verify_sha256 "$LIBJPEG_TURBO_SHA256" "$build_dir/jt.tar.gz"
  tar -xzf "$build_dir/jt.tar.gz" -C "$build_dir"
  cmake -S "$build_dir/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B "$build_dir/jt-build" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON \
    -DCMAKE_INSTALL_PREFIX="$build_dir/codecs/jpeg" -DCMAKE_INSTALL_LIBDIR=lib
  cmake --build "$build_dir/jt-build" -j"$(nproc)"
  cmake --install "$build_dir/jt-build"
  cp -a "$build_dir"/codecs/jpeg/lib/libturbojpeg.so* "$PREFIX_DIR/lib/"

  # 2. libwebp decoder
  log "Building libwebp $LIBWEBP_VERSION (decoder)"
  curl -fsSL --retry 3 -o "$build_dir/webp.tar.gz" \
    "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"
  verify_sha256 "$LIBWEBP_SHA256" "$build_dir/webp.tar.gz"
  tar -xzf "$build_dir/webp.tar.gz" -C "$build_dir"
  (
    cd "$build_dir/libwebp-${LIBWEBP_VERSION}"
    ./configure --prefix="$build_dir/codecs/webp" --enable-libwebpdecoder --disable-static \
      --disable-gl --disable-sdl --disable-png --disable-jpeg --disable-tiff --disable-gif --disable-wic
    make -j"$(nproc)"
    make install
  )
  cp -a "$build_dir"/codecs/webp/lib/libwebpdecoder.so* "$PREFIX_DIR/lib/"

  # 3. Zig 0.17.0 (x86_64-linux)
  log "Fetching Zig $ZIG_VERSION"
  curl -fsSL --retry 3 -o "$build_dir/zig.tar.xz" \
    "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz"
  verify_sha256 "$ZIG_SHA256" "$build_dir/zig.tar.xz"
  mkdir -p "$build_dir/zig"
  tar -xJf "$build_dir/zig.tar.xz" -C "$build_dir/zig" --strip-components=1

  local nvcc_path
  nvcc_path=$(command -v nvcc)

  if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
    # 4a. libtfgrammar.so from pinned TensorFold release archive
    log "Extracting libtfgrammar.so (TensorFold release v$TF_RELEASE_VERSION)"
    curl -fsSL --retry 3 -o "$build_dir/tf-rel.tar.gz" \
      "https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-x86_64.tar.gz"
    verify_sha256 "$TF_RELEASE_X86_64_SHA256" "$build_dir/tf-rel.tar.gz"
    mkdir -p "$build_dir/tfrel"
    tar -xzf "$build_dir/tf-rel.tar.gz" -C "$build_dir/tfrel" --strip-components=1 \
      "tensorfold-${TF_RELEASE_VERSION}-linux-x86_64/lib/libtfgrammar.so" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-x86_64/LICENSES/xgrammar-Apache-2.0.txt" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-x86_64/LICENSES/xgrammar-NOTICE.txt" \
      "tensorfold-${TF_RELEASE_VERSION}-linux-x86_64/LICENSES/dlpack-Apache-2.0.txt"
    cp -a "$build_dir/tfrel/lib/libtfgrammar.so" "$PREFIX_DIR/native/lib/libtfgrammar.so"
    cp -a "$build_dir/tfrel/LICENSES" "$PREFIX_DIR/share/doc/tensorfold/LICENSES-grammar"

    # 5a. TensorFold source at TF_REF + 25 patches
    log "Fetching TensorFold @ ${TF_REF:0:12} and applying recipe patches"
    git init -q "$build_dir/tensorfold"
    git -C "$build_dir/tensorfold" remote add origin "$TF_REPO"
    git -C "$build_dir/tensorfold" fetch -q --depth 1 origin "$TF_REF"
    git -C "$build_dir/tensorfold" checkout -q --detach FETCH_HEAD
    [[ "$(git -C "$build_dir/tensorfold" rev-parse HEAD)" == "$TF_REF" ]] || die "TensorFold HEAD mismatch"
    local patch_file
    for patch_file in "$RECIPE_DIR"/patches/*.patch; do
      [[ -e "$patch_file" ]] || continue
      git -C "$build_dir/tensorfold" apply --check "$patch_file"
      git -C "$build_dir/tensorfold" apply "$patch_file"
    done

    log "Compiling fatbins + tensorfold-native (sm_$CUDA_SM, cpu=$ZIG_CPU)"
    (
      cd "$build_dir/tensorfold"
      "$build_dir/zig/zig" build -Dnvcc="$nvcc_path" -Dsm="$CUDA_SM" -Dcpu="$ZIG_CPU" \
        -Doptimize=fast --prefix "$PREFIX_DIR" -j"$(nproc)" fatbins native
    )
  else
    # 4b. Copy vendored TensorFold tree from MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark
    [[ -d "$RECIPE_DIR/TensorFold" ]] || die "Missing vendored TensorFold directory in $RECIPE_DIR/TensorFold"
    cp -a "$RECIPE_DIR/TensorFold" "$build_dir/tensorfold"

    log "Compiling Qwen4 TensorFold native CUDA server (sm_$CUDA_SM, cpu=$ZIG_CPU)"
    (
      cd "$build_dir/tensorfold"
      "$build_dir/zig/zig" build -Dnvcc="$nvcc_path" -Dsm="$CUDA_SM" -Dcpu="$ZIG_CPU" \
        -Doptimize=fast --prefix "$PREFIX_DIR" -j"$(nproc)" native
    )

    # 5b. Build libtfgrammar.so from pinned xgrammar v0.2.8 (matching upstream Dockerfile.source)
    log "Building libtfgrammar.so from xgrammar $XGRAMMAR_TAG @ ${XGRAMMAR_SHA:0:12}"
    git clone -q --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules \
      "$XGRAMMAR_REPO" "$build_dir/xgrammar"
    [[ "$(git -C "$build_dir/xgrammar" rev-parse HEAD)" == "$XGRAMMAR_SHA" ]] || die "xgrammar HEAD mismatch (expected $XGRAMMAR_SHA)"
    (
      cd "$build_dir/tensorfold"
      "$build_dir/zig/zig" build grammar -Dxgrammar="$build_dir/xgrammar" -Dcpu="$ZIG_CPU" \
        -Doptimize=ReleaseFast --prefix "$PREFIX_DIR" -j"$(nproc)"
    )
    mkdir -p "$PREFIX_DIR/share/doc/tensorfold/LICENSES-grammar"
    for f in LICENSE NOTICE 3rdparty/dlpack/LICENSE; do
      [[ -e "$build_dir/xgrammar/$f" ]] && cp -a "$build_dir/xgrammar/$f" "$PREFIX_DIR/share/doc/tensorfold/LICENSES-grammar/$(basename "$f")-${f//\//_}"
    done
  fi

  # 6. Optional video library (static FFmpeg 9.0.2 + libtfvideo.so)
  if [[ "$WITH_VIDEO" == 1 ]]; then
    log "Building static FFmpeg 9.0.2 and libtfvideo.so"
    (
      cd "$build_dir/tensorfold"
      tools/zig/build_ffmpeg.sh "$build_dir/ffmpeg" "$build_dir/ffmpeg-src"
      "$build_dir/zig/zig" build video -Dffmpeg="$build_dir/ffmpeg" -Dnvcc="$nvcc_path" \
        -Dsm="$CUDA_SM" -Dcpu="$ZIG_CPU" --prefix "$PREFIX_DIR"
      mkdir -p "$PREFIX_DIR/share/doc/tensorfold/LICENSES-ffmpeg"
      cp -a "$build_dir/ffmpeg-src/ffmpeg-9.0.2/COPYING.LGPLv2.1" \
        "$build_dir/ffmpeg-src/ffmpeg-9.0.2/LICENSE.md" \
        "$PREFIX_DIR/share/doc/tensorfold/LICENSES-ffmpeg/"
    )
  fi

  local doc_item
  for doc_item in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do
    if [[ -e "$build_dir/tensorfold/$doc_item" ]]; then
      cp -a "$build_dir/tensorfold/$doc_item" "$PREFIX_DIR/share/doc/tensorfold/"
    fi
  done

  printf '%s\n' "$engine_key" > "$PREFIX_DIR/.engine_key"
  ln -sf "$PREFIX_DIR/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
  verify_engine_tree

  if drive_mounted; then
    log "Archiving compiled engine to Drive cache ($tarball)"
    mkdir -p "$(dirname "$tarball")"
    tar --zstd -cf "${tarball}.tmp" -C "$PREFIX_DIR" .
    sha256_tool "${tarball}.tmp" | awk -v name="$(basename "$tarball")" '{print $1 "  " name}' > "${sha_file}.tmp"
    mv "${tarball}.tmp" "$tarball"
    mv "${sha_file}.tmp" "$sha_file"
  fi
}

verify_checkpoint_qwen38() {
  local target_dir=$1
  python3 -I - "$target_dir" <<'PY'
import json
import os
import sys

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen4_exp":
    sys.exit(f"model_type is {cfg.get('model_type')!r}, not 'qwen4_exp'")
q = cfg.get("quantization_config") or {}
kind = str(q.get("quant_method", "")).lower()
if kind != "modelopt":
    sys.exit(f"not a ModelOpt NVFP4 checkpoint (quant_method={kind!r})")
algos = {str(v.get("quant_algo")) for v in (q.get("quantized_layers") or {}).values()}
if "NVFP4" not in algos:
    sys.exit(f"ModelOpt checkpoint missing NVFP4 layers (algos={sorted(algos)})")
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
bad = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
if bad:
    sys.exit("missing or empty shards: " + ", ".join(bad[:5]))
print(f"qwen4_exp ModelOpt ({'+'.join(sorted(algos))}), {len(idx['weight_map'])} tensors in {len(shards)} shards")
PY
}

verify_checkpoint_qwen4() {
  local target_dir=$1
  local precision=${2:-fp8}
  python3 -I - "$target_dir" "$precision" <<'PY'
import json
import os
import sys

d, precision = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen4_moe":
    sys.exit(f"model_type is {cfg.get('model_type')!r}, not 'qwen4_moe'")
q = cfg.get("quantization_config") or {}
kind = str(q.get("quant_method", "")).lower()
if precision == "fp8" and kind != "fp8":
    sys.exit(f"expected FP8 checkpoint (quant_method='fp8'), got {kind!r}")
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
bad = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
if bad:
    sys.exit("missing or empty shards: " + ", ".join(bad[:5]))
tok_json = os.path.join(d, "tokenizer.json")
if not os.path.isfile(tok_json) or os.path.getsize(tok_json) == 0:
    sys.exit("missing tokenizer.json (required by tensorfold-native)")
has_tpl = os.path.isfile(os.path.join(d, "chat_template.jinja"))
if not has_tpl:
    tcfg_path = os.path.join(d, "tokenizer_config.json")
    if os.path.isfile(tcfg_path):
        has_tpl = bool(json.load(open(tcfg_path)).get("chat_template"))
if not has_tpl:
    sys.exit("missing chat_template.jinja and tokenizer_config.json has no chat_template")
print(f"qwen4_moe ({kind or 'bf16'}), {len(idx['weight_map'])} tensors in {len(shards)} shards, tokenizer.json + chat_template OK")
PY
}

verify_drafter_dflash2() {
  local target_dir=$1
  python3 -I - "$target_dir" <<'PY'
import json
import os
import sys

d = sys.argv[1]
cfg_path = os.path.join(d, "config.json")
if not os.path.isfile(cfg_path):
    sys.exit(f"missing drafter config.json in {d}")
cfg = json.load(open(cfg_path))
if "dflash_config" not in cfg:
    sys.exit(f"{cfg_path} has no dflash_config (not a DFlash2 drafter)")
st = os.path.join(d, "model.safetensors")
if not os.path.isfile(st) or os.path.getsize(st) == 0:
    sys.exit(f"missing or empty drafter weights {st}")
print(f"DFlash2 drafter ({os.path.getsize(st) / (1024**2):.1f} MiB)")
PY
}

ensure_hf_client() {
  export UV_CACHE_DIR="$WORK_ROOT/uv-cache"
  mkdir -p "$UV_CACHE_DIR"
  if python3 -c 'import huggingface_hub as h; v = int(h.__version__.split(".", 1)[0]); raise SystemExit(0 if v >= 1 else 1)' >/dev/null 2>&1; then
    return 0
  fi
  if python3 -c 'import huggingface_hub, hf_transfer' >/dev/null 2>&1; then
    return 0
  fi
  log "Installing huggingface_hub + hf_transfer (UV_CACHE_DIR=$UV_CACHE_DIR)"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --break-system-packages --quiet huggingface_hub hf_transfer
  else
    python3 -m pip install --break-system-packages -q huggingface_hub hf_transfer
  fi
}

run_hf_python() {
  local transfer_flag=0 xet_hp=0 avail_kib=0
  if python3 -c 'import hf_transfer' >/dev/null 2>&1; then
    transfer_flag=1
  fi
  if [[ -r /proc/meminfo ]]; then
    avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
  fi
  # Enable hf_xet high-performance mode only when >=20 GiB RAM is available;
  # on 12 GiB 2-vCPU T4 VMs (0 swap), high-perf Xet buffers ~5+ GiB RSS across 8 shards.
  if [[ "$avail_kib" =~ ^[0-9]+$ ]] && (( avail_kib >= 20971520 )); then
    xet_hp=1
  fi
  HF_HOME="$HF_CACHE" HF_XET_HIGH_PERFORMANCE="$xet_hp" HF_HUB_ENABLE_HF_TRANSFER="$transfer_flag" python3 "$@"
}

stage_qwen4_tokenizer_compat() {
  local snap=$1
  local need_tok=0 need_tpl=0 need_tcfg=0
  [[ -s "$snap/tokenizer.json" ]] || need_tok=1
  if [[ ! -s "$snap/chat_template.jinja" ]] && ! grep -q '"chat_template"' "$snap/tokenizer_config.json" 2>/dev/null; then
    need_tpl=1
  fi
  if [[ ! -s "$snap/tokenizer_config.json" ]]; then
    need_tcfg=1
  elif grep -Eq '"Qwen4Tokenizer"|"tokenization_qwen4"' "$snap/tokenizer_config.json" 2>/dev/null && [[ ! -f "$snap/tokenization_qwen4.py" ]]; then
    need_tcfg=1
  fi
  if (( need_tok == 0 && need_tpl == 0 && need_tcfg == 0 )); then
    return 0
  fi

  local drive_compat="$DRIVE_ROOT/qwen4-tokenizer-compat/$QWEN4_MODEL_REVISION"
  local tok_src="" tpl_src="" tcfg_src=""
  if [[ -s "$snap/tokenizer-compat/tokenizer.json" ]]; then
    tok_src="$snap/tokenizer-compat/tokenizer.json"
  elif [[ -s "$drive_compat/tokenizer.json" ]]; then
    tok_src="$drive_compat/tokenizer.json"
  fi
  if [[ -s "$snap/tokenizer-compat/chat_template.jinja" ]]; then
    tpl_src="$snap/tokenizer-compat/chat_template.jinja"
  elif [[ -s "$drive_compat/chat_template.jinja" ]]; then
    tpl_src="$drive_compat/chat_template.jinja"
  fi
  if [[ -s "$snap/tokenizer-compat/tokenizer_config.json" ]]; then
    tcfg_src="$snap/tokenizer-compat/tokenizer_config.json"
  elif [[ -s "$drive_compat/tokenizer_config.json" ]]; then
    tcfg_src="$drive_compat/tokenizer_config.json"
  fi

  if { (( need_tok == 1 )) && [[ -z "$tok_src" ]]; } || \
     { (( need_tpl == 1 )) && [[ -z "$tpl_src" ]]; } || \
     { (( need_tcfg == 1 )) && [[ -z "$tcfg_src" ]]; }; then
    ensure_hf_client
    log "Fetching Qwen4 tokenizer-compat/{tokenizer.json,chat_template.jinja,tokenizer_config.json} from Qwen/Qwen4-35B-A3B-FP8 @ ${QWEN4_MODEL_REVISION:0:12}"
    run_hf_python - "$QWEN4_MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen4-35B-A3B-FP8",
    revision=sys.argv[1],
    allow_patterns=[
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/tokenizer_config.json",
    ],
)
PY
    local q4_compat="$HF_CACHE/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/$QWEN4_MODEL_REVISION/tokenizer-compat"
    [[ -s "$q4_compat/tokenizer.json" ]] && tok_src="$q4_compat/tokenizer.json"
    [[ -s "$q4_compat/chat_template.jinja" ]] && tpl_src="$q4_compat/chat_template.jinja"
    [[ -s "$q4_compat/tokenizer_config.json" ]] && tcfg_src="$q4_compat/tokenizer_config.json"
    if drive_mounted && [[ -n "$tok_src" && -n "$tpl_src" && -n "$tcfg_src" ]]; then
      mkdir -p "$drive_compat"
      cp -fL "$tok_src" "$drive_compat/tokenizer.json"
      cp -fL "$tpl_src" "$drive_compat/chat_template.jinja"
      cp -fL "$tcfg_src" "$drive_compat/tokenizer_config.json"
    fi
  fi

  if (( need_tok == 1 )); then
    [[ -n "$tok_src" && -s "$tok_src" ]] || die "Failed to locate tokenizer.json for $MODEL_ID"
    cp -fL "$tok_src" "$snap/tokenizer.json"
  fi
  if (( need_tpl == 1 )); then
    [[ -n "$tpl_src" && -s "$tpl_src" ]] || die "Failed to locate chat_template.jinja for $MODEL_ID"
    cp -fL "$tpl_src" "$snap/chat_template.jinja"
  fi
  if (( need_tcfg == 1 )); then
    [[ -n "$tcfg_src" && -s "$tcfg_src" ]] || die "Failed to locate tokenizer_config.json for $MODEL_ID"
    cp -fL "$tcfg_src" "$snap/tokenizer_config.json"
  fi
}

ensure_weights_qwen38() {
  mkdir -p "$HF_CACHE/hub"
  local model_dir snap drive_mirror_snap free_gb
  model_dir=$(model_cache_dir)
  snap="$model_dir/snapshots/$MODEL_REVISION"
  drive_mirror_snap="$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"

  if [[ ! -f "$snap/config.json" ]]; then
    free_gb=$(df -BG --output=avail "$WORK_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
    if (( free_gb > 0 && free_gb < 108 )); then
      die "Only ${free_gb} GB free on local NVMe ($WORK_ROOT); ~108 GB needed for $MODEL_ID (~96 GiB + headroom)"
    fi
    if drive_mounted && [[ -f "$drive_mirror_snap/config.json" ]]; then
      log "Staging $MODEL_ID @ ${MODEL_REVISION:0:12} from Drive mirror to local NVMe ($HF_CACHE)"
      mkdir -p "$HF_CACHE/hub"
      cp -a "$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}" "$HF_CACHE/hub/"
    else
      ensure_hf_client
      log "Downloading $MODEL_ID @ ${MODEL_REVISION:0:12} onto local NVMe ($HF_CACHE/hub)"
      run_hf_python - "$MODEL_ID" "$MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(sys.argv[1], revision=sys.argv[2])
PY
    fi
    if [[ "$CACHE_WEIGHTS_ON_DRIVE" == 1 ]] && drive_mounted && [[ ! -f "$drive_mirror_snap/config.json" ]]; then
      log "Mirroring checkpoint to Drive ($DRIVE_ROOT/hf-mirror)"
      mkdir -p "$DRIVE_ROOT/hf-mirror"
      cp -a "$model_dir" "$DRIVE_ROOT/hf-mirror/"
    fi
  fi

  local info
  info=$(verify_checkpoint_qwen38 "$snap")
  log "Base checkpoint OK: $info"

  if [[ "$ABLIT" == 1 ]]; then
    local sidecar_src=""
    if [[ -s "$CACHED_SIDECAR" ]]; then
      sidecar_src=$CACHED_SIDECAR
      log "Reusing Drive-cached ABLIT=1 sidecar ($sidecar_src)"
    elif [[ -s "$LOCAL_SIDECAR" ]]; then
      sidecar_src=$LOCAL_SIDECAR
    else
      ensure_hf_client
      log "Downloading gated ABLIT=1 sidecar ($ABLIT_ID @ ${ABLIT_REVISION:0:12})"
      run_hf_python - "$ABLIT_ID" "$ABLIT_REVISION" "$ABLIT_SIDECAR" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3])
PY
      [[ -s "$LOCAL_SIDECAR" ]] || die "ABLIT=1 sidecar download failed at $LOCAL_SIDECAR"
      sidecar_src=$LOCAL_SIDECAR
      if drive_mounted; then
        mkdir -p "$(dirname "$CACHED_SIDECAR")"
        cp -a "$LOCAL_SIDECAR" "${CACHED_SIDECAR}.tmp"
        mv "${CACHED_SIDECAR}.tmp" "$CACHED_SIDECAR"
        sidecar_src=$CACHED_SIDECAR
      fi
    fi

    # Stage sidecar onto local NVMe so ablit_view.py relative symlinks stay on one POSIX filesystem.
    local sidecar_base local_sidecar_copy
    sidecar_base=$(basename "$ABLIT_SIDECAR")
    local_sidecar_copy="$WORK_ROOT/ablit/$ABLIT_REVISION/$sidecar_base"
    if [[ ! -s "$local_sidecar_copy" ]]; then
      mkdir -p "$(dirname "$local_sidecar_copy")"
      cp -a "$sidecar_src" "${local_sidecar_copy}.tmp"
      mv "${local_sidecar_copy}.tmp" "$local_sidecar_copy"
    fi

    python3 -I "$RECIPE_DIR/scripts/ablit_view.py" "$snap" "$local_sidecar_copy" "$HF_CACHE/$ABLIT_VIEW_SUB"
    info=$(verify_checkpoint_qwen38 "$HF_CACHE/$ABLIT_VIEW_SUB")
    log "ABLIT=1 grafted checkpoint OK ($ABLIT_VIEW_SUB): $info"
  fi
}

ensure_weights_qwen4() {
  mkdir -p "$HF_CACHE/hub"
  local model_dir snap drive_mirror_snap free_gb
  model_dir="$HF_CACHE/hub/models--${MODEL_ID//\//--}"
  snap="$MODEL_PATH"
  drive_mirror_snap="$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"

  if [[ ! -f "$snap/config.json" ]]; then
    free_gb=$(df -BG --output=avail "$WORK_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
    if (( free_gb > 0 && free_gb < 72 )); then
      die "Only ${free_gb} GB free on local NVMe ($WORK_ROOT); ~72 GB needed for $MODEL_ID (~61 GB + headroom)"
    fi
    if drive_mounted && [[ -f "$drive_mirror_snap/config.json" ]]; then
      log "Staging $MODEL_ID @ ${MODEL_REVISION:0:12} from Drive mirror to local NVMe ($HF_CACHE)"
      mkdir -p "$HF_CACHE/hub"
      cp -a "$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}" "$HF_CACHE/hub/"
    else
      ensure_hf_client
      log "Downloading $MODEL_ID @ ${MODEL_REVISION:0:12} onto local NVMe ($HF_CACHE/hub)"
      run_hf_python - "$MODEL_ID" "$MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    sys.argv[1],
    revision=sys.argv[2],
    ignore_patterns=["ASSETS/*", "DWM_RECIPE/*", "evidence/*", "dflash2/ASSETS/*"],
)
PY
    fi
    if [[ "$CACHE_WEIGHTS_ON_DRIVE" == 1 ]] && drive_mounted && [[ ! -f "$drive_mirror_snap/config.json" ]]; then
      log "Mirroring checkpoint to Drive ($DRIVE_ROOT/hf-mirror)"
      mkdir -p "$DRIVE_ROOT/hf-mirror"
      cp -a "$model_dir" "$DRIVE_ROOT/hf-mirror/"
    fi
  fi

  stage_qwen4_tokenizer_compat "$snap"

  local info
  info=$(verify_checkpoint_qwen4 "$snap" "${MODEL_PRECISION:-fp8}")
  log "Checkpoint OK: $info"

  if [[ "${DFLASH:-1}" == "1" ]]; then
    if [[ ! -f "$DFLASH_PATH/config.json" ]]; then
      ensure_hf_client
      log "Downloading DFlash2 drafter $DFLASH_MODEL @ ${DFLASH_REVISION:0:12}"
      run_hf_python - "$DFLASH_MODEL" "$DFLASH_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    sys.argv[1],
    revision=sys.argv[2],
    ignore_patterns=["ASSETS/*", "evidence/*"],
)
PY
      local dl_dflash="$HF_CACHE/hub/models--${DFLASH_MODEL//\//--}/snapshots/$DFLASH_REVISION"
      if [[ "$DFLASH_PATH" != "$dl_dflash" ]]; then
        DFLASH_PATH="$dl_dflash"
        # Refresh --drafter path inside SERVE_ARGS.
        local i
        for (( i=0; i<${#SERVE_ARGS[@]}; i++ )); do
          if [[ "${SERVE_ARGS[$i]}" == "--drafter" ]] && (( i + 1 < ${#SERVE_ARGS[@]} )); then
            SERVE_ARGS[i+1]="$DFLASH_PATH"
          fi
        done
      fi
    fi
    local dinfo
    dinfo=$(verify_drafter_dflash2 "$DFLASH_PATH")
    log "Drafter OK: $dinfo ($DFLASH_PATH)"
  fi
}

verify_checkpoint_exl3() {
  local target_dir=$1
  python3 -I - "$target_dir" <<'PY'
import json
import os
import sys

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen4_moe":
    sys.exit(f"model_type is {cfg.get('model_type')!r}, not 'qwen4_moe'")
q = cfg.get("quantization_config") or {}
kind = str(q.get("quant_method", "")).lower()
if kind != "exl3":
    sys.exit(f"expected EXL3 checkpoint (quant_method='exl3'), got {kind!r}")
idx_path = os.path.join(d, "model.safetensors.index.json")
if os.path.isfile(idx_path):
    idx = json.load(open(idx_path))
    shards = sorted(set(idx["weight_map"].values()))
    bad = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
    if bad:
        sys.exit("missing or empty shards: " + ", ".join(bad[:5]))
    shard_desc = f"{len(idx['weight_map'])} tensors in {len(shards)} shards"
else:
    st = os.path.join(d, "model.safetensors")
    if not os.path.isfile(st) or os.path.getsize(st) == 0:
        sys.exit("missing model.safetensors.index.json and model.safetensors")
    shard_desc = "single model.safetensors"
tok_json = os.path.join(d, "tokenizer.json")
if not os.path.isfile(tok_json) or os.path.getsize(tok_json) == 0:
    sys.exit("missing tokenizer.json (required by ExLlamaV3 tokenizer)")
tcfg_path = os.path.join(d, "tokenizer_config.json")
tcfg = json.load(open(tcfg_path)) if os.path.isfile(tcfg_path) else {}
if tcfg.get("tokenizer_class") == "Qwen4Tokenizer" and not os.path.isfile(os.path.join(d, "tokenization_qwen4.py")):
    sys.exit("tokenizer_config.json references missing tokenization_qwen4.py (stage tokenizer-compat/tokenizer_config.json)")
has_tpl = os.path.isfile(os.path.join(d, "chat_template.jinja")) or bool(tcfg.get("chat_template"))
if not has_tpl:
    sys.exit("missing chat_template.jinja and tokenizer_config.json has no chat_template")
bpw = q.get("bits_per_weight")
bpw_desc = f" {bpw:.2f}bpw" if isinstance(bpw, (int, float)) else ""
print(f"qwen4_moe (exl3{bpw_desc}), {shard_desc}, tokenizer.json + chat_template OK")
PY
}

ensure_exl3_kit() {
  mkdir -p "$(dirname "$EXL3_KIT_DIR")"
  if [[ ! -d "$EXL3_KIT_DIR/.git" ]]; then
    if [[ -d "$DRIVE_EXL3_KIT_DIR/.git" ]]; then
      log "Restoring pinned EXL3 kit from Drive cache ($DRIVE_EXL3_KIT_DIR)"
      cp -a "$DRIVE_EXL3_KIT_DIR" "$EXL3_KIT_DIR"
    else
      log "Fetching pinned EXL3 kit $EXL3_KIT_URL @ ${EXL3_KIT_SHA:0:12}"
      git init -q "$EXL3_KIT_DIR"
      git -C "$EXL3_KIT_DIR" remote add origin "$EXL3_KIT_URL"
    fi
  fi
  local cur_sha
  cur_sha=$(git -C "$EXL3_KIT_DIR" rev-parse HEAD 2>/dev/null || true)
  if [[ "$cur_sha" != "$EXL3_KIT_SHA" ]]; then
    git -C "$EXL3_KIT_DIR" fetch -q --depth 1 origin "$EXL3_KIT_SHA"
    git -C "$EXL3_KIT_DIR" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
  fi
  [[ "$(git -C "$EXL3_KIT_DIR" rev-parse HEAD)" == "$EXL3_KIT_SHA" ]] || die "EXL3 kit HEAD mismatch (expected $EXL3_KIT_SHA)"
  [[ -f "$EXL3_KIT_DIR/tools/serve_openai.py" ]] || die "Missing $EXL3_KIT_DIR/tools/serve_openai.py"
  if drive_mounted; then
    local drive_sha=""
    [[ -d "$DRIVE_EXL3_KIT_DIR/.git" ]] && drive_sha=$(git -C "$DRIVE_EXL3_KIT_DIR" rev-parse HEAD 2>/dev/null || true)
    if [[ "$drive_sha" != "$EXL3_KIT_SHA" ]]; then
      mkdir -p "$(dirname "$DRIVE_EXL3_KIT_DIR")"
      rm -rf "${DRIVE_EXL3_KIT_DIR}.tmp"
      cp -a "$EXL3_KIT_DIR" "${DRIVE_EXL3_KIT_DIR}.tmp"
      rm -rf "$DRIVE_EXL3_KIT_DIR"
      mv "${DRIVE_EXL3_KIT_DIR}.tmp" "$DRIVE_EXL3_KIT_DIR"
    fi
  fi
}

# Pinned SHA-256 checksums for all official turboderp-org/exllamav3 v1.7.0
# Linux x86_64 release wheels (prevents mutable GitHub Release asset swaps).
lookup_exl3_wheel_sha256() {
  case "$1" in
    exllamav3-1.7.0+cu128.torch2.8.0-cp310-cp310-linux_x86_64.whl)  echo "a3a297cee3d575c36ff721ce3e44e0f55453d708b5664e6b1f47efae054093a5" ;;
    exllamav3-1.7.0+cu128.torch2.8.0-cp311-cp311-linux_x86_64.whl)  echo "0e6bb8d0c7c1198780084a6c4418d686d264afd41c886593ca04eee03be62831" ;;
    exllamav3-1.7.0+cu128.torch2.8.0-cp312-cp312-linux_x86_64.whl)  echo "44b72dc1711b4dc6ac3fe6359bfd68fb28f9a562fb0661475a50f13c826f0362" ;;
    exllamav3-1.7.0+cu128.torch2.8.0-cp313-cp313-linux_x86_64.whl)  echo "d53684a0c27c188435f0ad2b6461f51595350f6c994fcbc13be30ca6e2c10e01" ;;
    exllamav3-1.7.0+cu128.torch2.9.0-cp310-cp310-linux_x86_64.whl)  echo "03200675171e8108dfd8300a924c713d84c0193d5f97460a0b3ab4fa12c1bfaf" ;;
    exllamav3-1.7.0+cu128.torch2.9.0-cp311-cp311-linux_x86_64.whl)  echo "50524c06be694714a6b0a8f74256d099a9e4d702bbb9ac302a8483a78e7ef819" ;;
    exllamav3-1.7.0+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl)  echo "bcc4b7d3b80bd0d55ebc2fc817832f4062473622465d59da38e387fb35663ac7" ;;
    exllamav3-1.7.0+cu128.torch2.9.0-cp313-cp313-linux_x86_64.whl)  echo "ced93074787ccdf35994f58fe2df8d29c1b11b24a58fcf4e43db8660b3bf3fda" ;;
    exllamav3-1.7.0+cu128.torch2.9.0-cp314-cp314-linux_x86_64.whl)  echo "1241832670beb272659e25e6d1ace0eb1b5a7496e7501b960aeff9a12c37853d" ;;
    exllamav3-1.7.0+cu128.torch2.10.0-cp310-cp310-linux_x86_64.whl) echo "7cce1a334c0a389bdc64c64a8673042a3eaf756ecd21308798a32c8c2e2511e0" ;;
    exllamav3-1.7.0+cu128.torch2.10.0-cp311-cp311-linux_x86_64.whl) echo "dd6665ea646bcd4d58b546bfe8e6e185e861146a0e3d8eb8eb463f62a3410714" ;;
    exllamav3-1.7.0+cu128.torch2.10.0-cp312-cp312-linux_x86_64.whl) echo "f3cc1ccce0e6a1e38fe1aab64af4bc1e09d7e6f4cdceb9b2e580e985e5c80692" ;;
    exllamav3-1.7.0+cu128.torch2.10.0-cp313-cp313-linux_x86_64.whl) echo "eab59d286d3053547197a338423cf6c64afb39cf30b5c955952395e731a15d50" ;;
    exllamav3-1.7.0+cu128.torch2.10.0-cp314-cp314-linux_x86_64.whl) echo "63bd46bea9737ee4248d1fc12fc0013a1102b1a2e55ef720154a1004f794b16f" ;;
    exllamav3-1.7.0+cu128.torch2.11.0-cp312-cp312-linux_x86_64.whl) echo "b95fa765f09a255109938a48e2d0eee5ef17c0a2067561720fe63177d8a04e15" ;;
    exllamav3-1.7.0+cu128.torch2.11.0-cp313-cp313-linux_x86_64.whl) echo "f9c57c5449f1b042e11271d19237dd157649640b713d05d80fac0383a4285329" ;;
    exllamav3-1.7.0+cu128.torch2.11.0-cp314-cp314-linux_x86_64.whl) echo "e8368ae2f49373680f63f835a1090801b347ed68aa7957902dc916f5e628e585" ;;
    exllamav3-1.7.0+cu132.torch2.11.0-cp312-cp312-linux_x86_64.whl) echo "a32e56b7562f7372643ab6afe4ada755f44b861dd5ef540f690881c0ea919f38" ;;
    exllamav3-1.7.0+cu132.torch2.11.0-cp313-cp313-linux_x86_64.whl) echo "43ca6b0b1c0d9e24bdd84b3d4328dad302f42e86d9eab43fdce4842cf7562feb" ;;
    exllamav3-1.7.0+cu132.torch2.11.0-cp314-cp314-linux_x86_64.whl) echo "4cd0cbfd35b50ba2df39f7f14c0cb65e4c53c5fa8548886a6933f0fcf06a659f" ;;
    exllamav3-1.7.0+cu132.torch2.12.0-cp310-cp310-linux_x86_64.whl) echo "40655f1fcba178ea445658d175d31b050fcb5bb5e645bd03406d31ea68ed5afb" ;;
    exllamav3-1.7.0+cu132.torch2.12.0-cp311-cp311-linux_x86_64.whl) echo "4d863c4abf58b1403650421667efe058c497047a6826c864ebb6da1015ad7f11" ;;
    exllamav3-1.7.0+cu132.torch2.12.0-cp312-cp312-linux_x86_64.whl) echo "4ff039e6f66191bd4035b9afe932d4ff1d9f35f93521d07c8407849cb19c56b9" ;;
    exllamav3-1.7.0+cu132.torch2.12.0-cp313-cp313-linux_x86_64.whl) echo "f2db297c4cd209d95469bb9377d97f5ae5d29c0ed3013921518047d36de4e9ae" ;;
    exllamav3-1.7.0+cu132.torch2.12.0-cp314-cp314-linux_x86_64.whl) echo "0ec6ab94654da93687063eb6255a485688d1773d1d9713ab094f82d9b280e1d0" ;;
    exllamav3-1.7.0+cu132.torch2.13.0-cp310-cp310-linux_x86_64.whl) echo "4dc86af475dd6d5f71eba0ac72960af6f44ac5717ec893a64e1cd4c97438992a" ;;
    exllamav3-1.7.0+cu132.torch2.13.0-cp311-cp311-linux_x86_64.whl) echo "40a6170faca581892fb268d4a50e220b3db72cee4911fba9e3c11b1830b9c43c" ;;
    exllamav3-1.7.0+cu132.torch2.13.0-cp312-cp312-linux_x86_64.whl) echo "50d3f72f9e30282dfa3f58173b482b57a4233d4d7ea1fcfff88c666e7554fb63" ;;
    exllamav3-1.7.0+cu132.torch2.13.0-cp313-cp313-linux_x86_64.whl) echo "d1a190e414542e27c043b0d1a0151006e093c2a43c86615c01a05da0cc9e65a8" ;;
    exllamav3-1.7.0+cu132.torch2.13.0-cp314-cp314-linux_x86_64.whl) echo "4c5d2cba30ea515f81d99728d3037cd84f4c8da4fc84294d565ae09951a042e3" ;;
    exllamav3-1.7.0+rocm10.0.torch2.13.0-cp312-cp312-linux_x86_64.whl) echo "344348d18252ef881b37024e994b361102c79b29596815910430c110c3deb48b" ;;
    exllamav3-1.7.0+rocm10.0.torch2.13.0-cp313-cp313-linux_x86_64.whl) echo "4b9e40acd95206641dcc77ca8b5466704759134094aed9579d74f632818b2e7c" ;;
    exllamav3-1.7.0+rocm10.0.torch2.13.0-cp314-cp314-linux_x86_64.whl) echo "270b1bd853a66720c344d1f257e3c0a2d9e55a1f47bb399a828d8b5ff6d73b4b" ;;
    *) return 1 ;;
  esac
}

match_exl3_wheel_for_python() {
  local py_bin=$1
  "$py_bin" - "$EXLLAMAV3_VERSION" <<'PY'
import sys

ver = sys.argv[1]
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
if py_tag not in ("cp310", "cp311", "cp312", "cp313", "cp314"):
    sys.exit(1)
try:
    import torch
except Exception:
    sys.exit(1)
tver = str(getattr(torch, "__version__", "")).split("+")[0]
parts = tver.split(".")
if len(parts) < 2:
    sys.exit(1)
tmajor_minor = f"{parts[0]}.{parts[1]}"
cu_raw = str(getattr(torch.version, "cuda", "") or "")
if cu_raw.startswith("12.") and tmajor_minor in ("2.8", "2.9", "2.10", "2.11"):
    cu_tag = "cu128"
elif cu_raw.startswith("13.") and tmajor_minor in ("2.11", "2.12", "2.13"):
    cu_tag = "cu132"
else:
    sys.exit(1)
print(f"exllamav3-{ver}+{cu_tag}.torch{tmajor_minor}.0-{py_tag}-{py_tag}-linux_x86_64.whl")
PY
}

ensure_exl3_runtime() {
  [[ "$(uname -m)" == x86_64 ]] || die "ExLlamaV3 prebuilt wheel requires x86_64 (got $(uname -m))"
  ensure_exl3_kit

  # Keep UV_CACHE_DIR on fast local NVMe so 2+ GiB PyTorch wheels hardlink cleanly
  # instead of stalling on Google Drive FUSE; persist only the ~15 MB ExLlamaV3 .whl on Drive.
  export UV_CACHE_DIR="$WORK_ROOT/uv-cache"
  local wheel_dir="$WORK_ROOT/wheels"
  if drive_mounted; then
    wheel_dir="$DRIVE_ROOT/wheels"
  fi
  mkdir -p "$UV_CACHE_DIR" "$wheel_dir"

  local target_py="" whl_name="" using_venv=0
  if whl_name=$(match_exl3_wheel_for_python python3 2>/dev/null); then
    target_py=$(command -v python3)
    log "System Python matches prebuilt ExLlamaV3 v$EXLLAMAV3_VERSION wheel: $whl_name"
  else
    local venv_dir="$WORK_ROOT/exl3-venv"
    target_py="$venv_dir/bin/python"
    using_venv=1
    if [[ ! -x "$target_py" ]]; then
      log "System torch/Python lacks a prebuilt v$EXLLAMAV3_VERSION wheel; creating $venv_dir (torch 2.10.0+cu128)"
      if command -v uv >/dev/null 2>&1; then
        uv venv --quiet "$venv_dir"
        uv pip install --python "$target_py" --quiet --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0"
      else
        python3 -m venv "$venv_dir"
        "$target_py" -m pip install -q --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0"
      fi
    fi
    whl_name=$(match_exl3_wheel_for_python "$target_py") || die "Failed to match ExLlamaV3 v$EXLLAMAV3_VERSION wheel for $target_py"
  fi
  EXL3_PYTHON="$target_py"

  if "$EXL3_PYTHON" -c "from exllamav3 import Generator, Model; import aiohttp, PIL, transformers, jinja2" >/dev/null 2>&1; then
    local installed_ver
    installed_ver=$("$EXL3_PYTHON" -c 'import importlib.metadata as m; print(m.version("exllamav3"))' 2>/dev/null || true)
    if [[ "$installed_ver" == "$EXLLAMAV3_VERSION"* ]]; then
      log "ExLlamaV3 runtime already installed ($installed_ver on $EXL3_PYTHON)"
      return 0
    fi
  fi

  local whl_path="$wheel_dir/$whl_name"
  local whl_url="https://github.com/turboderp-org/exllamav3/releases/download/v${EXLLAMAV3_VERSION}/${whl_name}"
  local expected_whl_sha="${EXLLAMAV3_WHEEL_SHA256:-}"
  if [[ -z "$expected_whl_sha" ]]; then
    expected_whl_sha=$(lookup_exl3_wheel_sha256 "$whl_name" || true)
  fi
  if [[ -z "$expected_whl_sha" ]]; then
    if [[ "${ALLOW_UNPINNED_EXL3_WHEEL:-0}" == "1" ]]; then
      warn "No pinned SHA-256 for $whl_name; continuing because ALLOW_UNPINNED_EXL3_WHEEL=1"
    else
      die "No pinned SHA-256 checksum for ExLlamaV3 wheel '$whl_name' (set EXLLAMAV3_WHEEL_SHA256=<sha256> or ALLOW_UNPINNED_EXL3_WHEEL=1)"
    fi
  fi

  if [[ -s "$whl_path" ]]; then
    if [[ -n "$expected_whl_sha" ]]; then
      local cached_sha
      cached_sha=$(sha256_tool "$whl_path" | awk '{print $1}')
      if [[ "$cached_sha" == "$expected_whl_sha" ]]; then
        log "Reusing SHA-256 verified cached ExLlamaV3 wheel $whl_path"
      else
        warn "Cached ExLlamaV3 wheel $whl_path failed SHA-256 verification (got $cached_sha); re-downloading fresh copy"
        rm -f "$whl_path"
      fi
    else
      log "Reusing cached ExLlamaV3 wheel $whl_path"
    fi
  fi

  if [[ ! -s "$whl_path" ]]; then
    log "Downloading prebuilt ExLlamaV3 wheel $whl_name"
    curl -fsSL --retry 3 -o "${whl_path}.tmp" "$whl_url"
    if [[ -n "$expected_whl_sha" ]]; then
      local dl_sha
      dl_sha=$(sha256_tool "${whl_path}.tmp" | awk '{print $1}')
      if [[ "$dl_sha" != "$expected_whl_sha" ]]; then
        rm -f "${whl_path}.tmp"
        die "SHA-256 mismatch for $whl_name (expected $expected_whl_sha, got $dl_sha)"
      fi
    fi
    mv -f "${whl_path}.tmp" "$whl_path"
  fi

  log "Installing ExLlamaV3 v$EXLLAMAV3_VERSION + gateway dependencies into $EXL3_PYTHON"
  if (( using_venv == 1 )); then
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$EXL3_PYTHON" --quiet \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        "torch==2.10.0+cu128" "$whl_path" aiohttp pillow transformers jinja2 huggingface_hub
    else
      "$EXL3_PYTHON" -m pip install -q \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        "torch==2.10.0+cu128" "$whl_path" aiohttp pillow transformers jinja2 huggingface_hub
    fi
  else
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system --break-system-packages --quiet "$whl_path" aiohttp pillow transformers jinja2 huggingface_hub
    else
      "$EXL3_PYTHON" -m pip install --break-system-packages -q "$whl_path" aiohttp pillow transformers jinja2 huggingface_hub
    fi
  fi
  "$EXL3_PYTHON" -c "from exllamav3 import Generator, Model; import aiohttp, PIL, transformers, jinja2" || die "ExLlamaV3 runtime import verification failed"
}

ensure_weights_exl3() {
  mkdir -p "$HF_CACHE/hub"
  local model_dir snap drive_mirror_snap free_gb
  model_dir="$HF_CACHE/hub/models--${MODEL_ID//\//--}"
  snap="$MODEL_PATH"
  drive_mirror_snap="$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"

  if [[ ! -f "$snap/config.json" ]]; then
    free_gb=$(df -BG --output=avail "$WORK_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
    if (( free_gb > 0 && free_gb < EXL3_MIN_DISK_GB )); then
      die "Only ${free_gb} GB free on local NVMe ($WORK_ROOT); ~${EXL3_MIN_DISK_GB} GB needed for $MODEL_ID"
    fi
    if drive_mounted && [[ -f "$drive_mirror_snap/config.json" ]]; then
      log "Staging $MODEL_ID @ ${MODEL_REVISION:0:12} from Drive mirror to local NVMe ($HF_CACHE)"
      mkdir -p "$HF_CACHE/hub"
      cp -a "$DRIVE_ROOT/hf-mirror/models--${MODEL_ID//\//--}" "$HF_CACHE/hub/"
    else
      ensure_hf_client
      log "Downloading $MODEL_ID @ ${MODEL_REVISION:0:12} onto local NVMe ($HF_CACHE/hub)"
      run_hf_python - "$MODEL_ID" "$MODEL_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    sys.argv[1],
    revision=sys.argv[2],
    ignore_patterns=["assets/*", "ASSETS/*"],
)
PY
    fi
    if [[ "$CACHE_WEIGHTS_ON_DRIVE" == 1 ]] && drive_mounted && [[ ! -f "$drive_mirror_snap/config.json" ]]; then
      log "Mirroring checkpoint to Drive ($DRIVE_ROOT/hf-mirror)"
      mkdir -p "$DRIVE_ROOT/hf-mirror"
      cp -a "$model_dir" "$DRIVE_ROOT/hf-mirror/"
    fi
  fi

  stage_qwen4_tokenizer_compat "$snap"

  local info
  info=$(verify_checkpoint_exl3 "$snap")
  log "EXL3 checkpoint OK ($EXL3_TIER): $info"
}

if [[ "$RECIPE_FAMILY" == "exl3" ]]; then
  ensure_exl3_runtime
  ensure_weights_exl3
else
  ensure_engine
  if [[ "$RECIPE_FAMILY" == "qwen38" ]]; then
    ensure_weights_qwen38
  else
    ensure_weights_qwen4
  fi
fi

if [[ "$MODE" == prepare ]]; then
  log "Prepare complete. Launch with: $0 serve"
  exit 0
fi

if drive_mounted; then
  export CUDA_CACHE_PATH="$DRIVE_ROOT/nv-cache"
else
  export CUDA_CACHE_PATH="$WORK_ROOT/nv-cache"
fi
mkdir -p "$CUDA_CACHE_PATH"

export HF_HOME="$HF_CACHE"
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
export TENSORFOLD_API_KEY

if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  die "Port $PORT is already listening on $HOST"
fi

if [[ "$RECIPE_FAMILY" == "exl3" ]]; then
  [[ -f "$GATEWAY_SCRIPT" ]] || die "Missing $GATEWAY_SCRIPT (upload exl3_gateway.py alongside serve.sh)"
  serve_cmd=(
    "$EXL3_PYTHON" "$GATEWAY_SCRIPT"
    "${SERVE_ARGS[@]}"
  )
  if (( ${#EXTRA_ARGS[@]} > 0 )); then
    serve_cmd+=("${EXTRA_ARGS[@]}")
  fi
  log "Starting $SERVED_NAME (profile=$MODEL_PROFILE, tier=$EXL3_TIER, CONTEXT=$CONTEXT, CQ=$EXL3_CACHE_QUANT, GRID=${EXL3_GRID_GB}GB, DRAFT=$EXL3_DRAFT) on $HOST:$PORT"
  exec "${serve_cmd[@]}"
fi

export TENSORFOLD_LIBTURBOJPEG="$PREFIX_DIR/lib/libturbojpeg.so.0"
export TENSORFOLD_LIBWEBP="$PREFIX_DIR/lib/libwebpdecoder.so.3"
export LD_LIBRARY_PATH="$PREFIX_DIR/native/lib:$PREFIX_DIR/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

# Validate CLI arguments using tensorfold-native's own parser before launching.
arg_err="$WORK_ROOT/args.err"
code=0
check_cmd=(
  "$ENGINE_BIN" serve /nonexistent/argument-check
  --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  "${SERVE_ARGS[@]}"
)
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  check_cmd+=("${EXTRA_ARGS[@]}")
fi
"${check_cmd[@]}" >/dev/null 2>"$arg_err" || code=$?
if (( code == 2 )) || ! grep -q 'neither a directory' "$arg_err"; then
  cat "$arg_err" >&2
  die "tensorfold-native serve rejected arguments"
fi
rm -f "$arg_err"

ulimit -s 65536 2>/dev/null || true
ulimit -l unlimited 2>/dev/null || true

serve_cmd=(
  "$ENGINE_BIN" serve "$MODEL_PATH"
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  "${SERVE_ARGS[@]}"
)
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  serve_cmd+=("${EXTRA_ARGS[@]}")
fi
log "Starting $SERVED_NAME (profile=$MODEL_PROFILE, PARALLEL=$PARALLEL, CONTEXT=$CONTEXT, KV=$KV_DTYPE, SM=$CUDA_SM) on $HOST:$PORT"
exec "${serve_cmd[@]}"
