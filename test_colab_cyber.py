"""Offline unit tests for sth-colab-cyber scripts (colab-serve.sh, operate.sh, run.sh, colabccc, exl3_gateway.py).

Exercises colab-serve.sh (qwen38-flash-next + cyber-frost-35b-fp8 / qwen4-35b-fp8 +
cyber-frost-35b-exl3 / qwen4-35b-exl3 dry-run, config resolution, secret redaction,
Drive FUSE rejection, gated ABLIT=1 guard, token mode checks, SM/VRAM guards, and
auto-stepdown), operate.sh (strict GPU enum guard, profile/GPU validation, ed25519
vs ssh-rsa checks, SSH config output, fast H100/G4/A100/L4 waterfall with
COLAB_CLI_ASSIGN_RETRIES=0, and Claude Code Stop hook JSON), exl3_gateway.py
(constant-time API-key auth, tool_call id preservation, Anthropic /v1/messages
translation, and SSE framing), colabccc/colabccc.zsh, and run.sh end-to-end
without contacting Colab or allocating a VM.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import exl3_gateway

SERVE_SH = PKG_DIR / "colab-serve.sh"
OPERATE_SH = PKG_DIR / "operate.sh"
RUN_SH = PKG_DIR / "run.sh"
COLABCCC_BIN = PKG_DIR / "colabccc"
COLABCCC_ZSH = PKG_DIR / "colabccc.zsh"

FAKE_UPSTREAM_CONFIG = textwrap.dedent(
    """\
    CHECKPOINT="${CHECKPOINT:-nvfp4}"
    MODEL_ID="${MODEL_ID:-nvidia/Qwen3.8-Flash-Next-FP4-Local}"
    MODEL_REVISION="${MODEL_REVISION:-b9ce18a6887e18c089fdea8509a33e63429a3300}"
    WEIGHTS_GIB="${WEIGHTS_GIB:-77}"
    ABLIT="${ABLIT:-0}"
    ABLIT_ID=drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47
    ABLIT_REVISION="${ABLIT_REVISION:-c44f5b92ee3d307b82aab1c55f4cc4ae1d440344}"
    ABLIT_SIDECAR=fp4-local/house-qsa-oproj-mxfp8-L3-47.safetensors
    TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
    TF_REF="${TF_REF:-eab8582819688325e371907e4706e1c602b8a273}"
    ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    CUDA_SM="${CUDA_SM:-120}"
    ZIG_CPU="${ZIG_CPU:-native}"
    LIBJPEG_TURBO_VERSION=3.1.4.1
    LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
    LIBWEBP_VERSION=1.6.0
    LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
    TF_RELEASE_VERSION=1.1.4
    TF_RELEASE_X86_64_SHA256=878a23f0eddc1e0750e49c5e279e57479c48be3d7c3de0a1d1eed81ae18ce2b0
    GPU="${GPU:-0}"
    SERVED_NAME="${SERVED_NAME:-Qwen3.8-Flash-Next}"
    HOST="${HOST:-0.0.0.0}"
    PORT="${PORT:-8888}"
    YARN="${YARN:-0}"
    if [[ "$YARN" == 1 ]]; then
      CONTEXT="${CONTEXT:-1000000}"
      PARALLEL="${PARALLEL:-1}"
      export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-0.5}"
      PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-20}"
    fi
    CONTEXT="${CONTEXT:-262144}"
    PARALLEL="${PARALLEL:-3}"
    PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
    KV_DTYPE="${KV_DTYPE:-fp8}"
    MAX_TOKENS="${MAX_TOKENS:-32768}"
    THINKING="${THINKING:-1}"
    DRAFTS="${DRAFTS:-1}"
    TEMPERATURE="${TEMPERATURE:-1.0}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
    VISION="${VISION:-1}"
    VISION_URLS="${VISION_URLS:-0}"
    export TENSORFOLD_MAX_IMAGES="${TENSORFOLD_MAX_IMAGES:-50}"
    MAX_VIDEOS="${MAX_VIDEOS:-4}"
    export TENSORFOLD_IMAGE_TOKENS="${TENSORFOLD_IMAGE_TOKENS:-16384}"
    export TENSORFOLD_VIDEO_TOKENS="${TENSORFOLD_VIDEO_TOKENS:-16384}"
    export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-3}"
    HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
    stream_mib() {
      local ctx=${1:-$CONTEXT} bytes=30784
      [[ "$KV_DTYPE" == fp8 ]] && bytes=17888
      echo $(( bytes * ctx / 1048576 + 503 ))
    }
    gpu_need_mib() {
      local ctx=${1:-$CONTEXT} n=${2:-$PARALLEL} reserve
      reserve=$(awk -v g="$TENSORFOLD_MEMORY_RESERVE_GIB" 'BEGIN { printf "%d", g * 1024 }')
      local long=0
      (( ctx > 262144 )) && long=$(( (ctx - 262144) * 272 / 1048576 ))
      echo $(( WEIGHTS_GIB * 1024 + n * $(stream_mib "$ctx") + long + reserve ))
    }
    gpu_free_mib() { echo ""; }
    model_cache_dir() { echo "$HF_CACHE/hub/models--${MODEL_ID//\\//--}"; }
    snapshot_rev() { echo "$MODEL_REVISION"; }
    ABLIT_VIEW_SUB="tensorfold-qwen38/ablit-${MODEL_REVISION:0:8}-${ABLIT_REVISION:0:8}"
    ablit_cache_dir() { echo "$HF_CACHE/hub/models--${ABLIT_ID//\\//--}"; }
    model_sub() {
      if [[ "$ABLIT" == 1 ]]; then
        echo "$ABLIT_VIEW_SUB"
      else
        echo "hub/models--${MODEL_ID//\\//--}/snapshots/$(snapshot_rev)"
      fi
    }
    """
)

FAKE_QWEN4_CONFIG = textwrap.dedent(
    """\
    CYBER="${CYBER:-0}"
    MODEL_PRECISION="${MODEL_PRECISION:-fp8}"
    if [[ "$CYBER" == "1" ]]; then
      MODEL_ID="${MODEL_ID:-Blackfrost-AI/Cyber-Frost-35B-FP8}"
      SERVED_NAME="${SERVED_NAME:-Cyber-Frost-35B-FP8}"
      DFLASH_MODEL="${DFLASH_MODEL:-Blackfrost-AI/Cyber-Frost-35B-DFlash2}"
    else
      MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
      SERVED_NAME="${SERVED_NAME:-Qwen4-35B-FP8}"
    fi
    HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
    HOST="${HOST:-0.0.0.0}"
    PORT="${PORT:-8888}"
    CONTEXT="${CONTEXT:-524288}"
    KV_DTYPE="${KV_DTYPE:-fp8}"
    PARALLEL="${PARALLEL:-16}"
    MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-2}"
    KV_PAGES="${KV_PAGES:-256}"
    KV_PAGES_ALL="${KV_PAGES_ALL:-0}"
    VISION="${VISION:-1}"
    PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB-16}"
    VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
    MAX_TOKENS="${MAX_TOKENS:-8192}"
    TEMPERATURE="${TEMPERATURE:-0.6}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
    THINKING="${THINKING:-1}"
    DRAFTS="${DRAFTS:-1}"
    MTP_CONFIDENCE="${MTP_CONFIDENCE:--0.35}"
    MTP_DRAFTS="${MTP_DRAFTS:-6}"
    MTP_DRAFTS_GREEDY="${MTP_DRAFTS_GREEDY:-8}"
    GRAPH_TAIL="${GRAPH_TAIL:-1}"
    DECODE_GRAPH="${DECODE_GRAPH:-1}"
    WINDOW_GRAPH_PARITY="${WINDOW_GRAPH_PARITY:-1}"
    GATHER_EARLY="${GATHER_EARLY:-1}"
    PREFILL_MTP_LEAN="${PREFILL_MTP_LEAN:-1}"
    GDN_CHAIN_TPR="${GDN_CHAIN_TPR:-0}"
    WARM_AHEAD="${WARM_AHEAD:-1}"
    FUSED_SPLIT="${FUSED_SPLIT:-1}"
    ATTN_LANES="${ATTN_LANES:-1}"
    DENSE_FP8="${DENSE_FP8:-1}"
    HC_FP8="${HC_FP8:-1}"
    HEAD_FP8="${HEAD_FP8:-1}"
    POOLED_FP8="${POOLED_FP8:-1}"
    MOE_DECODE_FP8="${MOE_DECODE_FP8:-1}"
    QMMF_HALF_BN="${QMMF_HALF_BN:-1}"
    CHUNK="${CHUNK:-4352}"
    PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
    DFLASH="${DFLASH:-1}"
    DFLASH_MODEL="${DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
    DFLASH_TAP="${DFLASH_TAP:-6}"
    """
)


class ColabServeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.work = self.root / "work"
        self.work.mkdir()
        self.drive = self.root / "drive-root"
        self.drive.mkdir()
        self.recipe = self.work / "recipe"
        (self.recipe / "scripts").mkdir(parents=True)
        (self.recipe / "patches").mkdir(parents=True)
        (self.recipe / "scripts" / "config.sh").write_text(FAKE_UPSTREAM_CONFIG, encoding="utf-8")
        (self.recipe / "patches" / "0001.patch").write_text("# fixture patch\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_serve(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.home),
            "WORK_ROOT": str(self.work),
            "DRIVE_ROOT": str(self.drive),
            "RECIPE_DIR": str(self.recipe),
            "SKIP_RECIPE_GIT": "1",
            "SKIP_HW_CHECK": "1",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(SERVE_SH), *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_defaults_and_secret_redaction_in_dry_run(self) -> None:
        hf_secret = "fixture_hf_token_do_not_leak"
        api_secret = "fixture_tf_key_do_not_leak"
        res = self.run_serve(
            "dry-run",
            extra_env={"HF_TOKEN": hf_secret, "TENSORFOLD_API_KEY": api_secret},
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        out = res.stdout
        self.assertIn("MODEL_PROFILE=qwen38-flash-next\n", out)
        self.assertIn("ABLIT=1\n", out)
        self.assertIn("HOST=127.0.0.1\n", out)
        self.assertIn("PORT=8000\n", out)
        self.assertIn("ZIG_CPU=x86_64_v3\n", out)
        self.assertIn("CUDA_SM=120\n", out)
        self.assertIn("PARALLEL=3\n", out)
        self.assertIn("CONTEXT=262144\n", out)
        self.assertIn("KV_DTYPE=fp8\n", out)
        self.assertIn("ablit-b9ce18a6-c44f5b92", out)
        self.assertIn("HF_TOKEN=<set>\n", out)
        self.assertIn("TENSORFOLD_API_KEY=<set>\n", out)
        self.assertNotIn(hf_secret, out + res.stderr)
        self.assertNotIn(api_secret, out + res.stderr)
        self.assertNotIn("--api-key", out)

    def test_rejects_drive_fuse_hf_cache(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={"HF_TOKEN": "fixture_tok", "HF_CACHE": "/content/drive/MyDrive/hf-cache"},
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Drive FUSE", res.stderr)
        self.assertIn("ablit_view.py", res.stderr)
        self.assertIn("pread", res.stderr)

    def test_ablit_requires_token_unless_sidecar_cached_or_ablit_zero(self) -> None:
        # ABLIT=1 with no token and no cached sidecar fails with actionable repo link.
        res_missing = self.run_serve("dry-run")
        self.assertNotEqual(res_missing.returncode, 0)
        self.assertIn("drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47", res_missing.stderr)

        # ABLIT=0 works with no token and points to stock NVIDIA snapshot.
        res_stock = self.run_serve("dry-run", extra_env={"ABLIT": "0"})
        self.assertEqual(res_stock.returncode, 0, msg=res_stock.stderr)
        self.assertIn("snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300", res_stock.stdout)

        # ABLIT=1 with pre-cached sidecar on Drive succeeds without HF_TOKEN.
        sidecar = self.drive / "ablit" / "c44f5b92ee3d307b82aab1c55f4cc4ae1d440344" / "house-qsa-oproj-mxfp8-L3-47.safetensors"
        sidecar.parent.mkdir(parents=True)
        sidecar.write_bytes(b"sidecar-placeholder")
        res_cached = self.run_serve("dry-run")
        self.assertEqual(res_cached.returncode, 0, msg=res_cached.stderr)
        self.assertIn("ablit-b9ce18a6-c44f5b92", res_cached.stdout)

    def test_rejects_world_readable_drive_token_file(self) -> None:
        tok_file = self.drive / ".hf_token"
        tok_file.write_text("fixture_token\n", encoding="utf-8")
        os.chmod(tok_file, 0o644)
        res = self.run_serve("dry-run")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("0600", res.stderr)

        os.chmod(tok_file, stat.S_IRUSR | stat.S_IWUSR)
        res_ok = self.run_serve("dry-run")
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
        self.assertIn("HF_TOKEN=<set>\n", res_ok.stdout)

    def test_vram_auto_stepdown_and_fail_closed(self) -> None:
        # 94,000 MiB is below 96,845 MiB (3 streams) and above 91,870 MiB (2 streams).
        res_step = self.run_serve(
            "dry-run",
            extra_env={"HF_TOKEN": "fixture_tok", "FREE_MIB_OVERRIDE": "94000"},
        )
        self.assertEqual(res_step.returncode, 0, msg=res_step.stderr)
        self.assertIn("PARALLEL=2\n", res_step.stdout)
        self.assertIn("--parallel 2", res_step.stdout)
        self.assertIn("auto-stepping down to PARALLEL=2", res_step.stderr)

        # 80,000 MiB cannot even fit 2 streams -> fails closed.
        res_low = self.run_serve(
            "dry-run",
            extra_env={"HF_TOKEN": "fixture_tok", "FREE_MIB_OVERRIDE": "80000", "MEM_CHECK": "1"},
        )
        self.assertNotEqual(res_low.returncode, 0)
        self.assertIn("80000 MiB free", res_low.stderr)

    def test_qwen38_rejects_sm90_h100(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "qwen38-flash-next",
                "HF_TOKEN": "fixture_tok",
                "COMPUTE_CAP_OVERRIDE": "9.0",
            },
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("cyber-frost-35b-fp8", res.stderr)


class ColabServeQwen4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.work = self.root / "work"
        self.work.mkdir()
        self.drive = self.root / "drive-root"
        self.drive.mkdir()
        self.recipe = self.work / "recipes" / "qwen4"
        (self.recipe / "scripts").mkdir(parents=True)
        (self.recipe / "scripts" / "config.sh").write_text(FAKE_QWEN4_CONFIG, encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_serve(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.home),
            "WORK_ROOT": str(self.work),
            "DRIVE_ROOT": str(self.drive),
            "RECIPE_DIR": str(self.recipe),
            "SKIP_RECIPE_GIT": "1",
            "SKIP_HW_CHECK": "1",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["/bin/bash", str(SERVE_SH), *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_cyber_frost_h100_dry_run_ungated_and_dflash2(self) -> None:
        for trigger in ({"MODEL_PROFILE": "cyber-frost-35b-fp8"}, {"CYBER": "1"}):
            env = {**trigger, "COMPUTE_CAP_OVERRIDE": "9.0", "FREE_MIB_OVERRIDE": "80000"}
            res = self.run_serve("dry-run", extra_env=env)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            out = res.stdout
            self.assertIn("MODEL_PROFILE=cyber-frost-35b-fp8\n", out)
            self.assertIn("RECIPE_FAMILY=qwen4\n", out)
            self.assertIn("CYBER=1\n", out)
            self.assertIn("MODEL_ID=Blackfrost-AI/Cyber-Frost-35B-FP8\n", out)
            self.assertIn("SERVED_NAME=Cyber-Frost-35B-FP8\n", out)
            self.assertIn("CUDA_SM=90\n", out)
            self.assertIn("PARALLEL=8\n", out)
            self.assertIn("DECODE_GRAPH=0\n", out)
            self.assertIn("HF_TOKEN=<unset>\n", out)
            self.assertIn("--backend cuda", out)
            self.assertIn("--drafter ", out)
            self.assertIn("/dflash2", out)

    def test_cyber_frost_g4_sm120_scales_parallel_to_12(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber",
                "COMPUTE_CAP_OVERRIDE": "12.0",
                "FREE_MIB_OVERRIDE": "95000",
            },
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("CUDA_SM=120\n", res.stdout)
        self.assertIn("PARALLEL=12\n", res.stdout)

    def test_stock_qwen4_fp8_profile(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "qwen4-35b-fp8",
                "COMPUTE_CAP_OVERRIDE": "9.0",
                "FREE_MIB_OVERRIDE": "80000",
            },
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("CYBER=0\n", res.stdout)
        self.assertIn("MODEL_ID=Qwen/Qwen4-35B-A3B-FP8\n", res.stdout)
        self.assertIn("SERVED_NAME=Qwen4-35B-FP8\n", res.stdout)
        self.assertIn("DFLASH_MODEL=RadixArk/Qwen4-35B-A3B-Dflash2\n", res.stdout)
        self.assertIn("models--RadixArk--Qwen4-35B-A3B-Dflash2", res.stdout)

    def test_qwen4_th_fp8_profile(self) -> None:
        for trigger in (
            {"MODEL_PROFILE": "qwen4-th-fp8"},
            {"MODEL_PROFILE": "qwen4-th"},
            {"MODEL_PROFILE": "th"},
        ):
            env = {**trigger, "COMPUTE_CAP_OVERRIDE": "9.0", "FREE_MIB_OVERRIDE": "80000"}
            res = self.run_serve("dry-run", extra_env=env)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            out = res.stdout
            self.assertIn("MODEL_PROFILE=qwen4-th-fp8\n", out)
            self.assertIn("RECIPE_FAMILY=qwen4\n", out)
            self.assertIn("CYBER=0\n", out)
            self.assertIn("MODEL_ID=9meo/Qwen4-35B-A3B-TH-FP8\n", out)
            self.assertIn("SERVED_NAME=Qwen4-35B-TH-FP8\n", out)
            self.assertIn(
                "MODEL_REVISION=d733c54f3393eb6d22518c79962630e02f46d8bf\n", out
            )
            self.assertIn("DFLASH_MODEL=RadixArk/Qwen4-35B-A3B-Dflash2\n", out)
            self.assertIn("models--RadixArk--Qwen4-35B-A3B-Dflash2", out)

    def test_qwen4_th_rejects_a100_sm80(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "qwen4-th-fp8",
                "COMPUTE_CAP_OVERRIDE": "8.0",
                "FREE_MIB_OVERRIDE": "80000",
            },
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("FP8 tensor cores", res.stderr)

    def test_qwen4_rejects_a100_sm80_and_l4_24gb(self) -> None:
        res_a100 = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber-frost-35b-fp8",
                "COMPUTE_CAP_OVERRIDE": "8.0",
                "FREE_MIB_OVERRIDE": "80000",
            },
        )
        self.assertNotEqual(res_a100.returncode, 0)
        self.assertIn("FP8 tensor cores", res_a100.stderr)

        res_l4 = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber-frost-35b-fp8",
                "COMPUTE_CAP_OVERRIDE": "8.9",
                "FREE_MIB_OVERRIDE": "23000",
            },
        )
        self.assertNotEqual(res_l4.returncode, 0)
        self.assertIn("23000 MiB free", res_l4.stderr)


class ColabServeExl3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.work = self.root / "work"
        self.work.mkdir()
        self.drive = self.root / "drive-root"
        self.drive.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_serve(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.home),
            "WORK_ROOT": str(self.work),
            "DRIVE_ROOT": str(self.drive),
            "SKIP_HW_CHECK": "1",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["/bin/bash", str(SERVE_SH), *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_cyber_auto_selects_exl3_24gb_on_a100_80gb_and_40gb(self) -> None:
        res_80 = self.run_serve(
            "dry-run",
            extra_env={
                "CYBER": "1",
                "COMPUTE_CAP_OVERRIDE": "8.0",
                "FREE_MIB_OVERRIDE": "79000",
            },
        )
        self.assertEqual(res_80.returncode, 0, msg=res_80.stderr)
        out = res_80.stdout
        self.assertIn("MODEL_PROFILE=cyber-frost-35b-exl3\n", out)
        self.assertIn("RECIPE_FAMILY=exl3\n", out)
        self.assertIn("EXL3_TIER=24GB\n", out)
        self.assertIn("MODEL_ID=Mia-AiLab/Cyber-Frost-35B-EXL3-24GB\n", out)
        self.assertIn("MODEL_REVISION=a6926b7e733dc832dd752a706078f3545ac72f99\n", out)
        self.assertIn("SERVED_NAME=Cyber-Frost-35B-EXL3\n", out)
        self.assertIn("CONTEXT=524288\n", out)
        self.assertIn("EXL3_CACHE_QUANT=4\n", out)
        self.assertIn("-cq 4", out)
        self.assertIn("exl3_gateway.py", out)

        res_40 = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber",
                "COMPUTE_CAP_OVERRIDE": "8.0",
                "FREE_MIB_OVERRIDE": "39500",
            },
        )
        self.assertEqual(res_40.returncode, 0, msg=res_40.stderr)
        self.assertIn("EXL3_TIER=24GB\n", res_40.stdout)
        self.assertIn("CONTEXT=262144\n", res_40.stdout)

    def test_cyber_auto_selects_exl3_3_5bpw_on_l4_24gb(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "CYBER": "1",
                "COMPUTE_CAP_OVERRIDE": "8.9",
                "FREE_MIB_OVERRIDE": "22500",
            },
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        out = res.stdout
        self.assertIn("MODEL_PROFILE=cyber-frost-35b-exl3\n", out)
        self.assertIn("EXL3_TIER=3.5bpw\n", out)
        self.assertIn("MODEL_ID=Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw\n", out)
        self.assertIn("MODEL_REVISION=297ce0b3b9ee94b34f59fe441c65da8cc33548f6\n", out)
        self.assertIn("CONTEXT=131072\n", out)

    def test_qwen4_auto_selects_exl3_2_0bpw_on_t4_16gb(self) -> None:
        res = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "qwen4",
                "COMPUTE_CAP_OVERRIDE": "7.5",
                "FREE_MIB_OVERRIDE": "15000",
            },
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        out = res.stdout
        self.assertIn("MODEL_PROFILE=qwen4-35b-exl3\n", out)
        self.assertIn("EXL3_TIER=2.0bpw\n", out)
        self.assertIn("MODEL_ID=Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw\n", out)
        self.assertIn("MODEL_REVISION=6d9443886679227410c938d8654bedc0a6cfd12c\n", out)
        self.assertIn("SERVED_NAME=Qwen4-35B-EXL3\n", out)
        self.assertIn("CONTEXT=65536\n", out)

    def test_exl3_rejects_non_integer_cache_quant_and_aligns_context(self) -> None:
        res_bad = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber-frost-35b-exl3",
                "EXL3_CACHE_QUANT": "fp8",
            },
        )
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertIn("integer bitrates", res_bad.stderr)

        res_align = self.run_serve(
            "dry-run",
            extra_env={
                "MODEL_PROFILE": "cyber-frost-35b-exl3",
                "CONTEXT": "131000",
                "EXL3_CACHE_QUANT": "8,4",
            },
        )
        self.assertEqual(res_align.returncode, 0, msg=res_align.stderr)
        self.assertIn("CONTEXT=130816\n", res_align.stdout)
        self.assertIn("EXL3_CACHE_QUANT=8,4\n", res_align.stdout)
        dry_line = next(ln for ln in res_align.stdout.splitlines() if ln.startswith("[dry-run] "))
        argv = shlex.split(dry_line.removeprefix("[dry-run] "))
        self.assertEqual(argv[argv.index("-cq") + 1], "8,4")
        self.assertEqual(argv[argv.index("-cs") + 1], "130816")

    def test_exl3_wheel_sha256_pinning_and_tamper_rejection(self) -> None:
        # 1. Verify pinned digest lookup succeeds for known v1.7.0 wheel and fails for unknown wheel.
        whl = "exllamav3-1.7.0+cu128.torch2.10.0-cp313-cp313-linux_x86_64.whl"
        lookup_ok = subprocess.run(
            [
                "/bin/bash",
                "-c",
                f'eval "$(sed -n "/^lookup_exl3_wheel_sha256()/,/^}}/p" "{SERVE_SH}")"; lookup_exl3_wheel_sha256 "{whl}"',
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(lookup_ok.returncode, 0, msg=lookup_ok.stderr)
        self.assertEqual(
            lookup_ok.stdout.strip(),
            "eab59d286d3053547197a338423cf6c64afb39cf30b5c955952395e731a15d50",
        )

        # 2. Exercise real ensure_exl3_runtime verification logic: corrupted Drive cache is discarded,
        #    and tampered upstream download fails closed without installing or leaving .tmp behind.
        wheels_dir = self.work / "wheels"
        wheels_dir.mkdir(parents=True)
        (wheels_dir / whl).write_bytes(b"corrupted-drive-cache")
        script = textwrap.dedent(
            f"""\
            set -euo pipefail
            WORK_ROOT={shlex.quote(str(self.work))}
            DRIVE_ROOT={shlex.quote(str(self.drive))}
            EXLLAMAV3_VERSION=1.7.0
            eval "$(sed -n '/^restore_loggers()/,/^}}/p' {shlex.quote(str(SERVE_SH))})"
            restore_loggers
            eval "$(sed -n '/^sha256_tool()/,/^}}/p' {shlex.quote(str(SERVE_SH))})"
            eval "$(sed -n '/^drive_mounted()/,/^}}/p' {shlex.quote(str(SERVE_SH))})"
            eval "$(sed -n '/^lookup_exl3_wheel_sha256()/,/^}}/p' {shlex.quote(str(SERVE_SH))})"
            eval "$(sed -n '/^ensure_exl3_runtime()/,/^}}/p' {shlex.quote(str(SERVE_SH))})"
            uname() {{ echo x86_64; }}
            ensure_exl3_kit() {{ :; }}
            match_exl3_wheel_for_python() {{ echo {shlex.quote(whl)}; }}
            python3() {{ return 1; }}
            curl() {{
              local out=""
              while [[ $# -gt 0 ]]; do
                if [[ "$1" == "-o" ]]; then out="$2"; shift 2; continue; fi
                shift
              done
              printf 'tampered-wheel-payload' > "$out"
            }}
            ensure_exl3_runtime
            """
        )
        res_tamper = subprocess.run(
            ["/bin/bash", "-c", script],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(res_tamper.returncode, 0)
        self.assertIn("failed SHA-256 verification", res_tamper.stderr)
        self.assertIn("SHA-256 mismatch", res_tamper.stderr)
        self.assertFalse((wheels_dir / whl).exists())
        self.assertFalse((wheels_dir / f"{whl}.tmp").exists())

    def test_serve_mode_fails_closed_without_api_key(self) -> None:
        # Running serve mode with no TENSORFOLD_API_KEY must fail fast before downloading/installing anything.
        res = self.run_serve(
            "serve",
            extra_env={
                "MODEL_PROFILE": "cyber-frost-35b-exl3",
                "FREE_MIB_OVERRIDE": "39500",
            },
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("TENSORFOLD_API_KEY must be non-empty", res.stderr)


class OperateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        (self.home / ".ssh").mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_operate(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {"PATH": os.environ["PATH"], "HOME": str(self.home)}
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["/bin/bash", str(OPERATE_SH), *args],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_rejects_unrecognized_gpu_string(self) -> None:
        res = self.run_operate("plan", extra_env={"COLAB_GPU": "RTX6000"})
        self.assertEqual(res.returncode, 2)
        self.assertIn("A100", res.stderr)

    def test_profile_and_gpu_validation_guards(self) -> None:
        res_q38_h100 = self.run_operate(
            "plan",
            extra_env={"MODEL_PROFILE": "qwen38-flash-next", "COLAB_GPU": "H100"},
        )
        self.assertEqual(res_q38_h100.returncode, 2)
        self.assertIn("cyber-frost-35b-fp8", res_q38_h100.stderr)

        # Strict FP8 profile rejects A100/L4 fail-closed.
        res_fp8_a100 = self.run_operate(
            "--profile",
            "cyber-frost-35b-fp8",
            "plan",
            extra_env={"COLAB_GPU": "A100"},
        )
        self.assertEqual(res_fp8_a100.returncode, 2)
        self.assertIn("H100 or G4", res_fp8_a100.stderr)

        # Thai FP8 profile is strict H100/G4 like the other FP8 profiles.
        res_th_a100 = self.run_operate(
            "--profile",
            "qwen4-th-fp8",
            "plan",
            extra_env={"COLAB_GPU": "A100"},
        )
        self.assertEqual(res_th_a100.returncode, 2)
        self.assertIn("H100 or G4", res_th_a100.stderr)

        res_th_g4 = self.run_operate(
            "--profile",
            "qwen4-th",
            "plan",
            extra_env={"COLAB_GPU": "G4"},
        )
        self.assertEqual(res_th_g4.returncode, 0, msg=res_th_g4.stderr)
        self.assertIn("GPU waterfall: G4", res_th_g4.stdout)

        # Flexible cyber profile accepts A100 and L4 via automatic EXL3 routing.
        res_cyber_l4 = self.run_operate(
            "--profile",
            "cyber",
            "plan",
            extra_env={"COLAB_GPU": "L4"},
        )
        self.assertEqual(res_cyber_l4.returncode, 0, msg=res_cyber_l4.stderr)
        self.assertIn("GPU waterfall: L4", res_cyber_l4.stdout)

        res_g4_hm = self.run_operate(
            "plan",
            extra_env={"COLAB_GPU": "G4", "COLAB_HIGH_MEM": "1"},
        )
        self.assertEqual(res_g4_hm.returncode, 2)
        self.assertIn("HTTP 400", res_g4_hm.stderr)

    def test_print_ssh_config_accepts_ed25519_and_rejects_rsa(self) -> None:
        ed_priv = self.home / ".ssh" / "id_ed25519"
        ed_pub = self.home / ".ssh" / "id_ed25519.pub"
        ed_priv.write_text("PRIVATE\n", encoding="utf-8")
        ed_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyFixture operator@host\n", encoding="utf-8")

        res = self.run_operate(
            "print-ssh-config",
            extra_env={"COLAB_BIN_OVERRIDE": "/usr/local/bin/colab"},
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        out = res.stdout
        self.assertIn("Host colab-cyber\n", out)
        self.assertIn(
            f"ProxyCommand /usr/local/bin/colab ssh --proxy-mode -s llm --gpu H100 -i {ed_priv}",
            out,
        )
        self.assertIn("Host colab-g4\n", out)
        self.assertIn("LocalForward 127.0.0.1:8000 127.0.0.1:8000", out)
        self.assertIn("ExitOnForwardFailure yes", out)
        self.assertIn("ControlMaster auto", out)
        self.assertIn("Host colab-cyber-rm\n", out)
        self.assertIn("--rm", out)

        # Verify isolated ADC prefixes ProxyCommand with /usr/bin/env GOOGLE_APPLICATION_CREDENTIALS=...
        adc_file = self.home / ".config" / "colab-cli" / "gcloud" / "application_default_credentials.json"
        adc_file.parent.mkdir(parents=True)
        adc_file.write_text("{}\n", encoding="utf-8")
        res_adc = self.run_operate(
            "print-ssh-config",
            extra_env={"COLAB_BIN_OVERRIDE": "/usr/local/bin/colab"},
        )
        self.assertEqual(res_adc.returncode, 0, msg=res_adc.stderr)
        self.assertIn(
            f"ProxyCommand /usr/bin/env GOOGLE_APPLICATION_CREDENTIALS={adc_file} /usr/local/bin/colab --auth=adc ssh --proxy-mode",
            res_adc.stdout,
        )
        adc_file.unlink()

        rsa_pub = self.home / ".ssh" / "id_rsa.pub"
        rsa_pub.write_text("ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQTestKeyFixture operator@host\n", encoding="utf-8")
        res_rsa = self.run_operate(
            "print-ssh-config",
            extra_env={
                "COLAB_BIN_OVERRIDE": "/usr/local/bin/colab",
                "COLAB_SSH_KEY": str(rsa_pub),
            },
        )
        self.assertEqual(res_rsa.returncode, 2)
        self.assertIn("ed25519", res_rsa.stderr)

    def test_print_claude_hook_is_valid_json(self) -> None:
        res = self.run_operate("print-claude-hook")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        data = json.loads(res.stdout)
        self.assertIn("hooks", data)
        self.assertIn("Stop", data["hooks"])
        cmd = data["hooks"]["Stop"][0]["hooks"][0]["command"]
        self.assertIn("colab --auth=adc sessions", cmd)
        self.assertIn("else OUT=$(colab sessions", cmd)

    def test_install_skill_and_colab_cmd_with_empty_optional_args(self) -> None:
        stub = self.root / "stub-colab"
        stub.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  skill) printf -- '---\\nname: colab-operator\\n---\\n# Stub Skill\\n' ;;\n"
            "  stop) exit 0 ;;\n"
            "  sessions) printf 'No active sessions.\\n' ;;\n"
            "  *) exit 0 ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        os.chmod(stub, 0o755)
        res = self.run_operate("install-skill", "all", extra_env={"COLAB_BIN_OVERRIDE": str(stub)})
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        for rel in (".claude", ".codex", ".agents"):
            skill_path = self.home / rel / "skills" / "colab-operator" / "SKILL.md"
            self.assertTrue(skill_path.is_file(), msg=f"missing {skill_path}")
            self.assertIn("name: colab-operator", skill_path.read_text(encoding="utf-8"))

        # Also exercise colab_cmd() under /bin/bash (3.2 on macOS) with empty AUTH_MODE/COLAB_CONFIG.
        res_down = self.run_operate("down", extra_env={"COLAB_BIN_OVERRIDE": str(stub)})
        self.assertEqual(res_down.returncode, 0, msg=res_down.stderr)
        self.assertIn("Verified zero remaining 'llm' runtime.", res_down.stdout)

    def test_up_waterfall_avoids_g4_high_mem_and_falls_back_to_h100(self) -> None:
        ed_priv = self.home / ".ssh" / "id_ed25519"
        ed_pub = self.home / ".ssh" / "id_ed25519.pub"
        ed_priv.write_text("PRIVATE\n", encoding="utf-8")
        ed_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyFixture operator@host\n", encoding="utf-8")

        calls_log = self.root / "colab-calls.log"
        stub = self.root / "stub-colab-503"
        stub.write_text(
            "#!/bin/sh\n"
            f'printf "retries=%s|%s\\n" "${{COLAB_CLI_ASSIGN_RETRIES:-unset}}" "$*" >> "{calls_log}"\n'
            'case "$1" in\n'
            '  usage) printf "Current balance: 5000.00 compute units\\n" ;;\n'
            '  sessions) printf "[colab] No active sessions found on server.\\n" ;;\n'
            '  new) printf "[colab] Backend returned HTTP 503 while allocating.\\n" >&2; exit 1 ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        os.chmod(stub, 0o755)

        # 1. Default cyber waterfall tries H100 -> G4 -> A100 (--high-mem -> standard) -> L4
        #    with COLAB_CLI_ASSIGN_RETRIES=0 and NEVER sends --high-mem on G4/H100/L4.
        res = self.run_operate(
            "up",
            extra_env={
                "COLAB_BIN_OVERRIDE": str(stub),
                "COLAB_HIGH_MEM": "auto",
                "COLAB_WAIT_MINUTES": "0",
            },
        )
        self.assertNotEqual(res.returncode, 0)
        calls = calls_log.read_text(encoding="utf-8").splitlines()
        new_calls = [c for c in calls if "|new " in c]
        self.assertEqual(
            new_calls,
            [
                "retries=0|new -s llm --gpu H100",
                "retries=0|new -s llm --gpu G4",
                "retries=0|new -s llm --gpu A100 --high-mem",
                "retries=0|new -s llm --gpu A100",
                "retries=0|new -s llm --gpu L4",
            ],
        )
        self.assertIn("COLAB_WAIT_MINUTES=20", res.stderr)
        self.assertIn("HTTP 503", res.stderr)

        # 2. --profile auto tries G4 -> H100 -> A100 (--high-mem -> standard) -> L4 with retries=0.
        calls_log.unlink()
        res_auto = self.run_operate(
            "--profile",
            "auto",
            "up",
            extra_env={
                "COLAB_BIN_OVERRIDE": str(stub),
                "COLAB_WAIT_MINUTES": "0",
            },
        )
        self.assertNotEqual(res_auto.returncode, 0)
        auto_new = [c for c in calls_log.read_text(encoding="utf-8").splitlines() if "|new " in c]
        self.assertEqual(
            auto_new,
            [
                "retries=0|new -s llm --gpu G4",
                "retries=0|new -s llm --gpu H100",
                "retries=0|new -s llm --gpu A100 --high-mem",
                "retries=0|new -s llm --gpu A100",
                "retries=0|new -s llm --gpu L4",
            ],
        )

        # 3. A100 with COLAB_HIGH_MEM=auto tries --high-mem first, then falls back to standard A100 (40 GB).
        calls_log.unlink()
        res_a100 = self.run_operate(
            "up",
            extra_env={
                "COLAB_BIN_OVERRIDE": str(stub),
                "COLAB_GPU": "A100",
                "COLAB_HIGH_MEM": "auto",
                "COLAB_WAIT_MINUTES": "0",
            },
        )
        self.assertNotEqual(res_a100.returncode, 0)
        a100_new = [c for c in calls_log.read_text(encoding="utf-8").splitlines() if "|new " in c]
        self.assertEqual(
            a100_new,
            [
                "retries=0|new -s llm --gpu A100 --high-mem",
                "retries=0|new -s llm --gpu A100",
            ],
        )

    def test_down_warns_on_remaining_orphan_session(self) -> None:
        stub = self.root / "stub-colab-orphan"
        stub.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  stop) exit 0 ;;\n'
            '  sessions) printf "[?] gpu-g4-orphan-123 | Hardware: G4 | Shape: Standard | Variant: GPU\\n" ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        os.chmod(stub, 0o755)
        res = self.run_operate("down", extra_env={"COLAB_BIN_OVERRIDE": str(stub)})
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("Unindexed orphan [?] Colab runtime(s)", res.stderr)

    def test_up_completes_env_pipe_tmux_and_tunnel_when_optional_vars_unset(self) -> None:
        ed_priv = self.home / ".ssh" / "id_ed25519"
        ed_pub = self.home / ".ssh" / "id_ed25519.pub"
        ed_priv.write_text("PRIVATE\n", encoding="utf-8")
        ed_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyFixture operator@host\n", encoding="utf-8")

        fake_bin = self.root / "fake-bin"
        fake_bin.mkdir()
        captured_env = self.root / "captured.env"
        ssh_cmds = self.root / "ssh-cmds.log"
        tunnel_flag = self.root / "tunnel.open"

        stub_colab = fake_bin / "colab"
        stub_colab.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  usage) printf "Current balance: 5000.00 compute units\\n" ;;\n'
            '  sessions) printf "[llm] gpu-a100-test | Hardware: A100 | Shape: Standard | Variant: GPU\\n" ;;\n'
            '  ssh)\n'
            '    shift\n'
            '    cmd="$*"\n'
            f'    printf "%s\\n" "$cmd" >> "{ssh_cmds}"\n'
            '    case "$cmd" in\n'
            f'      *"/run/.colab-cyber.env.tmp."*) cat > "{captured_env}" ;;\n'
            '      *"/content/colab-cyber/.serve.sh.tmp."* | *"/content/colab-cyber/.exl3_gateway.py.tmp."*) cat > /dev/null ;;\n'
            '    esac\n'
            '    exit 0\n'
            '    ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        os.chmod(stub_colab, 0o755)

        stub_ssh = fake_bin / "ssh"
        stub_ssh.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  *"-G "*) printf "proxycommand colab ssh --proxy-mode -s llm\\n"; exit 0 ;;\n'
            f'  *"-O check"*) test -f "{tunnel_flag}"; exit $? ;;\n'
            f'  *"-fN"*) touch "{tunnel_flag}"; exit 0 ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        os.chmod(stub_ssh, 0o755)

        stub_curl = fake_bin / "curl"
        stub_curl.write_text(
            "#!/bin/sh\n"
            'printf \'{"ok": true, "context_length": 262144}\\n\'\n'
            'exit 0\n',
            encoding="utf-8",
        )
        os.chmod(stub_curl, 0o755)

        res = self.run_operate(
            "up",
            extra_env={
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "COLAB_BIN_OVERRIDE": str(stub_colab),
                "CYBER": "1",
                "WAIT_TIMEOUT": "10",
            },
        )
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        api_key_file = self.home / ".config" / "colab-cyber" / "api_key"
        self.assertTrue(api_key_file.is_file())
        self.assertEqual(stat.S_IMODE(api_key_file.stat().st_mode), 0o600)
        generated_key = api_key_file.read_text(encoding="utf-8").strip()
        self.assertGreaterEqual(len(generated_key), 32)
        env_text = captured_env.read_text(encoding="utf-8")
        self.assertIn("MODEL_PROFILE=cyber-frost-35b-exl3", env_text)
        self.assertIn(f"TENSORFOLD_API_KEY={generated_key}", env_text)
        self.assertIn("Ensuring tmux session 'colab-cyber' is running on VM", res.stdout)
        self.assertIn("Opening multiplexed SSH tunnel", res.stdout)
        self.assertIn("READY: http://127.0.0.1:8000/v1", res.stdout)
        ssh_log = ssh_cmds.read_text(encoding="utf-8")
        self.assertIn('mv -f "$tmp" /content/colab-cyber/serve.sh', ssh_log)
        self.assertIn('mv -f "$tmp" /content/colab-cyber/exl3_gateway.py', ssh_log)
        self.assertIn('mv -f "$tmp" /run/colab-cyber.env', ssh_log)
        self.assertIn("chmod 0700 /run/colab-cyber", ssh_log)
        self.assertNotIn("/content/drive/MyDrive/colab-cyber/", ssh_log)
        self.assertIn("rm -f /run/colab-cyber.env", ssh_log)
        self.assertIn("/run/colab-cyber/serve.log", ssh_log)
        self.assertIn("tmux new-session -d -s colab-cyber", ssh_log)
        self.assertTrue(tunnel_flag.is_file())

        # Negative control 1: /health 200 but /v1/models 401 (stale rotated key in tmux) must fail closed.
        stub_curl.write_text(
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  */health*) printf \'{"ok": true, "context_length": 262144}\\n\'; exit 0 ;;\n'
            '  */v1/models*) exit 22 ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        res_stale_key = self.run_operate(
            "up",
            extra_env={
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "COLAB_BIN_OVERRIDE": str(stub_colab),
                "CYBER": "1",
                "WAIT_TIMEOUT": "10",
            },
        )
        self.assertNotEqual(res_stale_key.returncode, 0)
        self.assertIn("--restart", res_stale_key.stderr)

        # Negative control 2: world-readable API key file must fail closed.
        os.chmod(api_key_file, 0o644)
        res_bad_mode = self.run_operate(
            "up",
            extra_env={
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "COLAB_BIN_OVERRIDE": str(stub_colab),
                "CYBER": "1",
                "WAIT_TIMEOUT": "10",
            },
        )
        self.assertNotEqual(res_bad_mode.returncode, 0)
        self.assertIn("mode 0600", res_bad_mode.stderr)


class Exl3GatewayTests(unittest.TestCase):
    def test_auth_allows_health_and_enforces_bearer_or_x_api_key(self) -> None:
        key = "fixture-secret-key"
        self.assertTrue(exl3_gateway.is_authorized("/health", {}, key))
        self.assertFalse(exl3_gateway.is_authorized("/v1/chat/completions", {}, key))
        self.assertFalse(
            exl3_gateway.is_authorized(
                "/v1/chat/completions",
                {"Authorization": "Bearer wrong-key"},
                key,
            )
        )
        self.assertFalse(
            exl3_gateway.is_authorized(
                "/v1/messages",
                {"x-api-key": "wrong-key"},
                key,
            )
        )
        self.assertTrue(
            exl3_gateway.is_authorized(
                "/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                key,
            )
        )
        self.assertTrue(
            exl3_gateway.is_authorized(
                "/v1/messages",
                {"X-API-Key": key},
                key,
            )
        )
        # Empty expected_key must fail closed unless allow_empty_key=True.
        self.assertFalse(
            exl3_gateway.is_authorized(
                "/v1/messages",
                {"X-API-Key": "anything"},
                "",
            )
        )
        self.assertTrue(
            exl3_gateway.is_authorized(
                "/v1/messages",
                {},
                "",
                allow_empty_key=True,
            )
        )
        # Browser cross-origin requests must be rejected even with a valid key or on /health.
        self.assertTrue(exl3_gateway.has_disallowed_browser_origin({"Origin": "https://evil.example"}))
        self.assertTrue(exl3_gateway.has_disallowed_browser_origin({"Origin": "http://localhost:3000"}))
        self.assertTrue(exl3_gateway.has_disallowed_browser_origin({"Origin": "null"}))
        self.assertTrue(exl3_gateway.has_disallowed_browser_origin({"Sec-Fetch-Site": "cross-site"}))
        self.assertFalse(exl3_gateway.has_disallowed_browser_origin({}))
        self.assertFalse(exl3_gateway.has_disallowed_browser_origin({"Origin": "vscode-webview://1234"}))
        self.assertFalse(
            exl3_gateway.is_authorized(
                "/v1/messages",
                {"X-API-Key": key, "Origin": "https://evil.example"},
                key,
            )
        )
        self.assertFalse(
            exl3_gateway.is_authorized(
                "/health",
                {"Origin": "https://evil.example"},
                key,
            )
        )

    def test_normalize_messages_preserves_tool_call_id(self) -> None:
        raw = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": "lookup_ticket", "arguments": '{"ticket_id":"TCK-42"}'},
                    }
                ],
            }
        ]
        norm = exl3_gateway.normalize_messages_preserve_id(raw)
        call = norm[0]["tool_calls"][0]
        self.assertEqual(call["id"], "call_abc123")
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "lookup_ticket")
        self.assertEqual(call["function"]["arguments"], {"ticket_id": "TCK-42"})

    def test_anthropic_to_openai_request_translates_tools_images_and_thinking(self) -> None:
        body = {
            "model": "Cyber-Frost-35B-EXL3",
            "max_tokens": 1024,
            "temperature": 0,
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "disabled"},
            "tools": [
                {
                    "name": "lookup_ticket",
                    "description": "Look up ticket",
                    "input_schema": {
                        "type": "object",
                        "properties": {"ticket_id": {"type": "string"}},
                    },
                }
            ],
            "tool_choice": {"type": "any"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "checking"},
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup_ticket", "input": {"ticket_id": "TCK-9"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "status=open"},
                        {"type": "text", "text": "Summarize."},
                    ],
                },
            ],
        }
        oai, err = exl3_gateway.anthropic_to_openai_request(body, default_model="Cyber-Frost-35B-EXL3")
        self.assertIsNone(err)
        assert oai is not None
        self.assertEqual(oai["model"], "Cyber-Frost-35B-EXL3")
        self.assertEqual(oai["tool_choice"], "required")
        self.assertEqual(oai["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(oai["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(oai["messages"][1]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA")
        self.assertEqual(oai["messages"][2]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(oai["messages"][3], {"role": "tool", "tool_call_id": "toolu_1", "content": "status=open"})
        self.assertEqual(oai["messages"][4], {"role": "user", "content": "Summarize."})

    def test_openai_to_anthropic_response_and_sse_framing(self) -> None:
        resp = exl3_gateway.openai_to_anthropic_response(
            model="Cyber-Frost-35B-EXL3",
            reasoning="step by step",
            content="Running tool.",
            tool_calls=[
                {
                    "id": "call_7",
                    "type": "function",
                    "function": {"name": "lookup_ticket", "arguments": '{"ticket_id":"TCK-7"}'},
                }
            ],
            finish_reason="tool_calls",
            prompt_tokens=120,
            completion_tokens=45,
            msg_id="msg_test123",
        )
        self.assertEqual(resp["id"], "msg_test123")
        self.assertEqual(resp["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in resp["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(resp["content"][2]["input"], {"ticket_id": "TCK-7"})

        frames = exl3_gateway.format_anthropic_sse_events(resp)
        events = [f.splitlines()[0].split(": ", 1)[1] for f in frames]
        self.assertEqual(events[0], "message_start")
        self.assertEqual(events[-2], "message_delta")
        self.assertEqual(events[-1], "message_stop")
        self.assertIn("thinking_delta", "".join(frames))
        self.assertIn("signature_delta", "".join(frames))
        self.assertIn("text_delta", "".join(frames))
        self.assertIn("input_json_delta", "".join(frames))
        self.assertEqual(resp["content"][0]["signature"], "")
        self.assertEqual(resp["usage"]["cache_read_input_tokens"], 0)
        self.assertEqual(resp["usage"]["cache_creation_input_tokens"], 0)

    def test_claude_code_system_messages_effort_tool_reference_and_server_tools(self) -> None:
        body = {
            "model": "Cyber-Frost-35B-EXL3",
            "max_tokens": 2048,
            "system": [
                {"type": "text", "text": "System A", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "System B"},
            ],
            "output_config": {"effort": "max"},
            "thinking": {"type": "adaptive"},
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {
                    "type": "custom",
                    "name": "Read",
                    "description": "Read a file",
                    "defer_loading": True,
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            ],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "text", "text": "<system-reminder>stay brief</system-reminder>"}]},
                {"role": "developer", "content": "dev rule"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan step", "signature": ""},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "tool_use", "id": "toolu_r1", "name": "Read", "input": {"path": "a.txt"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_r1",
                            "content": [{"type": "tool_reference", "tool_name": "Read"}],
                        }
                    ],
                },
            ],
        }
        oai, err = exl3_gateway.anthropic_to_openai_request(body, default_model="Cyber-Frost-35B-EXL3")
        self.assertIsNone(err)
        assert oai is not None
        self.assertEqual(oai["reasoning_effort"], "xhigh")
        self.assertEqual(oai["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(len(oai["tools"]), 1)
        self.assertEqual(oai["tools"][0]["function"]["name"], "Read")
        self.assertEqual(oai["messages"][0], {"role": "system", "content": "System A\n\nSystem B"})
        self.assertEqual(oai["messages"][2], {"role": "system", "content": "<system-reminder>stay brief</system-reminder>"})
        self.assertEqual(oai["messages"][3], {"role": "system", "content": "dev rule"})
        self.assertEqual(oai["messages"][4]["reasoning_content"], "plan step")
        self.assertEqual(oai["messages"][5], {"role": "tool", "tool_call_id": "toolu_r1", "content": "Tool loaded: Read"})

        # thinking=disabled must override output_config.effort=high to avoid Qwen4 template conflict.
        oai_off, err_off = exl3_gateway.anthropic_to_openai_request(
            {
                "model": "Cyber-Frost-35B-EXL3",
                "max_tokens": 128,
                "output_config": {"effort": "high"},
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hi"}],
            },
            default_model="Cyber-Frost-35B-EXL3",
        )
        self.assertIsNone(err_off)
        assert oai_off is not None
        self.assertEqual(oai_off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(oai_off["reasoning_effort"], "none")

    def test_exllamav3_hotfixes_noop_offline_and_patches_gated_residual_stub(self) -> None:
        # Without exllamav3 installed locally, _apply_exllamav3_hotfixes returns cleanly.
        self.assertEqual(exl3_gateway._apply_exllamav3_hotfixes(), [])

        class _Base:
            def load(self, device: object, **kwargs: object) -> None:
                self.base_loaded = device

        class _StubGR(_Base):
            def __init__(self, cfg: object, key: str) -> None:
                self.config = cfg
                self.key = key
                self.use_combine = False

            def _prepare(self, down: object, up: object, inject: object, keep: bool) -> None:
                self.prepared = (down, up, inject, keep)

        class _StubSTC:
            def has_tensor(self, name: str) -> bool:
                return name.endswith(".weight")

            def has_tensor_group(self, prefix: str, groups: list[object]) -> bool:
                return False

            def get_tensor(self, name: str, device: object, **kwargs: object) -> str:
                return f"tensor:{name}@{device}"

        class _StubCfg:
            stc = _StubSTC()

        self.assertTrue(exl3_gateway._patch_gated_residual_cls(_StubGR, object(), object()))
        # Second call is a no-op once _load_proj_weight exists.
        self.assertFalse(exl3_gateway._patch_gated_residual_cls(_StubGR, object(), object()))
        inst = _StubGR(_StubCfg(), "site")
        inst.load("cuda:0")
        self.assertEqual(inst.prepared[0], "tensor:site.input_mix_weight_down.weight@cuda:0")
        self.assertEqual(inst.prepared[1], "tensor:site.input_mix_weight_up.weight@cuda:0")


class ColabcccAndRunShTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        (self.home / ".ssh").mkdir(parents=True)
        self.fake_bin = self.root / "fake-bin"
        self.fake_bin.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_exec(self, path: Path, content: str) -> Path:
        path.write_text(content, encoding="utf-8")
        os.chmod(path, 0o755)
        return path

    def test_colabccc_health_error_and_live_env_discovery(self) -> None:
        claude_log = self.root / "claude-env.json"
        stub_claude = self._write_exec(
            self.fake_bin / "claude",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            f"with open({str(claude_log)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'env': dict(os.environ)}, f)\n",
        )
        stub_curl_down = self._write_exec(
            self.fake_bin / "curl",
            "#!/bin/sh\nexit 7\n",
        )

        # 1. Unreachable /health prints actionable ./run.sh guidance.
        res_down = subprocess.run(
            ["/bin/bash", str(COLABCCC_BIN)],
            env={
                "PATH": f"{self.fake_bin}:{os.environ['PATH']}",
                "HOME": str(self.home),
                "CLAUDE_BIN_OVERRIDE": str(stub_claude),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_down.returncode, 1)
        self.assertIn("./run.sh", res_down.stderr)
        self.assertFalse((self.home / ".config" / "colab-cyber" / "api_key").exists())
        stub_curl_down.unlink()

        # 2. Reachable /health + /v1/models auto-discovers model, context, COLAB_PORT, and strips ANTHROPIC_API_KEY.
        self._write_exec(
            self.fake_bin / "curl",
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  */health*) printf \'{"ok": true, "context_length": 262144}\\n\' ;;\n'
            '  */v1/models*) printf \'{"data": [{"id": "Cyber-Frost-35B-EXL3"}]}\\n\' ;;\n'
            '  *) exit 1 ;;\n'
            'esac\n',
        )
        res_ok = subprocess.run(
            ["/bin/bash", str(COLABCCC_BIN), "-p", "hello"],
            env={
                "PATH": f"{self.fake_bin}:{os.environ['PATH']}",
                "HOME": str(self.home),
                "COLAB_PORT": "18080",
                "ANTHROPIC_API_KEY": "must-be-stripped",
                "CLAUDE_BIN_OVERRIDE": str(stub_claude),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_ok.returncode, 0, msg=f"STDOUT:\n{res_ok.stdout}\nSTDERR:\n{res_ok.stderr}")
        rec = json.loads(claude_log.read_text(encoding="utf-8"))
        api_key_file = self.home / ".config" / "colab-cyber" / "api_key"
        self.assertTrue(api_key_file.is_file())
        self.assertEqual(stat.S_IMODE(api_key_file.stat().st_mode), 0o600)
        self.assertEqual(rec["env"]["ANTHROPIC_AUTH_TOKEN"], api_key_file.read_text(encoding="utf-8").strip())
        self.assertEqual(rec["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:18080")
        self.assertEqual(rec["env"]["ANTHROPIC_MODEL"], "Cyber-Frost-35B-EXL3")
        self.assertEqual(rec["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "262144")
        self.assertEqual(rec["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "209715")
        self.assertEqual(rec["env"]["CLAUDE_CODE_EFFORT_LEVEL"], "high")
        self.assertNotIn("ANTHROPIC_API_KEY", rec["env"])
        self.assertNotIn("--dangerously-skip-permissions", rec["argv"])
        self.assertIn("--permission-mode", rec["argv"])
        self.assertEqual(rec["argv"][rec["argv"].index("--permission-mode") + 1], "acceptEdits")
        self.assertIn("--allow-dangerously-skip-permissions", rec["argv"])
        self.assertEqual(rec["argv"][-2:], ["-p", "hello"])

        # 2b. Explicit --yolo enables --dangerously-skip-permissions and strips --yolo before invoking claude.
        res_yolo = subprocess.run(
            ["/bin/bash", str(COLABCCC_BIN), "--yolo", "-p", "yolo-check"],
            env={
                "PATH": f"{self.fake_bin}:{os.environ['PATH']}",
                "HOME": str(self.home),
                "CLAUDE_BIN_OVERRIDE": str(stub_claude),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_yolo.returncode, 0, msg=f"STDOUT:\n{res_yolo.stdout}\nSTDERR:\n{res_yolo.stderr}")
        rec_yolo = json.loads(claude_log.read_text(encoding="utf-8"))
        self.assertIn("--dangerously-skip-permissions", rec_yolo["argv"])
        self.assertNotIn("--yolo", rec_yolo["argv"])
        self.assertEqual(rec_yolo["argv"][-2:], ["-p", "yolo-check"])

        # 3. 64K T4 context omits/unsets CLAUDE_CODE_AUTO_COMPACT_WINDOW (<100k floor) to avoid startup warning.
        self._write_exec(
            self.fake_bin / "curl",
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  */health*) printf \'{"ok": true, "context_length": 65536}\\n\' ;;\n'
            '  */v1/models*) printf \'{"data": [{"id": "Cyber-Frost-35B-EXL3"}]}\\n\' ;;\n'
            '  *) exit 1 ;;\n'
            'esac\n',
        )
        res_t4 = subprocess.run(
            ["/bin/bash", str(COLABCCC_BIN), "-p", "t4"],
            env={
                "PATH": f"{self.fake_bin}:{os.environ['PATH']}",
                "HOME": str(self.home),
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "50000",
                "CLAUDE_BIN_OVERRIDE": str(stub_claude),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_t4.returncode, 0, msg=f"STDOUT:\n{res_t4.stdout}\nSTDERR:\n{res_t4.stderr}")
        rec_t4 = json.loads(claude_log.read_text(encoding="utf-8"))
        self.assertEqual(rec_t4["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "65536")
        self.assertNotIn("CLAUDE_CODE_AUTO_COMPACT_WINDOW", rec_t4["env"])

    def test_colabccc_zsh_wrapper_preserves_caller_pwd_in_zsh_and_bash(self) -> None:
        caller_dir = self.root / "my-project"
        caller_dir.mkdir()
        claude_log = self.root / "wrapper-claude.json"
        stub_claude = self._write_exec(
            self.fake_bin / "claude",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            f"with open({str(claude_log)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'cwd': os.getcwd()}, f)\n",
        )
        self._write_exec(
            self.fake_bin / "curl",
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  */health*) printf \'{"ok": true, "context_length": 262144}\\n\' ;;\n'
            '  */v1/models*) printf \'{"data": [{"id": "Cyber-Frost-35B-EXL3"}]}\\n\' ;;\n'
            '  *) exit 1 ;;\n'
            'esac\n',
        )
        for shell_bin in ("zsh", "/bin/bash"):
            if claude_log.exists():
                claude_log.unlink()
            res = subprocess.run(
                [shell_bin, "-c", f'source "{COLABCCC_ZSH}" && colabccc -p "pwd-check"'],
                cwd=str(caller_dir),
                env={
                    "PATH": f"{self.fake_bin}:{os.environ['PATH']}",
                    "HOME": str(self.home),
                    "CLAUDE_BIN_OVERRIDE": str(stub_claude),
                },
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"shell={shell_bin}\nSTDERR:\n{res.stderr}")
            rec = json.loads(claude_log.read_text(encoding="utf-8"))
            self.assertEqual(Path(rec["cwd"]).resolve(), caller_dir.resolve())
            self.assertEqual(rec["argv"][-2:], ["-p", "pwd-check"])

    def test_run_sh_fails_fast_without_claude_and_runs_e2e_with_auto_ssh_key_and_rm(self) -> None:
        colab_calls = self.root / "colab-calls.log"
        claude_log = self.root / "run-claude.json"
        tunnel_flag = self.root / "tunnel.open"

        # Seed only an RSA key to verify run.sh auto-generates ~/.ssh/id_ed25519_colab without overwriting id_rsa.
        (self.home / ".ssh" / "id_rsa.pub").write_text(
            "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQFixtureKey user@host\n",
            encoding="utf-8",
        )

        stub_colab = self._write_exec(
            self.fake_bin / "colab",
            "#!/bin/sh\n"
            f'printf "%s\\n" "$*" >> "{colab_calls}"\n'
            'case "$1" in\n'
            '  usage) printf "Current balance: 2000.00 compute units\\n" ;;\n'
            '  sessions)\n'
            '    if [ -f "' + str(self.root / "stopped") + '" ]; then\n'
            '      printf "[colab] No active sessions found on server.\\n"\n'
            '    else\n'
            '      printf "[llm] gpu-a100-test | Hardware: A100 | Shape: Standard | Variant: GPU\\n"\n'
            '    fi\n'
            '    ;;\n'
            '  stop) touch "' + str(self.root / "stopped") + '"; exit 0 ;;\n'
            '  ssh) cat >/dev/null 2>&1 || true; exit 0 ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
        )
        self._write_exec(
            self.fake_bin / "ssh",
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  *"-G "*) exit 0 ;;\n'
            f'  *"-O check"*) test -f "{tunnel_flag}"; exit $? ;;\n'
            f'  *"-fN"*) touch "{tunnel_flag}"; exit 0 ;;\n'
            f'  *"-O exit"*) rm -f "{tunnel_flag}"; exit 0 ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
        )
        self._write_exec(
            self.fake_bin / "curl",
            "#!/bin/sh\n"
            'case "$*" in\n'
            '  */health*) printf \'{"ok": true, "context_length": 262144}\\n\' ;;\n'
            '  */v1/models*) printf \'{"data": [{"id": "Cyber-Frost-35B-EXL3"}]}\\n\' ;;\n'
            '  *) exit 0 ;;\n'
            'esac\n',
        )

        # 1. Missing claude fails fast with 0 colab invocations (0 CU burned).
        res_no_claude = subprocess.run(
            ["/bin/bash", str(RUN_SH)],
            env={
                "PATH": f"{self.fake_bin}:/usr/bin:/bin",
                "HOME": str(self.home),
                "COLAB_BIN_OVERRIDE": str(stub_colab),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_no_claude.returncode, 127)
        self.assertIn("0 Colab Compute Units were spent", res_no_claude.stderr)
        self.assertFalse(colab_calls.exists())

        # 2. --up-only succeeds even without claude installed and auto-generates id_ed25519_colab.
        res_up_only = subprocess.run(
            ["/bin/bash", str(RUN_SH), "--up-only"],
            env={
                "PATH": f"{self.fake_bin}:/usr/bin:/bin",
                "HOME": str(self.home),
                "COLAB_BIN_OVERRIDE": str(stub_colab),
                "WAIT_TIMEOUT": "10",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_up_only.returncode, 0, msg=f"STDOUT:\n{res_up_only.stdout}\nSTDERR:\n{res_up_only.stderr}")
        self.assertTrue((self.home / ".ssh" / "id_ed25519_colab").is_file())
        self.assertIn("Server + SSH tunnel ready", res_up_only.stdout)

        # 3. Full one-shot with --rm --yolo shares the auto-generated 0600 key, passes bypass flag, and stops session.
        colab_calls.unlink()
        stub_claude = self._write_exec(
            self.fake_bin / "claude",
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            f"with open({str(claude_log)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'model': os.environ.get('ANTHROPIC_MODEL'), 'token': os.environ.get('ANTHROPIC_AUTH_TOKEN')}, f)\n",
        )
        res_rm = subprocess.run(
            ["/bin/bash", str(RUN_SH), "--rm", "--yolo", "--", "-p", "compute"],
            env={
                "PATH": f"{self.fake_bin}:/usr/bin:/bin",
                "HOME": str(self.home),
                "COLAB_BIN_OVERRIDE": str(stub_colab),
                "CLAUDE_BIN_OVERRIDE": str(stub_claude),
                "WAIT_TIMEOUT": "10",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res_rm.returncode, 0, msg=f"STDOUT:\n{res_rm.stdout}\nSTDERR:\n{res_rm.stderr}")
        rec = json.loads(claude_log.read_text(encoding="utf-8"))
        expected_key = (self.home / ".config" / "colab-cyber" / "api_key").read_text(encoding="utf-8").strip()
        self.assertEqual(rec["model"], "Cyber-Frost-35B-EXL3")
        self.assertEqual(rec["token"], expected_key)
        self.assertIn("--dangerously-skip-permissions", rec["argv"])
        self.assertEqual(rec["argv"][-2:], ["-p", "compute"])
        self.assertIn("stop -s llm", colab_calls.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
