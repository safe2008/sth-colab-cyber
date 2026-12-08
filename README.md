<div align="center">

# `sth-colab-cyber`

**One-Command Google Colab GPU Inference (`H100` / `RTX PRO 6000 96GB` / `A100` / `L4` / `T4`) for `Qwen4-35B` (`Cyber-Frost-35B`) & `Claude Code`**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS_%7C_Linux_%7C_WSL2-lightgrey.svg)](#1-quickstart)
[![Colab GPUs](https://img.shields.io/badge/Colab_GPUs-H100_%7C_G4_96GB_%7C_A100_%7C_L4_%7C_T4-success.svg)](#42-colab-cli---gpu-matrix--dynamic-burn-rates)
[![Protocols](https://img.shields.io/badge/API-Anthropic_%2Fv1%2Fmessages_%26_OpenAI_%2Fv1-blueviolet.svg)](#3-serving-frameworks-quantization--models)
[![Maintained by STH](https://img.shields.io/badge/By-Siam_Thanat_Hack_%28STH%29-d92b2b.svg)](https://sth.sh)

**English** · **[ภาษาไทย (Thai)](README.th.md)**

[Quickstart](#1-quickstart) · [Architecture](#2-architecture) · [Engines & Models](#3-serving-frameworks-quantization--models) · [Colab Economics](#4-colab-plans-gpu-burn-rates--a100-economics) · [Fact-Checks & FAQ](#5-technical-fact-checks--faq) · [CLI Reference](#6-repository-layout-cli--advanced-usage) · [Credits](#7-credits--license)

</div>

---

`sth-colab-cyber` turns any Google Colab account with paid Compute Units (included with **Google AI Plus / Pro / Ultra** or Pay-As-You-Go) into a **loopback-tunneled, authenticated Anthropic `/v1/messages` + OpenAI `/v1`** inference backend running **`Cyber-Frost-35B` (`Qwen4-35B-A3B` cybersecurity fine-tune)**, stock **`Qwen4-35B-A3B`**, or **`Qwen3.8-Flash-Next`** — connected directly to **Claude Code (`./colabccc`)** over Google's **Official SSH over WebSocket** tunnel in a single command.

<p align="center">
  <img src="assets/demo-colab-claude-code.jpg" alt="Google Colab NVIDIA A100 40GB serving Cyber-Frost-35B to Claude Code" width="760" />
  <br />
  <sub><em>Google Colab NVIDIA A100-SXM4-40GB (~22.7 GiB / 40 GiB VRAM used, live NVMe PLE streaming) tunneled over Official SSH-over-WebSocket into Claude Code.</em></sub>
</p>

### Key Features

- **True One-Command End-to-End (`./run.sh`):** Preflights local prerequisites (`claude` zero-burn guard, auto `google-colab-cli` install via `uv`/`pipx`, auto `~/.ssh/id_ed25519_colab` generation), provisions a Colab GPU, mounts Google Drive, pulls weights onto local NVMe, opens a multiplexed SSH tunnel on `127.0.0.1:8000`, and launches **Claude Code (`./colabccc`)**.
- **Fast 31-Second GPU Waterfall (`H100 -> G4 -> A100 80G/40G -> L4`):** Eliminates `google-colab-cli`'s ~201s single-GPU retry stall (`COLAB_CLI_ASSIGN_RETRIES=0`), avoids `HTTP 400` `--high-mem` rejections on single-shape cards, and auto-adopts delayed `[?]` orphan runtimes.
- **Dual Native Serving Engines (No `dockerd` Required):** Runs **TensorFold Zig** (`FP8` + `DFlash2` / `NVFP4`, `512K–1M` paged KV) on Hopper/Blackwell (`H100` / `G4`) and **ExLlamaV3 `v1.7.0`** prebuilt wheels (~15s install, zero CUDA compile, `4.00/3.50/2.00 bpw` + MTP + 4-bit KV) on Ampere/Ada/Turing (`A100` / `L4` / `T4`).
- **Live NVMe PLE Streaming (`0 B` VRAM) + 24h Drive Persistence:** Streams Qwen4's `20.5–38.8 GiB` Per-Layer Embedding (PLE) table directly from local NVMe via `pread()` — fitting `Cyber-Frost-35B` + `256K` context in `~22.7 GiB` VRAM on a 40 GB `A100` — while persisting compiled binaries, wheels, and optional weight mirrors on Google Drive across Colab's 24-hour VM resets.
- **Full Claude Code (`v2.1+`) & OpenAI API Parity with Fail-Closed Security:** Auto-generates a per-user 256-bit `TENSORFOLD_API_KEY` (`~/.config/colab-cyber/api_key`, mode `0600`), enforces fail-closed constant-time auth (`Authorization: Bearer` and `x-api-key`) + browser `Origin:` CSRF blocking, pins SHA-256 digests across all TensorFold artifacts and all 33 `ExLlamaV3 v1.7.0` wheels, scrubs `HF_TOKEN` before server `exec`, and launches Claude Code safely in `acceptEdits` mode (press `Shift+Tab` in UI or pass `--yolo` for full bypass) with full Anthropic SSE (`thinking`, `signature_delta`, `output_config.effort`, mid-turn `system`/`developer` reminders, `tool_use`/`tool_reference`, and vision).
- **Zero-Leak Compute Unit Guardrails:** `--rm` auto-teardown on Claude Code exit, orphan `[?]` runtime warnings on `./run.sh down`, ready-to-use Claude Code `Stop` hook, and isolated headless ADC support.

---

## 1. Quickstart

### Prerequisites

1. A Google account with **Colab Compute Units > 0** (bundled with **Google AI Plus / Pro / Ultra** or Colab Pay-As-You-Go) to unlock Official SSH and high-tier GPUs.
2. A **macOS or Linux** workstation (or **WSL2** on Windows; upstream `google-colab-cli` does not support native Windows) with:
   - `Python 3.10+`, `OpenSSH`, `curl`, and [`uv`](https://docs.astral.sh/uv/) (or `pipx`, used to auto-install `google-colab-cli`)
   - [Claude Code CLI (`claude`)](https://code.claude.com/) (`curl -fsSL https://claude.ai/install.sh | bash` or `npm install -g @anthropic-ai/claude-code`) — *omit if running `--up-only` for OpenAI/Anthropic API clients only*

### One-Command Launch

```bash
git clone https://github.com/siamthanathack/sth-colab-cyber.git
cd sth-colab-cyber

# Default: Cyber-Frost-35B (Qwen4, ungated Apache-2.0) across H100 -> G4 -> A100 (80G/40G) -> L4 -> Claude Code
./run.sh
```

> [!NOTE]
> **First run:** `google-colab-cli` displays a Google OAuth URL once to store credentials in your OS keyring, and then runs `colab drivemount` to mount Google Drive on the VM. Weights (~55–57 GiB) download over GCP's internal network onto Colab's local NVMe in ~2–4 minutes on `H100`/`G4`/`A100`/`L4` (~35–40 minutes cold on 2-vCPU `T4` unless mirrored via `--cache-weights`) before Claude Code opens automatically.

### Common Recipes

```bash
# 1. Zero-idle-burn mode: auto-stop Colab VM & close tunnel the moment you exit Claude Code
./run.sh --rm

# 2. Pin a specific Colab GPU (strictly validated: T4 | L4 | G4 | A100 | H100)
./run.sh --gpu A100                    # Try A100 80GB (--high-mem) first, then standard A100 40GB
./run.sh --gpu H100                    # H100 80GB (TensorFold Zig FP8 + DFlash2)
./run.sh --gpu G4                      # RTX PRO 6000 Blackwell 96GB (TensorFold Zig FP8)
./run.sh --gpu L4                      # Fast midday fallback: L4 24GB (~3-5 CU/hr, EXL3 3.5bpw)

# 3. Also mirror Hugging Face weight snapshots onto Google Drive (/content/drive/MyDrive/colab-cyber/hf-mirror)
./run.sh --cache-weights

# 4. Switch models: stock Qwen4-35B-A3B or Qwen3.8-Flash-Next NVFP4 (G4 96GB only)
./run.sh --profile qwen4
HF_TOKEN="$HF_TOKEN" ./run.sh --profile qwen38-flash-next   # ABLIT=1 overlay (accept free HF RUA first)
ABLIT=0 ./run.sh --profile qwen38-flash-next                # Stock NVIDIA NVFP4 (ungated, no HF_TOKEN)

# 5. Server + SSH tunnel only (for Cursor, Continue, OpenAI SDK, or curl)
./run.sh --up-only

# 6. Run end-to-end smoke checks (401 + math + tool call + Anthropic) then execute a one-shot prompt
./run.sh --smoke -- -p "Audit auth.py for authorization bypass vulnerabilities"

# 7. Re-enter Claude Code instantly while the Colab VM is warm (or source in ~/.zshrc / ~/.bashrc)
./colabccc
# source /path/to/sth-colab-cyber/colabccc.zsh

# 8. Mandatory clean teardown: close SSH ControlMaster, stop Colab VM, verify zero active sessions
./run.sh down
```

---

## 2. Architecture

> [!CAUTION]
> **Data Classification & Trust Boundary:** "Loopback-tunneled" means **zero public internet endpoints** — API traffic stays on `127.0.0.1` over Google's Official SSH-over-WebSocket bridge, runtime logs stay in `0600` RAM `tmpfs`, and prompts/files are **never** written to Google Drive. However, inference still executes in RAM/VRAM on a **Google-managed Colab VM** (not zero-knowledge against Google). **Do not send confidential client/NDA pentest source code, vulnerability evidence, customer PII, or production credentials** to a Colab runtime — use `sth-colab-cyber` for open-source research, CTFs, exploit labs, and non-confidential codebases, and use local/on-prem GPUs for confidential client engagements.

### 2.1 Trust Boundaries & Data Flow (`Claude Code <-> MBP <-> Colab Project VM <-> Google Cloud`)

```mermaid
flowchart TB
  subgraph ClaudeZone["1. Claude Code & Local Clients"]
    CC["Claude Code CLI (./colabccc)"]
    IDE["OpenAI / Anthropic SDK, Cursor, curl"]
  end

  subgraph MBP["2. MacBook Pro / Workstation (MBP)"]
    RUN["./run.sh & ./operate.sh"]
    TUN["OpenSSH ControlMaster (127.0.0.1:8000)"]
    PROXY["google-colab-cli (colab ssh --proxy-mode)"]
  end

  subgraph GCloud["3. Google Cloud Tunnel Edge & Storage"]
    EDGE["Colab Backend & WSS Edge (OAuth2 / ADC)"]
    DRIVE["Google Drive Cache (24h reset backup)"]
    HF["Hugging Face Hub (57 GiB in 2-3 min)"]
  end

  subgraph ColabVM["4. Colab Project VM (H100 / G4 / A100 / L4 / T4)"]
    SSHD["sshd + tmux (colab-cyber)"]
    ENG_TF["H100 / G4: TensorFold Zig (FP8 / NVFP4 + DFlash2)"]
    ENG_EXL["A100 / L4 / T4: ExLlamaV3 v1.7.0 + exl3_gateway.py"]
    NVME["Local NVMe SSD (hf-cache + pread PLE)"]
  end

  CC <-->|"Anthropic /v1/messages SSE"| TUN
  IDE <-->|"OpenAI /v1/chat/completions"| TUN
  RUN -->|"1. Preflight & Allocate"| PROXY
  TUN <-->|"2. Multiplexed SSH"| PROXY
  PROXY <-->|"3. Official SSH over WSS"| EDGE
  EDGE <-->|"4. Tunnel to Loopback"| SSHD
  SSHD <-->|"127.0.0.1:8000"| ENG_TF
  SSHD <-->|"127.0.0.1:8000"| ENG_EXL
  DRIVE <-->|"Restore Engine & Wheel Cache"| SSHD
  HF -->|"HF_XET / hf_transfer"| NVME
  ENG_TF <-->|"mmap + pread PLE (0 B VRAM)"| NVME
  ENG_EXL <-->|"mmap + pread PLE (0 B VRAM)"| NVME
```

### 2.2 End-to-End Execution Lifecycle (`./run.sh`)

```mermaid
sequenceDiagram
  autonumber
  actor User as User / Claude Code
  participant MBP as MBP (./run.sh & OpenSSH)
  participant GCloud as Google Cloud (Colab, Drive, HF)
  participant VM as Colab Project VM (GPU & NVMe)

  User->>MBP: Run ./run.sh (optional --profile / --gpu / --rm)
  MBP->>MBP: Verify claude CLI, colab CLI & ed25519 key (0 CU spent)
  MBP->>GCloud: Check CU balance + Fast 31s GPU Waterfall (H100 -> G4 -> A100 -> L4)
  GCloud-->>VM: Allocate Colab GPU VM (no public IP, 24h max session)
  MBP->>VM: Connect via Official SSH over WebSocket (wss)
  MBP->>VM: Mount Google Drive (/content/drive/MyDrive/colab-cyber)
  MBP->>VM: Upload colab-serve.sh + exl3_gateway.py & start tmux colab-cyber
  VM->>GCloud: Restore cached Engine binary / ExLlamaV3 wheel / tokenizer-compat from Drive
  VM->>GCloud: Pull weights (~57.3 GiB) from Hugging Face to Local NVMe (2-3 min)
  MBP->>VM: Open OpenSSH ControlMaster (LocalForward 127.0.0.1 port 8000)
  VM-->>MBP: Health ready (HTTP 200 on /health)
  MBP->>User: Launch Claude Code (./colabccc) with auto-detected Model & Context
  loop Agentic Coding Loop
    User->>MBP: Prompt & local codebase context
    MBP->>VM: POST /v1/messages (Anthropic SSE + TENSORFOLD_API_KEY)
    VM-->>MBP: Stream thinking + text + tool_use (live NVMe pread PLE)
    MBP-->>User: Execute local tools on MBP (Read/Edit/Bash) & return tool_result
  end
  User->>MBP: Exit Claude Code (--rm) or run ./run.sh down
  MBP->>GCloud: Close SSH ControlMaster + colab stop -s llm + verify 0 active sessions
```

---

## 3. Serving Frameworks, Quantization & Models

[`colab-serve.sh`](colab-serve.sh) inspects the live GPU's CUDA compute capability (`sm_*`) and free VRAM on the allocated Colab VM, automatically pairing the optimal **Serving Framework + Quantization + Speculative Drafter + Context Window**:

```mermaid
flowchart LR
  START["--profile (cyber / qwen4 / qwen38)"] --> GPU{"Allocated GPU"}
  GPU -->|"H100 80GB (sm_90) or G4 96GB (sm_120)"| PCHECK{"Profile"}
  PCHECK -->|"cyber / qwen4"| TF_FP8["TensorFold Zig: FP8 + DFlash2 (512K-1M KV)"]
  PCHECK -->|"qwen38 (G4 only)"| TF_FP4["TensorFold Zig: NVFP4 + ABLIT (262K-1M KV)"]
  GPU -->|"A100 80/40GB (sm_80)"| EXL_24["ExLlamaV3 + Gateway: EXL3 4.00bpw + MTP (512K/256K)"]
  GPU -->|"L4 24GB (sm_89)"| EXL_35["ExLlamaV3 + Gateway: EXL3 3.50bpw + MTP (128K)"]
  GPU -->|"T4 16GB (sm_75)"| EXL_20["ExLlamaV3 + Gateway: EXL3 2.00bpw + MTP (64K)"]
```

### 3.1 Dual Native Serving Frameworks (Why No Docker / Generic `vLLM` on Colab?)

Google Colab runtimes execute inside unprivileged containers **without `dockerd`**, so standard `docker run --gpus` recipes fail. However, Colab exposes CUDA 13 (`nvcc`) and the GPU directly to `root`, enabling two purpose-built native serving stacks:

| Serving Framework | Target GPUs | Build / Setup & Day-2 Restore | Protocol & Engine Capabilities |
| --- | --- | --- | --- |
| **1. `TensorFold Zig` (`tensorfold-native`)** | `H100` (`sm_90`, 80 GB)<br/>`G4` (`sm_120`, 96 GB) | Native Zig `0.17.0` + CUDA SASS build (`-Dsm=90`/`120`, portable `-Dcpu=x86_64_v3`) archived to Google Drive (`~2s` restore on subsequent 24h resets) | Native **OpenAI `/v1`** and **Anthropic `/v1/messages`** in one binary, `xgrammar v0.2.8` constrained tool calling, Virtual-Paged FP8 KV Cache (`PARALLEL=8` on H100 / `12` on G4, `512K–1M` context), `16 GiB` host RAM prompt cache, `DFlash2` speculative decoding, vision (plus video via `libtfvideo` on `qwen38`), and live NVMe `pread()` PLE/n-gram streaming |
| **2. `ExLlamaV3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py)** | `A100` (`sm_80`, 40/80 GB)<br/>`L4` (`sm_89`, 24 GB)<br/>`T4` (`sm_75`, 16 GB) | Prebuilt Linux `x86_64` wheel (~15s install, **zero CUDA/Zig compilation**, **SHA-256 verified** against pinned release digests), `.whl` cached (~180 MiB) on Google Drive | Native `Qwen4MoeModel`, `Qwen4MoeVLModel` (vision), `Qwen4ExpMTPModel` (built-in MTP speculative drafting), 4-bit integer KV cache (`-cq 4`), and disk-streamed `PLELayer` (~38.8 GiB). [`exl3_gateway.py`](exl3_gateway.py) applies pure-Python `Qwen4` `GatedResidual` & MTP RMS norm backports onto `v1.7.0`, enforces fail-closed constant-time `TENSORFOLD_API_KEY` auth + browser `Origin:` CSRF protection, and translates full Claude Code Anthropic `/v1/messages` SSE (`thinking`, `signature_delta`, `output_config.effort`, mid-turn `system`/`developer` roles, `tool_use`/`tool_reference`) |

### 3.2 Quantization & KV Cache Tiers (5 Tiers)

| Quantization Format | KV Cache & Drafter | Auto-Selected GPU / VRAM Tier | Local NVMe Disk | Model VRAM (Approx.) | Default Context | Best Fit |
| --- | --- | --- | --- | --- | --- | --- |
| **`FP8` (`E4M3`)** | FP8 Paged KV + `DFlash2` | `H100` (80 GB), `G4` (96 GB) | ~57.5 GiB *(incl. ~20.5 GB NVMe PLE)* | ~36 GiB (+ 0.75 GiB DFlash2) | `512K` (`1M` max) | Highest fidelity (near-BF16), 8–12 concurrent streams |
| **`NVFP4` (`ModelOpt FP4` + `MXFP8`)** | FP8 KV + Built-in Draft | `G4` (96 GB Blackwell) only | ~96 GiB *(incl. 26.8 GiB n-gram)* | ~76 GiB | `262K` (`1M` with `YARN=1`) | `Qwen3.8-Flash-Next` only (~271 tok/s 1-stream decode) |
| **`EXL3 4.00 bpw` (`24GB` tier)** | 4-bit KV (`-cq 4`) + MTP | `A100` 80/40 GB (`Free >= 32,000 MiB`) | 57.28 GiB *(~38.8 GiB NVMe PLE)* | ~18.5–19.2 GiB *(~22.7 GiB w/ 256K KV)* | `512K` (80 GB) / `256K` (40 GB) | Highest EXL3 tier published for Qwen4; optimal quality + long context on A100 |
| **`EXL3 3.50 bpw` (`3.5bpw` tier)** | 4-bit KV (`-cq 4`) + MTP | `L4` 24 GB (`Free 20,000–31,999 MiB`) | 55.34 GiB | ~16.6 GiB | `128K` | **`98.98%`** tool-calling Top-1 accuracy at ~3.0–4.8 CU/hr |
| **`EXL3 2.00 bpw` (`2.0bpw` tier)** | 4-bit KV (`-cq 4`) + MTP | `T4` 16 GB (`Free 14,000–19,999 MiB`) | 49.59 GiB | ~10.5 GiB *(~13.0 GiB w/ 64K KV + MTP)* | `64K` | Lowest Compute Unit cost (~1.3–2.0 CU/hr, ~30 tok/s decode) for lightweight tests |

### 3.3 Supported Model Families

1. **`Cyber-Frost-35B` (`--profile cyber`, default — Apache-2.0, ungated)**
   - Built on **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`: 35B total / **3B active parameters per token**), fine-tuned by Blackfrost-AI for **cybersecurity, penetration testing, reverse engineering, and exploit analysis**.
   - Supports thinking (`high` effort), structured tool calling, and vision across **every Colab GPU** (`H100`/`G4` FP8 + `Cyber-Frost-35B-DFlash2`; `A100`/`L4`/`T4` EXL3 + MTP).
2. **`Qwen4-35B-A3B` Stock (`--profile qwen4` — Apache-2.0, ungated)**
   - Official `Qwen/Qwen4-35B-A3B` paired with `RadixArk/Qwen4-35B-A3B-Dflash2` (on `H100`/`G4`) or `Mia-AiLab/Qwen4-35B-A3B-EXL3-*` (on `A100`/`L4`/`T4`). Ideal for general software engineering and baseline comparisons.
3. **`Qwen3.8-Flash-Next` (`--profile qwen38-flash-next` — `G4` 96 GB Blackwell only)**
   - `nvidia/Qwen3.8-Flash-Next-FP4-Local` on `TensorFold Zig v1.1.4` + 25 patches (up to 50 images and 4 videos). Choose `ABLIT=1` (default for this profile: applies 24 MXFP8 `o_proj` overlay layers; requires free HF RUA + `HF_TOKEN`) or `ABLIT=0` (stock ungated NVIDIA NVFP4).

### 3.4 Complete `--profile` Reference Matrix

| `MODEL_PROFILE` (aliases) | Engine & Pinned Checkpoints | Supported GPUs | Context & Notes |
| --- | --- | --- | --- |
| **`cyber`** *(default)* (`cyber-frost`) | **H100/G4:** `Blackfrost-AI/Cyber-Frost-35B-FP8` + `Cyber-Frost-35B-DFlash2` (TensorFold)<br/>**A100/L4/T4:** `Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw}` (ExLlamaV3 `v1.7.0` + MTP) | **`H100 -> G4 -> A100 -> L4`** *(+ `T4` via `--gpu T4`)* | Ungated Apache-2.0; zero compile on A100/L4/T4 |
| **`qwen4`** | **H100/G4:** `Qwen/Qwen4-35B-A3B-FP8` + `RadixArk/Qwen4-35B-A3B-Dflash2`<br/>**A100/L4/T4:** `Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw}` | **`H100 -> G4 -> A100 -> L4`** *(+ `T4` via `--gpu T4`)* | Stock Qwen4-35B-A3B; ungated Apache-2.0 |
| **`cyber-frost-35b-fp8`** | [`Blackfrost-AI/Cyber-Frost-35B-FP8`][cyber-frost-hf] @ `dd99f578` + bundled `dflash2/` | Strict **`H100`** & **`G4`** | `512K` (`1M` max), `PARALLEL=8` (`H100`) / `12` (`G4`) |
| **`qwen4-35b-fp8`** (`qwen4-fp8`) | [`Qwen/Qwen4-35B-A3B-FP8`][qwen4-hf] @ `4d35041f` + [`RadixArk/Qwen4-35B-A3B-Dflash2`][qwen4-dflash-hf] | Strict **`H100`** & **`G4`** | `512K` (`1M` max), `PARALLEL=8` (`H100`) / `12` (`G4`) |
| **`qwen4-th-fp8`** (`qwen4-th`, `th`, `thai`) | [`9meo/Qwen4-35B-A3B-TH-FP8`][qwen4-th-hf] @ `d733c54f` + [`RadixArk/Qwen4-35B-A3B-Dflash2`][qwen4-dflash-hf] | Strict **`H100`** & **`G4`** | Stock Qwen4-35B-A3B-FP8 with a repaired `lm_head` (stops foreign-script tokens leaking into Thai output); ungated |
| **`cyber-frost-35b-exl3`** (`cyber-exl3`) | [`Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw}`][cyber-exl3-24gb] via `exllamav3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py) | **`A100`**, **`L4`**, **`T4`** (`sm_75+`) | `512K` (`A100` 80G) / `256K` (`A100` 40G) / `128K` (`L4`) / `64K` (`T4`), `-cq 4` |
| **`qwen4-35b-exl3`** (`qwen4-exl3`) | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw}`][qwen4-exl3-24gb] via `exllamav3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py) | **`A100`**, **`L4`**, **`T4`** (`sm_75+`) | Same VRAM tier sizing as `cyber-frost-35b-exl3` |
| **`qwen38-flash-next`** (`qwen38`) | [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) + `ABLIT=1` overlay | Strict **`G4`** (`96 GB`, `sm_120`) | `262K` (`1M` with `YARN=1`), TensorFold Zig v1.1.4 + 25 patches |
| **`auto`** | `G4 -> H100 -> A100 -> L4` (`qwen38` on `G4` if `HF_TOKEN`/sidecar exists, else ungated `cyber-frost-35b-fp8`) | `G4 -> H100 -> A100 -> L4` | Convenient when mixing `ABLIT=1` on `G4` with Qwen4 fallback |

---

## 4. Colab Plans, GPU Burn Rates & A100 Economics

### 4.1 Google AI Plans (Verified Thailand Pricing & Quotas)

Verified against [Google AI Plans (Thailand)][google-ai-plans] (pricing and quotas remain subject to Google's updates):

| Plan | Monthly Price (TH) | Colab Compute Units | 90-Day FIFO Rollover Cap | Google Cloud Credits (GDP) | Google One Storage |
| --- | --- | --- | --- | --- | --- |
| **Google AI Plus** | `฿189/mo` | **50 CU/mo** | Up to ~150 CU | — | 400 GB / 2 TB |
| **Google AI Pro** | `฿750/mo` | **200 CU/mo** | Up to ~600 CU | `$10/mo` | 5 TB |
| **Google AI Ultra 5x** | `฿3,500/mo` | **1,000 CU/mo** | Up to ~3,000 CU | `$40/mo` | 20 TB |
| **Google AI Ultra 20x** | `฿7,500/mo` | **2,000 CU/mo** | Up to ~6,000 CU | `$100/mo` | 30 TB |

### 4.2 Colab CLI `--gpu` Matrix & Dynamic Burn Rates

> [!WARNING]
> **`google-colab-cli` silent fallback trap:** Passing an unrecognized `--gpu` string (such as `--gpu RTX6000` instead of `--gpu G4`) **silently falls back to `A100`** inside `google-colab-cli`. `./run.sh` and `./operate.sh` validate `--gpu` strictly against `T4 | L4 | G4 | A100 | H100` fail-closed.

| `--gpu` Flag | Hardware & VRAM | Approx. Dynamic Burn Rate* | Default Model (`--profile cyber`) | Best Fit |
| --- | --- | --- | --- | --- |
| `T4` | NVIDIA T4 (`16 GB`, `sm_75`) | ~1.3–2.0 CU/hr *(measured: `1.32 CU/hr`)* | `Cyber-Frost-35B-EXL3-2.0bpw` (`64K` ctx, `~30 tok/s`) | Whisper, embeddings, lightweight smoke tests |
| `L4` | NVIDIA L4 (`24 GB`, `sm_89`) | ~3.0–4.8 CU/hr | `Cyber-Frost-35B-EXL3-3.5bpw` (`128K` ctx, `98.98%` tools Top-1) | High midday availability, budget coding sessions |
| `G4` | **RTX PRO 6000 Blackwell** (`96 GB`, `sm_120`) | ~9.0–11.0 CU/hr | `Cyber-Frost-35B-FP8` (`512K–1M`) or `Qwen3.8-Flash-Next` NVFP4 | Best VRAM-per-CU ratio, `PARALLEL=12` |
| `A100` | NVIDIA A100 (`40 / 80 GB`, `sm_80`) | ~9.6–15.0 CU/hr *(measured 40 GB: `9.59 CU/hr`)* | `Cyber-Frost-35B-EXL3-24GB` `4.00bpw` (`256K` / `512K` ctx) | Reliable fallback when H100/G4 pools return 503; supports `--high-mem` |
| `H100` | NVIDIA H100 (`80 GB`, `sm_90`) | ~18.0 CU/hr | `Cyber-Frost-35B-FP8` + `DFlash2` (`512K–1M`, 3.35 TB/s HBM3) | Peak FP8 throughput, `PARALLEL=8` |

*\*Colab adjusts Compute Unit burn rates dynamically based on demand. Inspect your live burn rate anytime via `./run.sh status` or `colab usage`.*

### 4.3 A100 Monthly Runtime Breakdown

| A100 Pricing Scenario | Burn Rate | Ultra 20x (`2,000 CU/mo`) | Ultra 5x (`1,000 CU/mo`) | AI Pro (`200 CU/mo`) |
| --- | --- | --- | --- | --- |
| **Live measured (`colab usage`, A100 40GB Standard)** | **`9.59 CU/hr`** (~9.6) | **~208.5 hrs** (**8d 16h**) | ~104.3 hrs (4d 8h) | ~20.8 hrs |
| **Standard A100 40GB upper estimate** | **`10.5 CU/hr`** | **~190.5 hrs** (**7d 22h**) | ~95.2 hrs (3d 23h) | ~19.0 hrs |
| **Midpoint estimate (Standard / High-Mem mix)** | **`12.5 CU/hr`** | **160.0 hrs** (**6d 16h**) | 80.0 hrs (3d 8h) | 16.0 hrs |
| **A100 80GB / `--high-mem`** | **`15.0 CU/hr`** | **~133.3 hrs** (**5d 13h**) | ~66.7 hrs (2d 19h) | ~13.3 hrs |

> [!TIP]
> Running **6 hours/day** and shutting down cleanly after each session (`180 hrs/month`) fits comfortably inside a single **Google AI Ultra 20x** monthly grant with Compute Units left over to roll forward.

### 4.4 Four Mandatory Operational Rules

1. **24-Hour Hard Session Cap:** Even with paid Compute Units remaining, every Colab VM recycles at 24 hours and wipes `/content` and `/opt`. Re-run `./run.sh` once per day — Drive caches (`/content/drive/MyDrive/colab-cyber`) restore compiled binaries, wheels, and tokenizer files automatically.
2. **Continuous Idle Burn (`0%` GPU still bills):** Persistent runtimes burn Compute Units by wall-clock duration until terminated. Always run `./run.sh down` when finished, or launch with `./run.sh --rm` for automatic teardown on Claude Code exit.
3. **90-Day FIFO Rollover:** Unused monthly Compute Units expire 90 days after grant and are consumed oldest-first (up to ~3x monthly grant banked).
4. **Primary Account Only:** Colab Compute Units and Developer Program Cloud Credits do not share across Google One family members.

---

## 5. Technical Fact-Checks & FAQ

1. **Why does a `~57.3 GiB` model only consume `~22.7 GiB` VRAM (`23,290 MiB / 40,960 MiB`) on an A100 40 GB?**
   - Exact Hugging Face totals: `Mia-AiLab/Cyber-Frost-35B-EXL3-24GB` is **`57.28 GiB` (`61.50 GB`)** and `Blackfrost-AI/Cyber-Frost-35B-FP8` is **`57.53 GiB` (`61.77 GB`)** (downloaded over GCP's backbone onto local NVMe in ~2–3 minutes).
   - `Qwen4-35B-A3B` separates its Per-Layer Embedding (PLE) table (`~38.8 GiB` in EXL3 / `~20.5 GB` in FP8) onto **local NVMe SSD** and streams rows live during decode via `pread()` (`0 B` VRAM). Only the quantized transformer + MTP + vision weights (`~19.2 GiB`) and `256K` 4-bit KV cache (`~3.5 GiB`) live in GPU HBM.
2. **Why must active weights live on Local NVMe instead of Google Drive FUSE?**
   - Running directly off `/content/drive` stalls decode with network FUSE RPCs on every PLE lookup and fails with `EOPNOTSUPP` on POSIX symlinks. `colab-serve.sh` therefore enforces `/content/colab-cyber/hf-cache` on local NVMe and uses `/content/drive/MyDrive/colab-cyber` for persistent artifacts (plus optional `--cache-weights` snapshot mirroring).
3. **How does SSH work on Colab without a public IP or `ngrok`?**
   - Maintaining a positive Paid Compute Unit balance unlocks Google's **Official SSH over Authenticated WebSocket (`wss://`)** via [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (`colab ssh --proxy-mode`).
   - Colab SSH requires an **`ed25519` or `ecdsa`** key (`ssh-rsa` returns `HTTP 400`; `./run.sh` auto-creates `~/.ssh/id_ed25519_colab` if needed) and multiplexes everything over a single OpenSSH `ControlMaster` to avoid `HTTP 429` concurrent-SSH limits.
4. **Why do `H100` and `G4` often return `HTTP 503` during peak hours?**
   - High-end GPUs allocate from Google's unreserved dynamic pool. `google-colab-cli` prints a generic Terms-of-Service hint on every `HTTP 503` even on entitled accounts — verify true account entitlement via `./run.sh check-account` (`Eligible GPUs`). `./run.sh` probes each GPU in ~31s (`COLAB_CLI_ASSIGN_RETRIES=0`) and cascades cleanly to `A100` / `L4`.

---

## 6. Repository Layout, CLI & Advanced Usage

### Repository Layout

```text
sth-colab-cyber/
├── run.sh               # One-shot end-to-end launcher (preflight -> GPU -> Drive -> tunnel -> Claude Code)
├── operate.sh           # Full workstation lifecycle driver (up, code, status, smoke, down, check-account, adopt, ...)
├── colab-serve.sh       # Remote Colab VM launcher (TensorFold Zig on H100/G4 + ExLlamaV3 v1.7.0 on A100/L4/T4)
├── exl3_gateway.py      # Authenticated OpenAI + Anthropic /v1/messages gateway & ExLlamaV3 Qwen4 backports
├── colabccc             # Standalone executable Claude Code launcher (macOS Bash 3.2 & Linux compatible)
├── colabccc.zsh         # Sourceable zsh/bash wrapper delegating to ./colabccc (preserves caller $PWD)
├── test_colab_cyber.py                 # 33 offline unit tests (zero Colab calls, zero CU burned)
├── assets/demo-colab-claude-code.jpg   # Live A100 + Claude Code demo screenshot
├── README.md                           # English documentation
├── README.th.md                        # Thai documentation (ภาษาไทย)
└── LICENSE                             # Apache License 2.0
```

### Connecting OpenAI SDK / Cursor / `curl`

```bash
./run.sh --up-only

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.config/colab-cyber/api_key)"   # auto-generated 0600 secret (or custom TENSORFOLD_API_KEY)

curl -sS http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $OPENAI_API_KEY"
```

### Direct SSH Shell & Remote Log Inspection

```bash
./operate.sh install-ssh-config   # idempotently adds Host colab-cyber to ~/.ssh/config
ssh colab-cyber                   # reuses active ControlMaster (no HTTP 429)
# Inside VM:
#   tail -f /content/colab-cyber/serve.log
#   tmux attach -t colab-cyber    # detach safely without stopping server: Ctrl+B then D
```

### Lifecycle Commands & Key Environment Variables

```bash
./run.sh check-account       # Compute Unit balance, Eligible GPUs, active/orphan sessions
./run.sh status              # SSH ControlMaster, Colab VM status, burn rate, /health
./run.sh smoke               # 4-part live test: 401 wrong-key + random math + tool call + Anthropic /v1/messages
./run.sh adopt               # Adopt an unindexed [?] orphan runtime as session 'llm'
./run.sh down                # Close SSH tunnel, colab stop -s llm, verify zero active VMs
./run.sh install-skill all   # Install colab-operator SKILL.md for Claude Code / Codex / .agents
./run.sh print-claude-hook   # Emit Claude Code Stop hook JSON warning about active Colab VMs
```

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PROFILE` | `cyber` | Model profile (`cyber`, `qwen4`, `cyber-frost-35b-fp8`, `qwen4-35b-fp8`, `qwen4-th-fp8`, `cyber-frost-35b-exl3`, `qwen4-35b-exl3`, `qwen38-flash-next`, `auto`) |
| `COLAB_GPU` | `auto` | Strict GPU selector (`auto`, `T4`, `L4`, `G4`, `A100`, `H100`) |
| `COLAB_WAIT_MINUTES` | `20` (`run.sh`) / `0` (`operate.sh`) | Retry budget in minutes on `HTTP 503` pool exhaustion |
| `COLAB_PORT` | `8000` | Local SSH tunnel and remote loopback port |
| `TENSORFOLD_API_KEY` | `auto` (`~/.config/colab-cyber/api_key`) | 256-bit per-user secret enforced fail-closed via constant-time check on `/v1/*` |
| `CACHE_WEIGHTS_ON_DRIVE` | `0` | Set `1` (or `--cache-weights`) to mirror downloaded HF snapshots to Google Drive |
| `COLABCCC_EFFORT` | `high` | Claude Code reasoning effort (`low`, `medium`, `high`, `max`) |
| `COLABCCC_PERMISSION_MODE` | `acceptEdits` | Safe default permission mode (auto-allows project edits, confirms shell commands; press `Shift+Tab` in UI to toggle bypass) |
| `COLABCCC_ALLOW_SKIP_TOGGLE` | `1` | Set `0` to omit `--allow-dangerously-skip-permissions` and disable the in-UI `Shift+Tab` bypass toggle |
| `COLABCCC_SKIP_PERMISSIONS` | `0` | Set `1` (or pass `--yolo`) to launch Claude Code with `--dangerously-skip-permissions` |

### Isolated Headless ADC (Autonomous Agents)

Keep personal Colab ADC credentials separate from any work `gcloud` ADC (`~/.config/gcloud/application_default_credentials.json`):

```bash
mkdir -p ~/.config/colab-cli/gcloud && chmod 700 ~/.config/colab-cli/gcloud

CLOUDSDK_CONFIG=~/.config/colab-cli/gcloud \
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

chmod 600 ~/.config/colab-cli/gcloud/application_default_credentials.json
```

`operate.sh` and `run.sh` auto-detect `~/.config/colab-cli/gcloud/application_default_credentials.json` (or `COLAB_ADC_FILE`) and enable `--auth=adc` automatically.

### Offline Validation & Unit Tests

```bash
bash -n colab-serve.sh operate.sh run.sh colabccc
/bin/bash -n colab-serve.sh operate.sh run.sh colabccc
shellcheck colab-serve.sh operate.sh run.sh colabccc
zsh -n colabccc.zsh && /bin/bash -n colabccc.zsh
ruff check exl3_gateway.py test_colab_cyber.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s . -p 'test_*.py' -v
```

---

## 7. Credits & License

### Developed & Maintained By

**[Siam Thanat Hack Co., Ltd. (STH)](https://sth.sh)** — Cybersecurity Consulting, Penetration Testing & Offensive AI Research.

### Upstream Open-Source Acknowledgements

This project builds on outstanding open-source work from:
- [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) — Official Colab CLI & SSH-over-WebSocket bridge
- [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) & [`MiaAI-Lab`](https://github.com/MiaAI-Lab) — TensorFold Zig inference engine, Qwen4/Qwen3.8 recipes, and EXL3 checkpoints
- [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) — High-speed ExLlamaV3 quantization & Qwen4 MoE/MTP runtime
- [`Qwen`](https://huggingface.co/Qwen), [`Blackfrost-AI`](https://huggingface.co/Blackfrost-AI), and [`RadixArk`](https://huggingface.co/RadixArk) — `Qwen4-35B-A3B`, `Cyber-Frost-35B`, and `DFlash2` speculative drafters

### License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.

[google-ai-plans]: https://one.google.com/intl/en_th/about/google-ai-plans/
[cyber-frost-hf]: https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8
[qwen4-hf]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
[qwen4-th-hf]: https://huggingface.co/9meo/Qwen4-35B-A3B-TH-FP8
[qwen4-dflash-hf]: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
[cyber-exl3-24gb]: https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-24GB
[qwen4-exl3-24gb]: https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB
