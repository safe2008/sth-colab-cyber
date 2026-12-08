<div align="center">

# `sth-colab-cyber`

**รัน `Qwen4-35B` (`Cyber-Frost-35B`) บน Google Colab GPU (`H100` / `RTX PRO 6000 96GB` / `A100` / `L4` / `T4`) เชื่อมต่อเข้า `Claude Code` ในคำสั่งเดียว**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS_%7C_Linux_%7C_WSL2-lightgrey.svg)](#1-เริ่มต้นใช้งาน-quickstart)
[![Colab GPUs](https://img.shields.io/badge/Colab_GPUs-H100_%7C_G4_96GB_%7C_A100_%7C_L4_%7C_T4-success.svg)](#42-ตาราง-gpu-ทั้งหมดที่-google-colab-cli-รองรับและอัตราเผาเครดิต)
[![Protocols](https://img.shields.io/badge/API-Anthropic_%2Fv1%2Fmessages_%26_OpenAI_%2Fv1-blueviolet.svg)](#3-serving-framework-quantization-และ-model-ที่มีให้เลือก)
[![Maintained by STH](https://img.shields.io/badge/By-Siam_Thanat_Hack_%28STH%29-d92b2b.svg)](https://sth.sh)

**[English](README.md)** · **ภาษาไทย**

[Quickstart](#1-เริ่มต้นใช้งาน-quickstart) · [สถาปัตยกรรม](#2-สถาปัตยกรรมและลำดับการทำงาน) · [Engine & Models](#3-serving-framework-quantization-และ-model-ที่มีให้เลือก) · [แพ็กเกจ & ค่าเครดิต](#4-แพ็กเกจ-google-ai-อัตราเผา-cu-และชั่วโมงรัน-a100) · [Fact-Check & FAQ](#5-fact-check-เชิงเทคนิคและคำถามที่พบบ่อย) · [คู่มือ CLI](#6-โครงสร้างโปรเจกต์-cli-และการใช้งานขั้นสูง) · [เครดิต](#7-เครดิตและสัญญาอนุญาต)

</div>

---

`sth-colab-cyber` เปลี่ยนบัญชี Google Colab ที่มี Paid Compute Units (แถมมากับแพ็ก **Google AI Plus / Pro / Ultra** หรือ Colab Pay-As-You-Go) ให้กลายเป็น **Loopback-Tunneled Inference Server พร้อมระบบยืนยันตัวตน** ที่รองรับทั้ง **Anthropic `/v1/messages` + OpenAI `/v1`** สำหรับรันโมเดล **`Cyber-Frost-35B` (`Qwen4-35B-A3B` ตัวปลดล็อกสาย Cybersecurity)**, **`Qwen4-35B-A3B` รุ่นมาตรฐาน**, หรือ **`Qwen3.8-Flash-Next`** แล้วต่อเข้า **Claude Code (`./colabccc`)** ผ่าน **Official SSH over WebSocket** ของ Google ในคำสั่งเดียว

<p align="center">
  <img src="assets/demo-colab-claude-code.jpg" alt="ตัวอย่างรันจริงบน Google Colab NVIDIA A100 40GB เชื่อมต่อ Claude Code" width="760" />
  <br />
  <sub><em>ตัวอย่างรันจริงบน Google Colab NVIDIA A100-SXM4-40GB (กิน VRAM ~22.7 GiB / 40 GiB โดยสตรีมตาราง PLE สดจาก NVMe) แล้วเชื่อม SSH Tunnel ลงมาใช้งานใน Claude Code</em></sub>
</p>

### จุดเด่นของโครงการ

- **รันรวดเดียวจบ End-to-End (`./run.sh`):** ตรวจเช็กเครื่อง Local (`claude` CLI ก่อนจองเครื่องเพื่อไม่ให้เสีย CU ฟรี, ติดตั้ง `google-colab-cli` อัตโนมัติผ่าน `uv`/`pipx`, สร้าง `~/.ssh/id_ed25519_colab` อัตโนมัติ), จอง GPU, Mount Google Drive, โหลด Weight ลง Local NVMe, เปิด SSH Tunnel บน `127.0.0.1:8000` และเข้าหน้า **Claude Code (`./colabccc`)** ทันที
- **Fast 31-Second GPU Waterfall (`H100 -> G4 -> A100 80G/40G -> L4`):** แก้ปัญหา `google-colab-cli` ค้าง retry ที่การ์ดใบเดิม ~201 วินาที (`COLAB_CLI_ASSIGN_RETRIES=0`), ไม่ส่ง `--high-mem` บนการ์ด single-shape ที่โดน Colab ดีด `HTTP 400`, และเก็บตก (adopt) เครื่องค้าง `[?]` อัตโนมัติ
- **2 Serving Engines แบบ Native 100% (ไม่ต้องใช้ Docker):** รัน **TensorFold Zig** (`FP8` + `DFlash2` / `NVFP4`, Paged KV `512K–1M`) บน `H100`/`G4` และรัน **ExLlamaV3 `v1.7.0`** ผ่าน prebuilt wheel (~15 วินาที ไม่ต้องคอมไพล์ CUDA, `4.00/3.50/2.00 bpw` + MTP + 4-bit KV) บน `A100`/`L4`/`T4`
- **สตรีมตาราง PLE สดจาก NVMe (`0 B` VRAM) + แคชบน Drive ข้ามรอบ 24 ชม.:** อ่านตาราง Per-Layer Embedding (`20.5–38.8 GiB`) ของ Qwen4 สดจาก Local NVMe ด้วย `pread()` ทำให้รัน `Cyber-Frost-35B` + Context `256K` บน A100 40 GB โดยกิน VRAM เพียง `~22.7 GiB` พร้อมเก็บไบนารี/wheel/cache ไว้บน Google Drive กันหายเวลา Colab รีเซ็ตทุก 24 ชั่วโมง
- **รองรับ Claude Code (`v2.1+`) และ OpenAI API พร้อม Security แบบ Fail-Closed:** สุ่มคีย์ 256-bit ประจำผู้ใช้ให้อัตโนมัติที่ `~/.config/colab-cyber/api_key` (mode `0600`), ตรวจ auth แบบ fail-closed constant-time (`Authorization: Bearer` และ `x-api-key`) + บล็อก cross-origin browser request, ตรวจ SHA-256 ครบทั้งไบนารี TensorFold และล้อ `ExLlamaV3 v1.7.0` ทั้ง 33 ไฟล์, ล้าง `HF_TOKEN` ก่อน `exec` เซิร์ฟเวอร์, และเปิด Claude Code ในโหมดปลอดภัย `acceptEdits` (แก้ไฟล์ลื่นแต่ถามก่อนรัน shell — กด `Shift+Tab` ใน UI หรือส่ง `--yolo` เพื่อเปิด bypass ได้ทันที) รองรับ Anthropic SSE เต็มรูปแบบ (`thinking`, `signature_delta`, `output_config.effort`, mid-turn `system`/`developer`, `tool_use`/`tool_reference` และ Vision)
- **ระบบกันเครดิตไหลทิ้ง (Zero-Leak Guardrails):** โหมด `--rm` ปิด Colab VM อัตโนมัติทันทีที่ออกจาก Claude Code, แจ้งเตือนเครื่องค้าง `[?]` ตอนสั่ง `./run.sh down`, พร้อม Claude Code `Stop` hook และรองรับ Headless ADC แยกบัญชี

---

## 1. เริ่มต้นใช้งาน (Quickstart)

### สิ่งที่ต้องมีล่วงหน้า

1. บัญชี Google ที่มี **Colab Compute Units > 0** (แถมมากับแพ็ก **Google AI Plus / Pro / Ultra** หรือซื้อ Colab Pay-As-You-Go) เพื่อปลดล็อก **Official SSH** และ GPU รุ่นใหญ่
2. เครื่อง **macOS หรือ Linux** (บน Windows แนะนำรันผ่าน **WSL2** เนื่องจาก `google-colab-cli` ต้นน้ำยังไม่รองรับ Windows แบบ Native) ที่ติดตั้ง:
   - `Python 3.10+`, `OpenSSH`, `curl` และ [`uv`](https://docs.astral.sh/uv/) (หรือ `pipx` สำหรับติดตั้ง `google-colab-cli` อัตโนมัติ)
   - [Claude Code CLI (`claude`)](https://code.claude.com/) (`curl -fsSL https://claude.ai/install.sh | bash` หรือ `npm install -g @anthropic-ai/claude-code`) — *ไม่ต้องลงก็ได้ถ้าต้องการเปิดเฉพาะ API Server ด้วย `--up-only`*

### รันคำสั่งเดียวจบ

```bash
git clone https://github.com/siamthanathack/sth-colab-cyber.git
cd sth-colab-cyber

# ค่าเริ่มต้น: Cyber-Frost-35B (Qwen4, Apache-2.0 ไม่ติด Gate) ไหลอัตโนมัติ H100 -> G4 -> A100 (80G/40G) -> L4 แล้วเปิด Claude Code ทันที
./run.sh
```

> [!NOTE]
> **ครั้งแรกที่รัน:** `google-colab-cli` จะพิมพ์ลิงก์ Google OAuth ให้กดอนุญาตแล้ววางโค้ดใน Terminal หนึ่งครั้ง จากนั้นเมื่อจอง GPU ได้ ระบบจะขึ้นลิงก์ Mount Google Drive (`colab drivemount`) และโหลด Weight (~55–57 GiB) ผ่านเน็ตภายใน GCP ลง NVMe ของ Colab ภายใน ~2–4 นาทีบน `H100`/`G4`/`A100`/`L4` (~35–40 นาทีถ้าโหลดใหม่บน `T4` 2-vCPU โดยไม่ใช้ `--cache-weights`) ก่อนเปิดเข้าหน้า Claude Code อัตโนมัติ

### สูตรคำสั่งยอดนิยม

```bash
# 1. โหมดประหยัดเครดิตสูงสุด: ปิด Colab VM และ Tunnel อัตโนมัติทันทีที่กดออกจาก Claude Code (ไม่ลืมปิดเครื่อง!)
./run.sh --rm

# 2. เจาะจงการ์ดจอที่ต้องการ (ตรวจชื่อเข้มงวด: T4 | L4 | G4 | A100 | H100)
./run.sh --gpu A100                    # ลอง A100 80GB (--high-mem) ก่อน ถ้าเต็มค่อยไหลมา A100 40GB
./run.sh --gpu H100                    # H100 80GB (TensorFold Zig FP8 + DFlash2)
./run.sh --gpu G4                      # RTX PRO 6000 Blackwell 96GB (TensorFold Zig FP8)
./run.sh --gpu L4                      # จอง L4 24GB ทันที (~3-5 CU/ชม., EXL3 3.5bpw, คิวว่างสูงช่วงบ่าย)

# 3. สำรองไฟล์ Weight ไว้บน Google Drive (/content/drive/MyDrive/colab-cyber/hf-mirror) ด้วย
./run.sh --cache-weights

# 4. สลับโมเดล: Qwen4-35B-A3B รุ่นมาตรฐาน หรือ Qwen3.8-Flash-Next NVFP4 (เฉพาะ G4 96GB)
./run.sh --profile qwen4
HF_TOKEN="$HF_TOKEN" ./run.sh --profile qwen38-flash-next   # ABLIT=1 overlay (ต้องกดรับสิทธิ์ RUA ฟรีบน HF ก่อน)
ABLIT=0 ./run.sh --profile qwen38-flash-next                # รุ่น stock NVIDIA NVFP4 ไม่ต้องใช้ HF_TOKEN

# 5. เปิดเฉพาะ API Server + SSH Tunnel (ไม่เข้า Claude Code) สำหรับ Cursor, Continue, OpenAI SDK หรือ curl
./run.sh --up-only

# 6. รัน Smoke Test 4 ด่าน (401 + math + tool call + Anthropic) แล้วส่ง Prompt แบบ One-shot เข้า Claude Code
./run.sh --smoke -- -p "Review auth.py for authorization bypasses"

# 7. เข้า Claude Code ซ้ำตอนที่เครื่อง Colab ยังเปิดค้างอยู่ (หรือผูกใน ~/.zshrc / ~/.bashrc)
./colabccc
# source /path/to/sth-colab-cyber/colabccc.zsh

# 8. สั่งปิดเครื่องให้สะอาด: ปิด SSH ControlMaster, หยุด Colab VM, และเช็กว่าไม่มี session ค้างกินเครดิต
./run.sh down
```

---

## 2. สถาปัตยกรรมและลำดับการทำงาน

> [!CAUTION]
> **ขอบเขตความลับของข้อมูล (Data Classification & Trust Boundary):** คำว่า "Loopback-Tunneled" หมายถึง **ไม่มี Public Endpoint ออกอินเทอร์เน็ต** — ทราฟฟิกวิ่งผ่าน `127.0.0.1` บน Official SSH-over-WebSocket, log เก็บใน RAM `tmpfs` (`0600`) และ prompt/ไฟล์ที่ Claude อ่าน **ไม่เคยถูกเขียนลง Google Drive** อย่างไรก็ตาม การประมวลผลยังเกิดขึ้นใน RAM/VRAM บน **Google Colab VM ของ Google** (ไม่ใช่ Zero-Knowledge ต่อ Google) **ห้ามส่งซอร์สโค้ดลูกค้า, รายงาน/หลักฐาน Pentest ที่ติด NDA, ข้อมูลส่วนบุคคลลูกค้า หรือ Production Credentials เข้าโมเดลบน Colab** — เหมาะสำหรับงานวิจัย Open-Source, CTF, Lab, และโค้ดที่ไม่ใช่ข้อมูลความลับลูกค้า (หากเป็นงานลูกค้า ให้รันบน Local / On-Prem GPU แทน)

### 2.1 ภาพรวม Trust Boundaries และเส้นทางข้อมูล (`Claude Code <-> MBP <-> Colab Project VM <-> Google Cloud`)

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
    DRIVE["Google Drive Cache (สำรองข้ามรอบ 24 ชม.)"]
    HF["Hugging Face Hub (57 GiB ภายใน 2-3 นาที)"]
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

### 2.2 ลำดับการทำงานตั้งแต่รัน `./run.sh` จนจบ Session

```mermaid
sequenceDiagram
  autonumber
  actor User as User / Claude Code
  participant MBP as MBP (./run.sh & OpenSSH)
  participant GCloud as Google Cloud (Colab, Drive, HF)
  participant VM as Colab Project VM (GPU & NVMe)

  User->>MBP: รัน ./run.sh (เลือก --profile / --gpu / --rm ได้)
  MBP->>MBP: ตรวจ claude CLI, colab CLI และกุญแจ ed25519 (0 CU ก่อนเริ่ม)
  MBP->>GCloud: เช็ก CU (colab usage) + Fast 31s GPU Waterfall (H100 -> G4 -> A100 -> L4)
  GCloud-->>VM: จัดสรร Colab GPU VM (ไม่มี Public IP, จำกัด 24 ชม./รอบ)
  MBP->>VM: เชื่อมผ่าน Official SSH over WebSocket (wss)
  MBP->>VM: Mount Google Drive (/content/drive/MyDrive/colab-cyber)
  MBP->>VM: อัปโหลด colab-serve.sh + exl3_gateway.py และเปิด tmux colab-cyber
  VM->>GCloud: ดึง Engine binary / ExLlamaV3 wheel / tokenizer-compat จาก Drive
  VM->>GCloud: โหลด Weight (~57.3 GiB) จาก Hugging Face ลง Local NVMe (2-3 นาที)
  MBP->>VM: เปิด OpenSSH ControlMaster (LocalForward 127.0.0.1 พอร์ต 8000)
  VM-->>MBP: เซิร์ฟเวอร์พร้อมใช้งาน (HTTP 200 บน /health)
  MBP->>User: เปิด Claude Code (./colabccc) พร้อม Auto-Detect Model & Context
  loop ใช้งาน Agentic Coding
    User->>MBP: ส่ง Prompt / Codebase Context
    MBP->>VM: POST /v1/messages (Anthropic SSE + TENSORFOLD_API_KEY)
    VM-->>MBP: สตรีม thinking + text + tool_use (อ่าน PLE สดจาก NVMe)
    MBP-->>User: รันเครื่องมือบนเครื่อง MBP (Read/Edit/Bash) แล้วส่ง tool_result กลับ
  end
  User->>MBP: ออกจาก Claude Code (--rm) หรือสั่ง ./run.sh down
  MBP->>GCloud: ปิด SSH ControlMaster + colab stop -s llm + ยืนยัน 0 session ค้าง
```

---

## 3. Serving Framework, Quantization และ Model ที่มีให้เลือก

[`colab-serve.sh`](colab-serve.sh) จะตรวจสอบสถาปัตยกรรม GPU (`Compute Capability sm_*`) และ Free VRAM ของเครื่อง Colab ที่จองได้จริง แล้วจับคู่ **Serving Framework + Quantization + Speculative Drafter + Context Window** ที่เหมาะที่สุดให้อัตโนมัติ:

```mermaid
flowchart LR
  START["--profile (cyber / qwen4 / qwen38)"] --> GPU{"GPU ที่จองได้"}
  GPU -->|"H100 80GB (sm_90) หรือ G4 96GB (sm_120)"| PCHECK{"โปรไฟล์"}
  PCHECK -->|"cyber / qwen4"| TF_FP8["TensorFold Zig: FP8 + DFlash2 (512K-1M KV)"]
  PCHECK -->|"qwen38 (เฉพาะ G4)"| TF_FP4["TensorFold Zig: NVFP4 + ABLIT (262K-1M KV)"]
  GPU -->|"A100 80/40GB (sm_80)"| EXL_24["ExLlamaV3 + Gateway: EXL3 4.00bpw + MTP (512K/256K)"]
  GPU -->|"L4 24GB (sm_89)"| EXL_35["ExLlamaV3 + Gateway: EXL3 3.50bpw + MTP (128K)"]
  GPU -->|"T4 16GB (sm_75)"| EXL_20["ExLlamaV3 + Gateway: EXL3 2.00bpw + MTP (64K)"]
```

### 3.1 2 Serving Frameworks แบบ Native (ทำไมไม่ใช้ Docker / vLLM ทั่วไปบน Colab?)

Google Colab VM รันอยู่ใน unprivileged container ที่ **ไม่มี `dockerd`** จึงรันสูตร `docker run --gpus` ทั่วไปไม่ได้ แต่เปิด CUDA 13 (`nvcc`) และ GPU ให้ `root` ใช้งานโดยตรง โครงการนี้จึงรันแบบ **Native 100%** แยกเป็น 2 เอ็นจินตามความสามารถของการ์ดจอ:

| Serving Framework | การ์ดที่ใช้ | วิธีติดตั้ง & เวลาเปิดรอบถัดไป | API & ความสามารถหลัก |
| --- | --- | --- | --- |
| **1. `TensorFold Zig` (`tensorfold-native`)** | `H100` (`sm_90`, 80 GB)<br/>`G4` (`sm_120`, 96 GB) | คอมไพล์ Native ด้วย Zig `0.17.0` + CUDA SASS (`-Dsm=90`/`120`, `-Dcpu=x86_64_v3`) ครั้งแรก แล้วบีบอัดเก็บใน Google Drive (`~2 วินาที` restore ในวันถัดไป) | เสิร์ฟทั้ง **OpenAI API** และ **Anthropic `/v1/messages` แบบ Native**, `xgrammar v0.2.8` JSON/Tool grammar, Virtual-Paged FP8 KV Cache (`PARALLEL=8` บน H100 / `12` บน G4, Context `512K–1M`), Host RAM Prompt Cache (`16 GiB`), Speculative Decoding (`DFlash2`), Vision (และวิดีโอ `libtfvideo` บน `qwen38`), สตรีมตาราง PLE/N-gram จาก NVMe ด้วย `pread()` |
| **2. `ExLlamaV3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py)** | `A100` (`sm_80`, 40/80 GB)<br/>`L4` (`sm_89`, 24 GB)<br/>`T4` (`sm_75`, 16 GB) | ติดตั้งผ่าน **Prebuilt Linux `x86_64` Wheel** (~15 วินาที, **ไม่ต้องคอมไพล์ CUDA/Zig**, **ตรวจ SHA-256 ครบทุกไฟล์**) และแคชไฟล์ `.whl` (~180 MiB) ไว้ใน Google Drive | รัน `Qwen4MoeModel` + Vision (`Qwen4MoeVLModel`) + **Built-in MTP Speculative Drafting (`Qwen4ExpMTPModel`)** + 4-bit Integer KV Cache (`-cq 4`) + สตรีม `PLELayer` (~38.8 GiB) สดจาก NVMe; ตัว [`exl3_gateway.py`](exl3_gateway.py) ทำหน้าที่ backport แพตช์ Qwen4 (`GatedResidual` + MTP RMS norm) ลงบน wheel `v1.7.0`, ตรวจ `TENSORFOLD_API_KEY` แบบ fail-closed constant-time + บล็อก browser `Origin:` CSRF, และแปลง **Anthropic `/v1/messages` + SSE** (`thinking`, `signature_delta`, `output_config.effort`, mid-turn `system` reminder, `tool_use`/`tool_result`) ให้ **Claude Code** ทำงานเหมือน `tensorfold-native` ทุกประการ |

### 3.2 รูปแบบ Quantization & KV Cache ทั้ง 5 ระดับ

| Quantization Format | KV Cache & Drafter | การ์ดที่ใช้ (Auto-select ตาม VRAM) | ขนาดบนดิสก์ (NVMe) | VRAM โมเดล (โดยประมาณ) | Context เริ่มต้น | จุดเด่น / เหมาะกับใคร |
| --- | --- | --- | --- | --- | --- | --- |
| **`FP8` (`E4M3`)** | FP8 Paged KV + `DFlash2` | `H100` (80 GB), `G4` (96 GB) | ~57.5 GiB *(+ ~20.5 GB PLE บน NVMe)* | ~36 GiB (+ 0.75 GiB DFlash2) | `512K` (สูงสุด `1M`) | คุณภาพใกล้เคียง BF16 ต้นฉบับที่สุด, รองรับ 8–12 streams พร้อมกัน |
| **`NVFP4` (`ModelOpt FP4` + `MXFP8`)** | FP8 KV + Built-in Draft | เฉพาะ `G4` (96 GB Blackwell) | ~96 GiB *(+ 26.8 GiB n-gram บน NVMe)* | ~76 GiB | `262K` (`1M` ด้วย `YARN=1`) | ใช้กับ `Qwen3.8-Flash-Next` เท่านั้น (~271 tok/s เดี่ยว) |
| **`EXL3 4.00 bpw` (`24GB` tier)** | 4-bit KV (`-cq 4`) + MTP | `A100` 80/40 GB (`Free >= 32,000 MiB`) | 57.28 GiB *(~38.8 GiB PLE บน NVMe)* | ~18.5–19.2 GiB *(รวม 256K KV ~22.7 GiB)* | `512K` (80 GB) / `256K` (40 GB) | รุ่น EXL3 ที่ละเอียดที่สุดของ Qwen4; สมดุลคุณภาพ + Context ยาวบน A100 |
| **`EXL3 3.50 bpw` (`3.5bpw` tier)** | 4-bit KV (`-cq 4`) + MTP | `L4` 24 GB (`Free 20,000–31,999 MiB`) | 55.34 GiB | ~16.6 GiB | `128K` | แม่นยำ Tool Calling Top-1 ถึง **`98.98%`**, กินเครดิตต่ำมาก (~3.0–4.8 CU/ชม.) |
| **`EXL3 2.00 bpw` (`2.0bpw` tier)** | 4-bit KV (`-cq 4`) + MTP | `T4` 16 GB (`Free 14,000–19,999 MiB`) | 49.59 GiB | ~10.5 GiB *(รวม 64K KV + MTP ~13.0 GiB)* | `64K` | ประหยัดเครดิตที่สุด (~1.3–2.0 CU/ชม., decode ~30 tok/s) สำหรับงานเบา ๆ หรือทดลองระบบ |

### 3.3 ตระกูลโมเดล (Models) ที่มีให้เลือกใช้

1. **`Cyber-Frost-35B` (`--profile cyber`, ค่าเริ่มต้น — Apache-2.0 ไม่ต้องใช้ `HF_TOKEN`)**
   - พัฒนาต่อยอดจาก **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`: พารามิเตอร์รวม 35B แต่เรียกใช้จริงเพียง **3B active parameters/token**) โดยทีม Blackfrost-AI จูนปลดล็อกเฉพาะทางสาย **Cybersecurity / Pentest / Reverse Engineering / Exploit Analysis**
   - รองรับ Thinking (`high` effort), Tool Calling สำหรับ Agentic Coding และ Vision อ่านภาพหน้าจอ/ไดอะแกรม ใช้ได้กับ **ทุกการ์ดจอใน Colab**
2. **`Qwen4-35B-A3B` รุ่นมาตรฐาน (`--profile qwen4` — Apache-2.0 ไม่ต้องใช้ `HF_TOKEN`)**
   - โมเดล Official จากทีม Qwen (`Qwen/Qwen4-35B-A3B-FP8` + `RadixArk/Qwen4-35B-A3B-Dflash2` บน `H100`/`G4` และ `Mia-AiLab/Qwen4-35B-A3B-EXL3-*` บน `A100`/`L4`/`T4`) เหมาะสำหรับงานเขียนโค้ดทั่วไปและการเปรียบเทียบผลลัพธ์
3. **`Qwen3.8-Flash-Next` (`--profile qwen38-flash-next` — เฉพาะการ์ด `G4` 96 GB Blackwell)**
   - `nvidia/Qwen3.8-Flash-Next-FP4-Local` บน `TensorFold Zig v1.1.4` + 25 patches (รองรับสูงสุด 50 ภาพและ 4 วิดีโอ) เลือกได้ระหว่าง `ABLIT=1` (ทับเลเยอร์ MXFP8 `o_proj` 24 เลเยอร์เพื่อปลดล็อก refusal ต้องกดรับ RUA ฟรีและส่ง `HF_TOKEN`) หรือ `ABLIT=0` (รุ่น Stock NVIDIA ไม่ต้องใช้ `HF_TOKEN`)

### 3.4 ตารางสรุปโปรไฟล์ทั้งหมด (`--profile`)

| `MODEL_PROFILE` (และชื่อย่อ) | Engine & Checkpoint (Pinned SHA) | การ์ดที่รองรับ | Context & หมายเหตุ |
| --- | --- | --- | --- |
| **`cyber`** *(ค่าเริ่มต้น)* (`cyber-frost`) | **H100/G4:** `Blackfrost-AI/Cyber-Frost-35B-FP8` + `Cyber-Frost-35B-DFlash2` (TensorFold)<br/>**A100/L4/T4:** `Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw}` (ExLlamaV3 `v1.7.0` + MTP) | **`H100 -> G4 -> A100 -> L4`** *(+ `T4` เมื่อส่ง `--gpu T4`)* | Apache-2.0 ไม่ต้องใช้ `HF_TOKEN`; ไม่ต้องคอมไพล์บน A100/L4/T4 |
| **`qwen4`** | **H100/G4:** `Qwen/Qwen4-35B-A3B-FP8` + `RadixArk/Qwen4-35B-A3B-Dflash2`<br/>**A100/L4/T4:** `Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw}` | **`H100 -> G4 -> A100 -> L4`** *(+ `T4` เมื่อส่ง `--gpu T4`)* | รุ่นมาตรฐาน Qwen4-35B-A3B, Apache-2.0 ไม่ต้องใช้ `HF_TOKEN` |
| **`cyber-frost-35b-fp8`** | [`Blackfrost-AI/Cyber-Frost-35B-FP8`][cyber-frost-hf] @ `dd99f578` + bundled `dflash2/` | เฉพาะ **`H100`** & **`G4`** | `512K` (สูงสุด `1M`), `PARALLEL=8` (`H100`) / `12` (`G4`) |
| **`qwen4-35b-fp8`** (`qwen4-fp8`) | [`Qwen/Qwen4-35B-A3B-FP8`][qwen4-hf] @ `4d35041f` + [`RadixArk/Qwen4-35B-A3B-Dflash2`][qwen4-dflash-hf] | เฉพาะ **`H100`** & **`G4`** | `512K` (สูงสุด `1M`), `PARALLEL=8` (`H100`) / `12` (`G4`) |
| **`qwen4-th-fp8`** (`qwen4-th`, `th`, `thai`) | [`9meo/Qwen4-35B-A3B-TH-FP8`][qwen4-th-hf] @ `d733c54f` + [`RadixArk/Qwen4-35B-A3B-Dflash2`][qwen4-dflash-hf] | เฉพาะ **`H100`** & **`G4`** | Qwen4-35B-A3B-FP8 รุ่นมาตรฐานที่ซ่อม `lm_head` (กันไม่ให้ตัวอักษรภาษาอื่นหลุดเข้ามาในคำตอบภาษาไทย); ไม่ต้องใช้ `HF_TOKEN` |
| **`cyber-frost-35b-exl3`** (`cyber-exl3`) | [`Mia-AiLab/Cyber-Frost-35B-EXL3-{24GB,3.5bpw,2.0bpw}`][cyber-exl3-24gb] via `exllamav3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py) | **`A100`**, **`L4`**, **`T4`** (`sm_75+`) | `512K` (`A100` 80G) / `256K` (`A100` 40G) / `128K` (`L4`) / `64K` (`T4`), `-cq 4` |
| **`qwen4-35b-exl3`** (`qwen4-exl3`) | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-{24GB,3.5bpw,2.0bpw}`][qwen4-exl3-24gb] via `exllamav3 v1.7.0` + [`exl3_gateway.py`](exl3_gateway.py) | **`A100`**, **`L4`**, **`T4`** (`sm_75+`) | ขนาด Context ตาม VRAM เหมือน `cyber-frost-35b-exl3` |
| **`qwen38-flash-next`** (`qwen38`) | [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) + `ABLIT=1` overlay | เฉพาะ **`G4`** (`96 GB`, `sm_120`) | `262K` (`1M` ด้วย `YARN=1`), TensorFold Zig v1.1.4 + 25 patches |
| **`auto`** | ไหลตาม `G4 -> H100 -> A100 -> L4` (เลือก `qwen38` บน `G4` ถ้ามี `HF_TOKEN`/sidecar หรือไหลไป `cyber-frost-35b-fp8`) | `G4 -> H100 -> A100 -> L4` | เหมาะสำหรับคนที่มี `HF_TOKEN` ของ `ABLIT=1` บน G4 |

---

## 4. แพ็กเกจ Google AI, อัตราเผา CU และชั่วโมงรัน A100

### 4.1 แพ็กเกจ Google AI Plans (ราคาไทย — Fact-Checked)

ยืนยันข้อมูลจากหน้า [Google AI Plans (Thailand)][google-ai-plans] (ราคาและโควตาอาจเปลี่ยนแปลงตามประกาศของ Google):

| แพ็กเกจ | ราคาไทย/เดือน | Colab Compute Units | สะสมทบยอด (FIFO 90 วัน) | Google Cloud Credits (GDP) | พื้นที่ Google One |
| --- | --- | --- | --- | --- | --- |
| **Google AI Plus** | `฿189/เดือน` | **50 CU/เดือน** | สูงสุด ~150 CU | — | 400 GB / 2 TB |
| **Google AI Pro** | `฿750/เดือน` | **200 CU/เดือน** | สูงสุด ~600 CU | `$10/เดือน` | 5 TB |
| **Google AI Ultra 5x** | `฿3,500/เดือน` | **1,000 CU/เดือน** | สูงสุด ~3,000 CU | `$40/เดือน` | 20 TB |
| **Google AI Ultra 20x** | `฿7,500/เดือน` | **2,000 CU/เดือน** | สูงสุด ~6,000 CU | `$100/เดือน` | 30 TB |

### 4.2 ตาราง GPU ทั้งหมดที่ `google-colab-cli` รองรับและอัตราเผาเครดิต

> [!WARNING]
> **กับดักชื่อ `--gpu` ของ `google-colab-cli`:** CLI ต้นน้ำรองรับเฉพาะ 5 ชื่อด้านล่าง (`T4`, `L4`, `G4`, `A100`, `H100`) หากพิมพ์ชื่อนอกลิสต์เช่น `--gpu RTX6000` ตัว CLI จะ **แอบ fallback ไปจอง `A100` เงียบ ๆ** — สคริปต์ `./run.sh` และ `./operate.sh` บล็อกชื่อนอกลิสต์ทันทีเพื่อกันพลาด

| Flag `--gpu` | ฮาร์ดแวร์ & VRAM | อัตราเผา CU/ชม. (Dynamic)* | โมเดลเริ่มต้น (`--profile cyber`) | งานที่เหมาะ |
| --- | --- | --- | --- | --- |
| `T4` | NVIDIA T4 (`16 GB`, `sm_75`) | ~1.3–2.0 CU/hr *(วัดจริง: `1.32 CU/hr`)* | `Cyber-Frost-35B-EXL3-2.0bpw` (`64K` ctx, `~30 tok/s`) | Whisper, embeddings, ทดสอบเบา ๆ |
| `L4` | NVIDIA L4 (`24 GB`, `sm_89`) | ~3.0–4.8 CU/hr | `Cyber-Frost-35B-EXL3-3.5bpw` (`128K` ctx, `98.98%` tools Top-1) | คิวว่างช่วงบ่าย, ประหยัด CU |
| `G4` | **RTX PRO 6000 Blackwell** (`96 GB`, `sm_120`) | ~9.0–11.0 CU/hr | `Cyber-Frost-35B-FP8` (`512K–1M`) หรือ `Qwen3.8-Flash-Next` NVFP4 | คุ้ม CU ต่อ VRAM ที่สุด, `PARALLEL=12` |
| `A100` | NVIDIA A100 (`40 / 80 GB`, `sm_80`) | ~9.6–15.0 CU/hr *(วัดจริง 40 GB: `9.59 CU/hr`)* | `Cyber-Frost-35B-EXL3-24GB` `4.00bpw` (`256K` / `512K` ctx) | คิวว่างกว่า H100/G4, รองรับ `--high-mem` |
| `H100` | NVIDIA H100 (`80 GB`, `sm_90`) | ~18.0 CU/hr | `Cyber-Frost-35B-FP8` + `DFlash2` (`512K–1M`, 3.35 TB/s HBM3) | ความเร็ว FP8 สูงสุด, `PARALLEL=8` |

*\*อัตราเผา Compute Units ของ Colab ปรับขึ้นลงแบบไดนามิกตามปริมาณการใช้งานของ Google เช็กเรตจริงขณะรันได้ตลอดด้วย `./run.sh status` หรือ `colab usage`*

### 4.3 เจาะลึกชั่วโมงรัน `A100` ต่อเดือน

| กรณีการใช้งาน A100 | อัตราเผา CU/ชม. | Ultra 20x (`2,000 CU/เดือน`) | Ultra 5x (`1,000 CU/เดือน`) | AI Pro (`200 CU/เดือน`) |
| --- | --- | --- | --- | --- |
| **ค่าจริงที่วัดได้ (`colab usage`, A100 40GB Standard)** | **`9.59 CU/hr`** (~9.6) | **~208.5 ชม.** (**8 วัน 16 ชม.**) | ~104.3 ชม. (4 วัน 8 ชม.) | ~20.8 ชม. |
| **เรตประเมินช่วงบน A100 40GB Standard** | **`10.5 CU/hr`** | **~190.5 ชม.** (**7 วัน 22 ชม.**) | ~95.2 ชม. (3 วัน 23 ชม.) | ~19.0 ชม. |
| **ค่าเฉลี่ยกลาง (ผสม Standard / High-Mem)** | **`12.5 CU/hr`** | **160.0 ชม.** (**6 วัน 16 ชม.**) | 80.0 ชม. (3 วัน 8 ชม.) | 16.0 ชม. |
| **รุ่น A100 80GB หรือเปิด `--high-mem`** | **`15.0 CU/hr`** | **~133.3 ชม.** (**5 วัน 13 ชม.**) | ~66.7 ชม. (2 วัน 19 ชม.) | ~13.3 ชม. |

> [!TIP]
> ถ้าเปิดใช้งานจริง **วันละ 6 ชั่วโมง** แล้วปิดเครื่องทุกครั้งหลังเลิกใช้ (`180 ชม./เดือน`) โควตาของ **Google AI Ultra 20x** อยู่ได้สบายทั้งเดือนและยังมีเครดิตเหลือทบไปเดือนถัดไปได้อีกครับ

### 4.4 กฎเหล็ก 4 ข้อก่อนพึ่งพา Colab ใช้งานจริง

1. **ตัดรอบ Session สูงสุดที่ 24 ชั่วโมง:** ต่อให้มี Compute Units เหลือ Colab จะรีเซ็ต VM ทุก 24 ชม. และล้าง `/content` กับ `/opt` ทิ้งทั้งหมด ต้องต่อ session ใหม่วันละครั้งด้วย `./run.sh` (ซึ่งจะดึง Engine/Wheel/Cache จาก `/content/drive/MyDrive/colab-cyber` กลับมาให้อัตโนมัติ)
2. **เปิดทิ้งไว้เฉย ๆ ก็กินเครดิตตลอดเวลา (Idle Burn):** แม้ `GPU-Util = 0%` ระบบจะหัก CU ต่อเนื่องตามเวลาที่เปิดเครื่องจนกว่าจะสั่งปิด **ต้องรัน `./run.sh down` ทุกครั้งหลังเลิกใช้** หรือเปิดด้วย `./run.sh --rm` เพื่อปิดเครื่องอัตโนมัติทันทีที่ออกจาก Claude Code
3. **เครดิตเหลือทบยอดได้ 90 วัน (FIFO Rollover):** เครดิตแต่ละเดือนมีอายุ 90 วันและตัดก้อนเก่าสุดก่อน (สะสมได้สูงสุดราว 3 เท่าของโควตารายเดือน)
4. **ผูกกับบัญชี Google หลักเท่านั้น:** Colab Compute Units และ Google Developer Program Cloud Credits แชร์ข้ามสมาชิก Google One Family ไม่ได้

---

## 5. Fact-Check เชิงเทคนิคและคำถามที่พบบ่อย

1. **ทำไมไฟล์ Weight หนัก `~57.3 GiB` แต่รันบน A100 40 GB กิน VRAM แค่ `~22.7 GiB` (`23,290 MiB / 40,960 MiB`)?**
   - ขนาดไฟล์จริงบน Hugging Face: `Mia-AiLab/Cyber-Frost-35B-EXL3-24GB` ขนาด **`57.28 GiB` (`61.50 GB`)** และ `Blackfrost-AI/Cyber-Frost-35B-FP8` ขนาด **`57.53 GiB` (`61.77 GB`)** (โหลดผ่านท่อ GCP ลง NVMe ใน ~2–3 นาที)
   - สถาปัตยกรรม `Qwen4-35B-A3B` แยกตาราง Per-Layer Embedding (PLE) (~38.8 GiB ใน EXL3 / ~20.5 GB ใน FP8) ไว้บน **Local NVMe SSD** แล้วอ่านสดตอน decode ด้วย `pread()` (**กิน VRAM `0 B`**) ส่วนที่อยู่บน VRAM จริง ๆ จึงมีแค่ตัวโมเดล EXL3 `4.00 bpw` + MTP + Vision (~19.2 GiB) และ KV Cache `256K` 4-bit (~3.5 GiB) เท่านั้น
2. **ทำไมต้องเก็บ Active Weights ไว้บน Local NVMe ห้ามรันสดบน Google Drive FUSE?**
   - การสตรีมตาราง PLE 20–39 GiB ผ่าน Google Drive FUSE (`/content/drive`) จะติด network RPC จน decode ช้าลงมาก และ Drive FUSE ไม่รองรับ POSIX symlink (`EOPNOTSUPP`) สคริปต์จึงบังคับรันจาก `/content/colab-cyber/hf-cache` บน Local NVMe เสมอ แล้วใช้ `/content/drive/MyDrive/colab-cyber` เก็บ Engine/Wheel/Cache (และเลือกเปิด `--cache-weights` เพื่อสำรอง Weight ไว้บน Drive ได้)
3. **SSH เข้า Google Colab ได้ยังไงโดยไม่มี Public IP และไม่ต้องใช้ `ngrok`?**
   - บัญชีที่มี Paid Compute Units > 0 จะปลดล็อก **Official SSH over Authenticated WebSocket (`wss://`)** ผ่าน [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (`colab ssh --proxy-mode`)
   - Colab SSH รับเฉพาะกุญแจ **`ed25519` หรือ `ecdsa`** (`ssh-rsa` โดนปฏิเสธ `HTTP 400` — `./run.sh` สร้าง `~/.ssh/id_ed25519_colab` ให้อัตโนมัติ) และสคริปต์ใช้ OpenSSH `ControlMaster` รวมทุกคำสั่งไว้ในท่อ WebSocket เดียวเพื่อไม่ให้ชนลิมิต `HTTP 429`
4. **ทำไมช่วงบ่ายกด `H100` / `G4` มักขึ้น `HTTP 503` แล้วไหลมาได้ `A100` แทน?**
   - การ์ดรุ่นท็อปอยู่ใน unreserved dynamic pool ช่วงคิวเต็ม `google-colab-cli` จะพิมพ์ข้อความเตือน Terms-of-Service สำเร็จรูปออกมาทุกครั้งที่เจอ `HTTP 503` แม้บัญชีจะมีสิทธิ์ครบแล้ว (เช็ก `Eligible GPUs` ได้ด้วย `./run.sh check-account`) สคริปต์จึงเช็กเร็วการ์ดละ ~31 วินาที (`COLAB_CLI_ASSIGN_RETRIES=0`) แล้วไหลลง `A100` / `L4` ให้อัตโนมัติ

---

## 6. โครงสร้างโปรเจกต์, CLI และการใช้งานขั้นสูง

### โครงสร้างไฟล์ใน Repository

```text
sth-colab-cyber/
├── run.sh               # คำสั่งเดียวจบ End-to-End (Preflight -> GPU -> Drive -> Tunnel -> Claude Code)
├── operate.sh           # ตัวคุม Lifecycle ครบชุด (up, code, status, smoke, down, check-account, adopt, ...)
├── colab-serve.sh       # สคริปต์รันฝั่ง Colab VM (TensorFold Zig บน H100/G4 + ExLlamaV3 v1.7.0 บน A100/L4/T4)
├── exl3_gateway.py      # เกตเวย์ OpenAI + Anthropic /v1/messages พร้อม Auth และแพตช์ Qwen4 สำหรับ ExLlamaV3
├── colabccc             # ตัวเปิด Claude Code แบบรันตรง (รองรับ macOS Bash 3.2 และ Linux)
├── colabccc.zsh         # Wrapper สำหรับ source ใน ~/.zshrc หรือ ~/.bashrc (คง $PWD ของผู้ใช้ไว้)
├── test_colab_cyber.py                 # ชุดทดสอบ Offline 33 เทสต์ (ไม่แตะ Colab / ไม่เสียเครดิต)
├── assets/demo-colab-claude-code.jpg   # ภาพตัวอย่างรันจริงบน A100 + Claude Code
├── README.md                           # คู่มือภาษาอังกฤษ (English)
├── README.th.md                        # คู่มือภาษาไทย
└── LICENSE                             # Apache License 2.0
```

### เชื่อมต่อจาก OpenAI SDK / Cursor / `curl`

```bash
./run.sh --up-only

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.config/colab-cyber/api_key)"   # คีย์ 0600 ที่สุ่มให้อัตโนมัติ (หรือกำหนด TENSORFOLD_API_KEY เอง)

curl -sS http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $OPENAI_API_KEY"
```

### ติดตั้ง SSH Alias (`ssh colab-cyber`) เพื่อดู Log / `nvidia-smi`

```bash
./operate.sh install-ssh-config   # เพิ่ม Host colab-cyber เข้า ~/.ssh/config แบบ idempotent
ssh colab-cyber                   # เกาะ ControlMaster เดิมไม่ชน HTTP 429
# เมื่อเข้าไปใน VM:
#   tail -f /content/colab-cyber/serve.log
#   tmux attach -t colab-cyber    # ออกโดยไม่ปิดเซิร์ฟเวอร์: กด Ctrl+B แล้วกด D
```

### คำสั่งจัดการระบบและตัวแปร Environment หลัก

```bash
./run.sh check-account       # เช็กเครดิตคงเหลือ, Eligible GPUs ของบัญชี และ session ทั้งหมด
./run.sh status              # เช็ก SSH ControlMaster, สถานะ VM, burn rate และ /health
./run.sh smoke               # ทดสอบ 4 ด่าน: 401 wrong-key + random math + tool call + Anthropic /v1/messages
./run.sh adopt               # เก็บตก orphan [?] runtime ที่ค้างอยู่ให้กลับมาเป็น session 'llm'
./run.sh down                # ปิด SSH ControlMaster + colab stop -s llm + ยืนยัน 0 session ค้าง
./run.sh install-skill all   # ติดตั้ง colab-operator SKILL.md ให้ Claude Code / Codex / .agents
./run.sh print-claude-hook   # พิมพ์ Claude Code Stop hook JSON เตือนถ้ายังมี Colab VM เปิดค้างอยู่
```

| Environment Variable | ค่าเริ่มต้น | หน้าที่ |
| --- | --- | --- |
| `MODEL_PROFILE` | `cyber` | โปรไฟล์โมเดล (`cyber`, `qwen4`, `cyber-frost-35b-fp8`, `qwen4-35b-fp8`, `qwen4-th-fp8`, `cyber-frost-35b-exl3`, `qwen4-35b-exl3`, `qwen38-flash-next`, `auto`) |
| `COLAB_GPU` | `auto` | เลือกรุ่นการ์ดจอ (`auto`, `T4`, `L4`, `G4`, `A100`, `H100`) |
| `COLAB_WAIT_MINUTES` | `20` (`run.sh`) / `0` (`operate.sh`) | ระยะเวลา retry (นาที) เมื่อ pool คืน `HTTP 503` |
| `COLAB_PORT` | `8000` | พอร์ต SSH Tunnel ฝั่ง Local และ Loopback ฝั่ง VM |
| `TENSORFOLD_API_KEY` | `auto` (`~/.config/colab-cyber/api_key`) | คีย์ 256-bit ประจำผู้ใช้สำหรับยืนยันตัวตน `/v1/*` แบบ fail-closed constant-time |
| `CACHE_WEIGHTS_ON_DRIVE` | `0` | ตั้ง `1` (หรือ `--cache-weights`) เพื่อสำรองไฟล์ Weight ลง Google Drive |
| `COLABCCC_EFFORT` | `high` | ระดับการคิดของ Claude Code (`low`, `medium`, `high`, `max`) |
| `COLABCCC_PERMISSION_MODE` | `acceptEdits` | โหมดสิทธิ์เริ่มต้นแบบปลอดภัย (แก้ไฟล์อัตโนมัติ ถามก่อนรัน shell; กด `Shift+Tab` ใน UI เพื่อสลับโหมด bypass ได้) |
| `COLABCCC_ALLOW_SKIP_TOGGLE` | `1` | ตั้ง `0` หากต้องการปิด `--allow-dangerously-skip-permissions` (ไม่ให้กด `Shift+Tab` เปิด bypass ใน UI) |
| `COLABCCC_SKIP_PERMISSIONS` | `0` | ตั้ง `1` (หรือส่ง `--yolo`) เพื่อเปิด `--dangerously-skip-permissions` เต็มรูปแบบ |

### ตั้งค่า Headless ADC แยกจากบัญชีงาน (`gcloud`)

แยกไฟล์ ADC ส่วนตัวไม่ให้ทับ `~/.config/gcloud/application_default_credentials.json` ของบัญชีงานประจำ:

```bash
mkdir -p ~/.config/colab-cli/gcloud && chmod 700 ~/.config/colab-cli/gcloud

CLOUDSDK_CONFIG=~/.config/colab-cli/gcloud \
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

chmod 600 ~/.config/colab-cli/gcloud/application_default_credentials.json
```

`operate.sh` และ `run.sh` จะตรวจพบไฟล์นี้ (หรือ `COLAB_ADC_FILE`) และเปิด `--auth=adc` ให้อัตโนมัติ

### การตรวจสอบและชุดทดสอบแบบ Offline

```bash
bash -n colab-serve.sh operate.sh run.sh colabccc
/bin/bash -n colab-serve.sh operate.sh run.sh colabccc
shellcheck colab-serve.sh operate.sh run.sh colabccc
zsh -n colabccc.zsh && /bin/bash -n colabccc.zsh
ruff check exl3_gateway.py test_colab_cyber.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s . -p 'test_*.py' -v
```

---

## 7. เครดิตและสัญญาอนุญาต

### พัฒนาและดูแลโดย

**[Siam Thanat Hack Co., Ltd. (STH)](https://sth.sh)** — Cybersecurity Consulting, Penetration Testing & Offensive AI Research

### ขอบคุณโครงการ Open-Source ต้นน้ำ

- [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) — Official Colab CLI & SSH-over-WebSocket bridge
- [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) & [`MiaAI-Lab`](https://github.com/MiaAI-Lab) — TensorFold Zig inference engine, Qwen4/Qwen3.8 recipes และ EXL3 checkpoints
- [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) — ExLlamaV3 quantization และ Qwen4 MoE/MTP runtime
- [`Qwen`](https://huggingface.co/Qwen), [`Blackfrost-AI`](https://huggingface.co/Blackfrost-AI) และ [`RadixArk`](https://huggingface.co/RadixArk) — `Qwen4-35B-A3B`, `Cyber-Frost-35B` และ `DFlash2` drafters

### สัญญาอนุญาต (License)

เผยแพร่ภายใต้สัญญาอนุญาต **Apache License 2.0** — ดูรายละเอียดเพิ่มเติมใน [LICENSE](LICENSE)

[google-ai-plans]: https://one.google.com/intl/en_th/about/google-ai-plans/
[cyber-frost-hf]: https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8
[qwen4-hf]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
[qwen4-th-hf]: https://huggingface.co/9meo/Qwen4-35B-A3B-TH-FP8
[qwen4-dflash-hf]: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
[cyber-exl3-24gb]: https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-24GB
[qwen4-exl3-24gb]: https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB
