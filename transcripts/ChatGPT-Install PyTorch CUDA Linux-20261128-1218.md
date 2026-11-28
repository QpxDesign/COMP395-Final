# Install PyTorch CUDA Linux

**User:** Anonymous  
**Created:** 11/22/2026 18:43:01  
**Updated:** 11/22/2026 18:48:38  
**Exported:** 11/28/2026 12:18:12  
**Link:** [https://chatgpt.com/c/6b03a833-d694-83e8-803d-6ca49baef52c](https://chatgpt.com/c/6b03a833-d694-83e8-803d-6ca49baef52c)  

## Prompt:
11/22/2026, 6:43:26 PM

get cuda working with PyTorch on linux system with cuda version 12.9 (per nvitop)

## Response:
11/22/2026, 6:43:29 PM · gpt-6

> **Recommending PyTorch setup**
>
> I’m checking PyTorch’s current supported CUDA wheels. Since `nvitop` reports driver capability rather than your installed toolkit, I’m verifying whether `cu128` is the practical choice and will include a simple GPU test.
>
> **Recommended a PyTorch setup**
>
> 
>
> **Searched 3 websites**
>
> 
>
> Worked for 4s

The key thing is that **you generally do not need to install the CUDA Toolkit separately to use CUDA with PyTorch**\.

If `nvitop` reports CUDA 12.9, that's likely the maximum CUDA version supported by your installed NVIDIA driver (`nvidia-smi` reports this too). PyTorch can use its own bundled CUDA runtime, provided your NVIDIA driver is sufficiently recent.

I'd recommend installing a PyTorch build with CUDA 12.8 or another CUDA version supported by your driver, rather than trying to compile PyTorch against your system's CUDA installation.

## 1\. Check your NVIDIA driver

Run\:

```bash
nvidia-smi
```

Look for\:

```text
Driver Version: ...
CUDA Version: 12.9
```

The CUDA Version shown here is the maximum CUDA runtime version supported by the driver, not necessarily the version of the CUDA Toolkit installed on your system.

## 2\. Install PyTorch with CUDA support

As of November 2026, the official PyTorch 2.9.1 releases provide CUDA 12.8 and CUDA 13.0 builds, rather than CUDA 12.9 builds. I'd use **CUDA 12.8 (`cu128`\)** for your setup. \[[Previous PyTorch Versions](https://pytorch.org/get-started/previous-versions/?utm_source=chatgpt.com); [1. CUDA 12.9 Release Notes](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html?utm_source=chatgpt.com)\]

I'd recommend using a virtual environment\:

```bash
python3 -m venv ~/pytorch-env
source ~/pytorch-env/bin/activate

pip install --upgrade pip

pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
```

You do not need to install `cuda-toolkit-12-8` or manually configure `LD_LIBRARY_PATH` for this installation.

## 3\. Verify CUDA works

Run\:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

    x = torch.randn(4096, 4096, device="cuda")
    y = x @ x
    print("GPU computation:", y.device)
```

Expected output should look something like\:

```text
PyTorch: 2.9.1+cu128
CUDA available: True
PyTorch CUDA version: 12.8
GPU: NVIDIA ...
GPU count: 1
GPU computation: cuda:0
```

You can also monitor GPU utilization while running the test with\:

```bash
nvidia-smi -l 1
```

## 4\. If CUDA is still unavailable

Check these\:

```bash
# NVIDIA driver
nvidia-smi

# CUDA compiler (optional)
nvcc --version

# PyTorch installation
pip show torch

# Python interpreter
which python
```

Common issues\:

| Problem | Likely cause |
|--------|--------|
| `torch.cuda.is_available()` is `False` | CPU-only PyTorch installed or driver issue |
| `torch.version.cuda` is `None` | CPU-only PyTorch build |
| `CUDA driver initialization failed` | NVIDIA driver problem |
| `no kernel image is available` | GPU architecture unsupported by the installed build |

**One important distinction\:** If you're developing custom CUDA extensions (using `nvcc`\), you will need a separately installed CUDA Toolkit. Normal PyTorch model training and inference don't require it.

---

## 5\. A few details about your system

If you send me these outputs, I can tailor the installation and troubleshoot any compatibility issues\:

```bash
nvidia-smi
```

```bash
python3 --version
```

```bash
uname -m
```

And tell me your GPU model.

In particular, I want to verify that your GPU architecture and NVIDIA driver are compatible with the PyTorch build before recommending any driver or toolkit changes.

**References\:**

- PyTorch installation instructions
- PyTorch previous versions and CUDA builds
- NVIDIA CUDA compatibility guide

## Prompt:
11/22/2026, 6:44:05 PM

/home/quinn/miniconda3/envs/deeplearning_env/lib/python3.14/site-packages/torch/cuda/__init__.py:228: UserWarning: CUDA initialization: CUDA driver initialization failed, you might not have a CUDA gpu. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)

## Response:
11/22/2026, 6:44:08 PM · gpt-6

> **Searched 4 websites**
>
> 
>
> Worked for 4s

This error is happening **before PyTorch even starts executing CUDA operations**\. It means PyTorch cannot initialize the NVIDIA CUDA driver.

Since you're on Linux and `nvitop` previously detected CUDA 12.9, I'd first investigate the NVIDIA driver rather than reinstalling PyTorch.

There are a few possible causes\:

1. NVIDIA kernel driver isn't loaded correctly.
2. NVIDIA driver libraries aren't accessible to your Conda environment.
3. You're running inside Docker/WSL without proper GPU passthrough.
4. Your PyTorch CUDA build is incompatible with the installed driver.

## 1\. Check whether Linux can access the GPU

Run these commands outside Python\:

```bash
nvidia-smi
```

```bash
lsmod | grep nvidia
```

```bash
ls -l /dev/nvidia*
```

**The most important test is `nvidia-smi`\.**

- If it works, the kernel driver is probably loaded.
- If it fails, this is almost certainly a system-level NVIDIA driver issue, not a PyTorch issue.

## 2\. Check whether Conda can find the NVIDIA driver libraries

Activate your environment\:

```bash
conda activate deeplearning_env
```

Then run\:

```bash
echo "$LD_LIBRARY_PATH"
echo "$CUDA_VISIBLE_DEVICES"

ldconfig -p | grep libcuda
```

You should see something like\:

```text
libcuda.so.1 => /lib/x86_64-linux-gnu/libcuda.so.1
```

Importantly, `libcuda.so` must come from your NVIDIA driver installation, not a CUDA Toolkit compatibility directory.

You can also test loading it directly\:

```bash
python -c "
import ctypes
try:
    cuda = ctypes.CDLL('libcuda.so.1')
    print('Successfully loaded NVIDIA driver library')
except Exception as e:
    print('Failed:', e)
"
```

## 3\. Check PyTorch's configuration

Run this inside `deeplearning_env`\:

```python
import torch

print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("CUDA_VISIBLE_DEVICES:", __import__("os").getenv("CUDA_VISIBLE_DEVICES"))
```

## 4\. Send me these results

I'd like to see these four things before recommending changes to your NVIDIA driver\:

1. Output of `nvidia-smi`
2. Output of `lsmod | grep nvidia`
3. Output of `ldconfig -p | grep libcuda`
4. Output of the PyTorch configuration script above.

One additional question: **Is this a physical Ubuntu/Linux installation, or are you running Linux inside Docker, Proxmox, or a VM?**

That distinction matters quite a bit for CUDA driver initialization.

Reference: NVIDIA CUDA 12.9 driver compatibility\.

## Prompt:
11/22/2026, 6:44:43 PM

PyTorch: 2.14.0+cu126
PyTorch CUDA: 12.6
/home/quinn/miniconda3/envs/deeplearning_env/lib/python3.14/site-packages/torch/cuda/__init__.py:228: UserWarning: CUDA initialization: CUDA driver initialization failed, you might not have a CUDA gpu. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return torch._C._cuda_getDeviceCount() > 0
CUDA available: False
CUDA_VISIBLE_DEVICES: None

## Response:
11/22/2026, 6:44:45 PM · gpt-6

> **Searched 5 websites**
>
> 
>
> Worked for a couple of seconds

Your PyTorch installation is actually CUDA-enabled\:

- PyTorch: `2.14.0+cu126`
- Bundled CUDA runtime: `12.6`
- `CUDA_VISIBLE_DEVICES`\: unset (normal)

**I would not reinstall PyTorch yet.** The warning points toward a problem communicating with the NVIDIA driver, rather than a missing CUDA-enabled PyTorch build.

Let's isolate exactly where it's failing.

## 1\. Test the NVIDIA driver independently

Run\:

```bash
nvidia-smi
```

Then\:

```bash
cat /proc/driver/nvidia/version
```

And\:

```bash
ls -l /dev/nvidia*
```

## 2\. Check which CUDA driver library Python loads

Run this inside your `deeplearning_env`\:

```bash
python - <<'PY'
import ctypes

try:
    lib = ctypes.CDLL("libcuda.so.1")

    version = ctypes.c_int()
    result = lib.cuDriverGetVersion(ctypes.byref(version))

    print("Driver library loaded")
    print("cuDriverGetVersion result:", result)
    print("Driver API version:", version.value)
except Exception as e:
    print("ERROR:", e)
PY
```

This is particularly useful because `libcuda.so.1` is the actual NVIDIA driver library that CUDA uses.

If this loads but `cuDriverGetVersion` fails, we can investigate the driver initialization itself.

## 3\. Check for library conflicts

Run\:

```bash
echo "$LD_LIBRARY_PATH"

ldconfig -p | grep libcuda

find /usr/local -name 'libcuda.so*' 2>/dev/null
```

A particularly common problem is accidentally loading a CUDA compatibility library instead of the actual NVIDIA driver library. NVIDIA documents this as a cause of driver initialization failures, especially inside containers. \[[Troubleshooting CUDA Driver Initialization Failures](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/cuda-driver.html?utm_source=chatgpt.com); [Troubleshooting CUDA Driver Initialization Failures](https://docs.nvidia.com/nim/large-language-models/2.0.3/troubleshooting/cuda-driver.html?utm_source=chatgpt.com)\]

## 4\. One important question

Are you running this on\:

- Bare-metal Ubuntu/Linux
- Docker
- Proxmox VM
- Another virtual machine

**Please send me the output of steps 1-3 and tell me which environment you're using.**

I specifically want to avoid having you unnecessarily reinstall NVIDIA drivers or CUDA. We should be able to pinpoint whether this is a kernel driver, shared library, or virtualization issue first.

## Prompt:
11/22/2026, 6:45:50 PM

Driver library loaded
cuDriverGetVersion result: 0
Driver API version: 12090
bare metal ubuntu

## Response:
11/22/2026, 6:45:53 PM · gpt-6

> **Searched 2 websites**
>
> 
>
> Worked for a couple of seconds

That's a very useful result. It narrows things down considerably.

(NVIDIA driver library loads successfully)

Your output\:

```text
Driver library loaded
cuDriverGetVersion result: 0
Driver API version: 12090
```

means\:

- `libcuda.so.1` is accessible.
- `cuDriverGetVersion` succeeds.
- Your installed driver advertises CUDA 12.9 support.
- Your PyTorch CUDA 12.6 runtime is compatible with that driver version.

**This is probably not a CUDA version compatibility issue.** We now need to determine whether the NVIDIA driver can actually initialize a CUDA context.

## 1\. Test CUDA driver initialization directly

Run this inside your Conda environment\:

```python
import ctypes

cuda = ctypes.CDLL("libcuda.so.1")

# Initialize CUDA driver
result = cuda.cuInit(0)
print("cuInit:", result)

# Enumerate GPUs
count = ctypes.c_int()
result = cuda.cuDeviceGetCount(ctypes.byref(count))

print("cuDeviceGetCount:", result)
print("GPU count:", count.value)
```

Expected output\:

```text
cuInit: 0
cuDeviceGetCount: 0
GPU count: 1
```

The return code from `cuInit` is particularly important.

## 2\. Check which driver library is actually loaded

Run\:

```bash
python - <<'PY'
import ctypes

ctypes.CDLL("libcuda.so.1")

for line in open("/proc/self/maps"):
    if "libcuda.so" in line:
        print(line.strip())
PY
```

We want to see something like\:

```text
/usr/lib/x86_64-linux-gnu/libcuda.so.XXX
```

Not a library under\:

```text
/usr/local/cuda/compat/
```

## 3\. Check kernel driver health

On bare-metal Ubuntu, also run\:

```bash
nvidia-smi

lsmod | grep nvidia

ls -l /dev/nvidia*

sudo dmesg | grep -iE 'NVRM|nvidia|Xid' | tail -40
```

## What I need next

The most important result is `cuInit`\.

| Return code | Meaning |
|--------|--------|
| 0 | Successful initialization |
| 802 | System not ready |
| 803 | Driver version mismatch |
| 804 | Forward compatibility unsupported on GPU |
| 999 | Unknown driver error |

These are documented NVIDIA CUDA driver error codes. \[[6.5. Data types used by CUDA driver — CUDA Driver API Reference Manual 13.5 documentation](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html?utm_source=chatgpt.com); [Troubleshooting CUDA Driver Initialization Failures](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/cuda-driver.html?utm_source=chatgpt.com)\]

**Send me the `cuInit` result first.** That should narrow this down substantially, and we can avoid unnecessarily reinstalling your NVIDIA driver.

## Prompt:
11/22/2026, 6:46:05 PM

cuInit: 3
cuDeviceGetCount: 3
GPU count: 0

## Response:
11/22/2026, 6:46:17 PM · gpt-6

Excellent, we've isolated the problem.

`cuInit: 3` corresponds to `CUDA_ERROR_NOT_INITIALIZED` \(the CUDA driver failed to initialize). This confirms that PyTorch itself isn't the problem: the failure occurs at the NVIDIA driver level.

Since `cuDriverGetVersion()` works but `cuInit()` fails, I suspect a kernel driver issue, a driver/library mismatch, or an NVIDIA device initialization problem.

## 1\. Check NVIDIA kernel driver status

Run\:

```bash
nvidia-smi
```

```bash
cat /proc/driver/nvidia/version
```

```bash
lsmod | grep nvidia
```

```bash
ls -l /dev/nvidia*
```

## 2\. Check NVIDIA kernel logs

This is particularly important\:

```bash
sudo dmesg | grep -iE 'NVRM|nvidia|Xid' | tail -60
```

Look for messages involving\:

- `API mismatch`
- `RmInitAdapter failed`
- `GPU has fallen off the bus`
- `Xid`
- `NVIDIA kernel module`

## 3\. Check driver/library version consistency

Run\:

```bash
cat /proc/driver/nvidia/version

modinfo nvidia | grep -E 'version:|filename:'

ldconfig -p | grep libcuda
```

If the NVIDIA kernel module and userspace libraries are from different driver versions, CUDA initialization can fail even though `libcuda.so.1` loads successfully.

## 4\. One more test

Run this outside Conda\:

```bash
conda deactivate

python3 - <<'PY'
import ctypes

cuda = ctypes.CDLL("libcuda.so.1")
print("cuInit:", cuda.cuInit(0))
PY
```

This rules out Conda-specific library conflicts.

---

**Send me the outputs of sections 1-4.**

I would especially like to see `dmesg` and `nvidia-smi`\. Don't reinstall CUDA or your NVIDIA drivers yet; there's a good chance we can fix this without disturbing your existing installation.

## Prompt:
11/22/2026, 6:46:45 PM

/home/quinn/projects/Final Project/.venv/lib/python3.13/site-packages/torch/cuda/__init__.py:241: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12090). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)

## Response:
11/22/2026, 6:46:51 PM · gpt-6-mini

This new error is interesting. It suggests that your second environment is detecting a CUDA compatibility issue, but there's an important distinction\:

- Driver API version: `12090` \= CUDA 12.9.
- PyTorch build in your first environment: `2.14.0+cu126` \= CUDA 12.6.
- Your second environment is using a different PyTorch installation, under Python 3.13 instead of Python 3.14.

**A CUDA 12.9 driver should support a CUDA 12.6 PyTorch runtime.** So I suspect either a driver/library mismatch or a different CUDA build in the second environment.

## 1\. Identify the actual versions

Run this inside the second environment\:

```python
import torch

print("PyTorch:", torch.__version__)
print("Built with CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
```

## 2\. Check your installed NVIDIA driver

Run\:

```bash
nvidia-smi
```

Pay attention to\:

- Driver Version
- CUDA Version
- GPU name

## 3\. Check whether your driver libraries match

Run\:

```bash
cat /proc/driver/nvidia/version

modinfo nvidia | grep version

ldconfig -p | grep libcuda
```

## 4\. My recommendation

Don't upgrade or downgrade anything yet.

If your driver really supports CUDA 12.9, I'd first try installing a CUDA 12.6 PyTorch build in your Python 3.13 environment\:

```bash
pip uninstall -y torch torchvision torchaudio

pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu126
```

Then test\:

```python
import torch
print(torch.cuda.is_available())
```

However, this won't fix a broken kernel driver or mismatched NVIDIA libraries.

**One particularly important question\:** Does `nvidia-smi` work successfully and display your GPU, or does it report an error?

That will determine whether we should fix the NVIDIA driver installation itself or focus on PyTorch's CUDA runtime.

## Prompt:
11/22/2026, 6:47:57 PM

forget everything I told you. I'm running it with uv now: requires-python = ">=3.13"
dependencies = [
    "datasets>=5.2.0",
    "matplotlib>=3.11.2",
    "open3d>=0.20.0",
    "opencv-python>=5.0.0.93",
    "pandas>=3.1.1",
    "pillow==13.0.0",
    "plotly>=7.1.0",
    "scikit-learn>=1.9.1",
    "torch>=2.15.0",
    "torchvision>=0.29.2",
    "wandb>=0.31.0",
]

[build-system]
requires = ["uv_build>=0.9.8,<0.10.0"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "utils"
module-root = "src"

## Response:
11/22/2026, 6:48:05 PM · gpt-6-mini

Understood. I'll treat this as a fresh setup and use your `uv` project configuration as the starting point, without relying on the previous troubleshooting details.

The important thing is that **`torch>=2.15.0` does not guarantee that `uv` installs a CUDA-enabled PyTorch build.** You need to explicitly configure the PyTorch CUDA package index.

## 1\. Update your `pyproject.toml`

For your CUDA 12.9 setup, use the PyTorch `cu129` package index.

Add these sections\:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu129" }
torchvision = { index = "pytorch-cu129" }

[[tool.uv.index]]
name = "pytorch-cu129"
url = "https://download.pytorch.org/whl/cu129"
explicit = true
```

This ensures `uv` installs PyTorch and TorchVision from the CUDA-enabled index instead of accidentally resolving them from PyPI. \[[Managing dependencies](https://docs.astral.sh/uv/concepts/dependencies/?utm_source=chatgpt.com); [uv/docs/concepts/indexes.md at main · astral-sh/uv](https://github.com/astral-sh/uv/blob/main/docs/concepts/indexes.md?utm_source=chatgpt.com)\]

## 2\. Check your version constraints

One thing to flag: the CUDA 12.9 wheel index currently lists PyTorch 2.13.0 builds, including Python 3.13 wheels. I can't verify a 2.15.0 CUDA 12.9 build. \[[PyTorch Download](https://download.pytorch.org/whl/cu129/torch/?utm_source=chatgpt.com)\]

So your `torch>=2.15.0` requirement may prevent resolution.

Try temporarily changing the dependencies to\:

```toml
"torch==2.13.0",
"torchvision==0.28.0",
```

These are a matched version pair.

## 3\. Reinstall using uv

From your project directory\:

```bash
uv lock --refresh
uv sync --reinstall
```

## 4\. Verify

```bash
uv run python -c "
import torch

print('PyTorch:', torch.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())

if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"
```

You want to see\:

```text
PyTorch: 2.13.0+cu129
CUDA runtime: 12.9
CUDA available: True
GPU: NVIDIA ...
```

---

**One last thing\:** If `cuInit` still fails after this, changing package managers won't solve the underlying driver initialization problem. But this will ensure we're testing the correct CUDA-enabled PyTorch distribution.

Official references\:

- PyTorch installation versions
- uv package index configuration



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)