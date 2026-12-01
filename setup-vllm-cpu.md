# vLLM v0.33.0 on CPU: development setup and proof of concept

A reproducible way to get a **vLLM source checkout you can edit and re-run immediately**, on a machine with **only a CPU** (no GPU required), without the roughly one-hour source build.

## Contents

1. [How it works](#1-how-it-works)
2. [What this was tested on](#2-what-this-was-tested-on)
3. [Requirements](#3-requirements)
4. [Setup](#4-setup)
5. [Run the proof of concept](#5-run-the-proof-of-concept)
6. [If your machine also has an NVIDIA GPU](#6-if-your-machine-also-has-an-nvidia-gpu)
7. [Daily workflow](#7-daily-workflow)
8. [Troubleshooting](#8-troubleshooting)
9. [Known limitations](#9-known-limitations)

## 1. How it works

vLLM has two parts:

- **Python code** (`vllm/`): this is what you edit.
- **Compiled CPU kernels** (`vllm/*.abi3.so`): these normally take about an hour to build.

The approach used here:

1. Install a **prebuilt CPU wheel**. It brings in every dependency and the compiled kernels.
2. **Copy the compiled files** from the wheel into your git checkout.
3. **Remove the wheel's copy of the Python code** and make Python import from your checkout instead.
4. Re-create the small **version metadata** that vLLM reads to detect the CPU platform.

After that, any change to a `.py` file under `vllm/` takes effect the next time you run Python.

## 2. What this was tested on

| | Machine A | Machine B |
|---|---|---|
| OS | Ubuntu 26.04 | Linux, Ubuntu-style packages (user `ug`) |
| CPU instruction set | AVX2 only | AVX512 |
| GPU | none | NVIDIA GPU present (see [section 6](#6-if-your-machine-also-has-an-nvidia-gpu)) |
| Python | 3.12 via uv | 3.12 via uv |
| RAM | about 15 GiB | not recorded |

Machine A ran the proof of concept with no extra steps beyond this guide. Machine B needed the system packages in step 4.1 and the extra Triton step in section 6.

## 3. Requirements

- Linux on x86_64. ARM is not covered here.
- **glibc 2.39 or newer** (Ubuntu 24.04 or newer). The wheel used below is tagged `manylinux_2_39`. On older distributions it will not install; use a source build or Docker from the vLLM docs instead.
- A CPU with at least AVX2. Check with:
  ```bash
  lscpu | grep -o -w 'avx512f\|avx2' | sort -u
  ```
- About 10 GiB of free RAM and a few GB of disk. The git clone alone is about 340 MB.
- Internet access (GitHub, PyPI, the PyTorch wheel index, and Hugging Face for the model).

## 4. Setup

### 4.1 System packages (one time; do not skip)

```bash
sudo apt-get install -y --no-install-recommends \
    git curl build-essential libnuma-dev libtcmalloc-minimal4 ffmpeg libsm6 libxext6 libgl1
curl -LsSf https://astral.sh/uv/install.sh | sh     # skip if uv is already installed
```

On newer Ubuntu releases apt may say it is selecting `libtcmalloc-minimal4t64`. That is fine.

Why these matter:

- `libnuma-dev`: the compiled kernels need `libnuma.so.1` at runtime. Without it, vLLM fails with a misleading `init_cpu_memory_env` error.
- `build-essential`: nothing is compiled during setup, but Triton compiles small helper modules with `gcc` the first time vLLM runs.

### 4.2 Clone the release branch

```bash
git clone --branch v0.33.0 https://github.com/vllm-project/vllm vllm-v0.33.0-clone
cd vllm-v0.33.0-clone
git switch -c my-changes        # the clone is in detached HEAD state; work on a branch
```

The warning `refs/tags/v0.33.0 ... is not a commit!` is harmless.

### 4.3 Create the virtual environment

```bash
uv venv .venv --python 3.12 --seed --managed-python
source .venv/bin/activate
```

### 4.4 Install the prebuilt CPU wheel

```bash
uv pip install "https://github.com/vllm-project/vllm/releases/download/v0.33.0rc3/vllm-0.33.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl" --torch-backend cpu
```

- This exact URL worked. The wheel for the plain `v0.33.0` tag with a different glibc tag returned a 404. If this URL also 404s, check the release's asset list on GitHub for the current CPU wheel filename.
- It ships kernel modules for both instruction sets (`vllm._C_AVX2` and `vllm._C_AVX512`), and vLLM picks one at startup based on the CPU. A different prebuilt wheel we tried contained only one AVX512 kernel (`vllm._C`) and failed on an AVX2-only CPU, so do not substitute another wheel without checking `ls vllm/*.so` afterwards.

Check that the right packages are installed:

```bash
uv pip list | grep -i -E '^(torch|triton)'
```

You should see `torch 2.14.0+cpu` and `triton 3.8.0+cpu`. A version without `+cpu` means the wrong packages were installed.

### 4.5 Point Python at your source tree

Run these from the repository root with the venv active:

```bash
REPO=$PWD
SP=$REPO/.venv/lib/python3.12/site-packages

# a) copy the compiled files and the generated version file into your checkout
(cd "$SP/vllm" && find . \( -name '*.so' -o -name '_version.py' -o -name 'vllm-rs' \) -print0 \
   | xargs -0 cp --parents -t "$REPO/vllm")

# b) remove the wheel's copy of the Python code, and register your checkout instead
uv pip uninstall vllm
echo "$REPO" > "$SP/vllm-dev.pth"

# c) re-create the version metadata. vLLM reads it to detect the CPU platform
mkdir -p "$SP/vllm-0.33.0+cpu.dist-info"
printf 'Metadata-Version: 2.1\nName: vllm\nVersion: 0.33.0+cpu\n' > "$SP/vllm-0.33.0+cpu.dist-info/METADATA"
echo uv > "$SP/vllm-0.33.0+cpu.dist-info/INSTALLER"
```

Verify:

```bash
cd /tmp && python -c "import vllm, importlib.metadata as m; print(vllm.__file__, m.version('vllm'))"; cd "$REPO"
ls vllm/*.so
git status --short
```

Expected:

- The printed path is **inside your checkout** (`.../vllm/__init__.py`) and the version is `0.33.0+cpu`. If the path points into `site-packages`, step 4.5b did not work.
- `ls vllm/*.so` lists several `.so` files, including `_C_AVX2` and/or `_C_AVX512`.
- The copied `.so` files and `_version.py` should not appear as untracked. If they do, do not `git add` them.

### 4.6 Environment settings (persist them in the venv)

```bash
TC=$(ldconfig -p | awk '/libtcmalloc_minimal\.so\.4 /{print $NF; exit}')
OMP=$(realpath "$(find .venv -name libiomp5.so | head -1)")
echo "TC=$TC OMP=$OMP"      # both must be non-empty before you continue
cat >> .venv/bin/activate <<EOF
export VLLM_CPU_KVCACHE_SPACE=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export LD_PRELOAD="$TC:$OMP"
EOF
deactivate && source .venv/bin/activate
```

What these do:

- `VLLM_CPU_KVCACHE_SPACE=2`: use 2 GiB for the KV cache. Without it vLLM sizes the cache automatically and can ask for more memory than is free.
- `VLLM_ENABLE_V1_MULTIPROCESSING=0`: run the engine in your own Python process, so you can set breakpoints and reach the scheduler from a script.
- `LD_PRELOAD`: a faster memory allocator and the OpenMP library for CPU inference.

If you ever exported `VLLM_VERSION`, run `unset VLLM_VERSION`. vLLM warns about unknown variables with that prefix.

## 5. Run the proof of concept

Save as `poc.py` in the repository root (keep it untracked, or put it in a scratch folder):

```python
import os
import time

# Set before importing vllm. These are fallbacks if your venv doesn't already set them.
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")           # GiB
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # engine runs in this process

from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# Short, deterministic generation: 16 new tokens per prompt.
sampling_params = SamplingParams(temperature=0.0, max_tokens=16)


def main():
    t0 = time.perf_counter()
    llm = LLM(
        model="facebook/opt-125m",
        enforce_eager=True,   # skip torch.compile warmup
        max_model_len=256,    # tiny context, so a small KV cache is enough
        max_num_seqs=4,       # matches the number of prompts
    )
    t1 = time.perf_counter()

    outputs = llm.generate(prompts, sampling_params)
    t2 = time.perf_counter()

    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        print(f"Prompt:    {output.prompt!r}")
        print(f"Output:    {output.outputs[0].text!r}")
        print("-" * 60)
    print(f"engine startup: {t1 - t0:.1f}s, generation: {t2 - t1:.1f}s")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python poc.py
```

The first run downloads `facebook/opt-125m` from Hugging Face. A successful run prints 16 tokens for each prompt, then a timing line.

Reference run on Machine A (AVX2-only CPU, 8 threads): engine startup 29.7 s, generation 12.8 s for 4 prompts of 16 tokens. The text quality is poor because the model has only 125M parameters. That is expected; the point is that the whole pipeline runs.

Warnings you can ignore:

- `torch._opaque_base is deprecated` and similar PyTorch deprecation lines.
- `Failed to create oneDNN linear, fallback to torch linear`: harmless on CPUs without BF16 support.
- `CPU backend doesn't allow to use torch.set_num_threads after the thread binding`.
- `unauthenticated requests to the HF Hub`: set `HF_TOKEN` if downloads get rate limited.

## 6. If your machine also has an NVIDIA GPU

Triton (the kernel compiler vLLM uses) can see both its `cpu` and `nvidia` backends as active on such a machine, and it may pick `nvidia`. That fails with `AssertionError: Torch not compiled with CUDA enabled`, because this setup uses the CPU build of PyTorch.

Check which backends Triton considers active:

```bash
python - <<'EOF'
import triton, triton.backends as b
print("triton", triton.__version__)
for name, be in b.backends.items():
    try:
        print(name, "active:", be.driver.is_active())
    except Exception as e:
        print(name, "error:", e)
EOF
```

If `cpu` and `nvidia` are both `active: True`, force the CPU backend. Try these in order and stop at the first one that works:

1. **Environment variable** (it may be ignored by some Triton versions):
   ```bash
   TRITON_DEFAULT_BACKEND=cpu python poc.py
   ```
   To make it permanent, add `export TRITON_DEFAULT_BACKEND=cpu` to `.venv/bin/activate`.

2. **Set the driver in code**, at the very top of `poc.py`, before `from vllm import ...`:
   ```python
   import triton.backends as _tb
   from triton.runtime import driver as _drv
   _drv.set_active(_tb.backends["cpu"].driver())
   ```

Machines with no NVIDIA GPU or driver do not need either one.

## 7. Daily workflow

- **New shell:** `cd` into the clone and run `source .venv/bin/activate`. The settings from step 4.6 load automatically.
- **Edit any `.py` file under `vllm/`:** rerun `poc.py`. There is no reinstall or rebuild.
- **Change C++ under `csrc/`:** the copied kernels will not change. That needs a full source build, which this guide does not cover (see the vLLM CPU docs).
- **Do not run `git clean -fdx`:** it deletes the copied `.so` files. If you do, repeat step 4.5a.
- **VS Code:** if you launch the snap-packaged VS Code from an activated shell, `LD_PRELOAD` leaks into it. Use `LD_PRELOAD= code .`, or start VS Code before activating the venv.

## 8. Troubleshooting

Read the **first** error or warning in the log. The last traceback is often only a consequence of an earlier failure.

| Symptom | Cause and fix |
|---|---|
| `WARNING ... Failed to import from vllm._C_AVX512: ImportError('libnuma.so.1: cannot open shared object file')` (or `_C_AVX2`), then `'_C' object has no attribute 'init_cpu_memory_env'` | A system library is missing. Install the step 4.1 packages. The `Failed to import from vllm._C_...` warning names the real cause. |
| `ModuleNotFoundError: No module named 'vllm._C_AVX2'` | The wheel does not contain the kernel for your CPU. Use the wheel from step 4.4 and redo step 4.5a. Check with `ls vllm/*.so`. |
| `RuntimeError: Failed to find C compiler. Please specify via CC environment variable` (traceback through `triton/runtime/build.py`) | No C compiler. Run `sudo apt-get install -y build-essential`, check `which gcc`, rerun. If it still fails, `export CC=$(which gcc)`. |
| `AssertionError: Torch not compiled with CUDA enabled` (traceback through `triton/backends/nvidia/driver.py`) | Triton picked its NVIDIA backend on a machine that has an NVIDIA driver. See [section 6](#6-if-your-machine-also-has-an-nvidia-gpu). |
| `The vLLM package was not found ... platform detection may fail`, then `RuntimeError: Device string must not be empty` | The version metadata is missing. Do step 4.5c. |
| `ValueError: Available memory on node 0 (...) less than requested memory for kv` | The KV cache is larger than free RAM. Lower `VLLM_CPU_KVCACHE_SPACE` (for example to 1 or 2) and close memory-hungry programs. |
| `ERROR: ld.so: object '<...>' from LD_PRELOAD cannot be preloaded` | `LD_PRELOAD` has a bad path, often a copied placeholder. Remove that line from `.venv/bin/activate` and redo step 4.6, checking that `TC` and `OMP` are non-empty. |
| `Unknown vLLM environment variable detected: VLLM_VERSION` | Run `unset VLLM_VERSION`. |
| `libiomp is not found in LD_PRELOAD` | Performance warning only. Redo step 4.6. |
| `Connection reset by peer` or `Failed to get file list` while downloading the model | Network problem. Rerun. Set `HF_TOKEN` if it keeps happening. |
| Wheel URL returns 404 | The asset name changed. Check the release assets on GitHub. |
| `code .` prints `libtcmalloc_minimal.so.4: version 'GLIBC_2.38' not found` | `LD_PRELOAD` from the venv leaks into the snap-packaged VS Code. Use `LD_PRELOAD= code .`. |

## 9. Known limitations

- **Kernel and source versions differ slightly.** The compiled kernels come from the `v0.33.0rc3` wheel, while the Python source is the `v0.33.0` tag. They worked together in testing. If you see errors like `'_OpNamespace' '_C' object has no attribute ...` after changing source, the kernels and source may have drifted, and a source build is the fix.
- **No C++ changes.** This setup is for Python-level work (scheduler, KV cache management, engine logic). It does not rebuild `csrc/`.
- **x86_64 Linux only**, glibc 2.39 or newer.
- **Small models only.** The setup is sized for `facebook/opt-125m` on a laptop-class machine. Larger models need more RAM and a larger `VLLM_CPU_KVCACHE_SPACE`.

## Sources

- vLLM CPU installation docs: https://docs.vllm.ai/en/latest/getting_started/installation/cpu/
- vLLM repository: https://github.com/vllm-project/vllm
