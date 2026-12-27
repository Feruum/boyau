# Boyau dependency and weight inventory

The following inventory covers the Linux Python 3.12 environment and both extras.
Preserve upstream copyright, license and attribution files when redistributing
packages or images. Review the exact binary build before distribution.

## Inference weights

The engine uses ONNX Runtime directly. The downloader uses the
[rembg release assets](https://github.com/danielgatis/rembg/releases/tag/v0.0.0)
as the ONNX distribution channel. It verifies SHA-256 for existing and downloaded
files. No rembg runtime is installed. The licenses below are upstream project
licenses and, where published, weight card licenses.

| Local name | Source and upstream license | ONNX release filename |
|---|---|---|
| isnet-general-use | [DIS general-use model](https://github.com/xuebinqin/DIS#inference), [Apache-2.0](https://github.com/xuebinqin/DIS/blob/main/LICENSE.md) | isnet-general-use.onnx |
| u2net_human_seg | [U²-Net human segmentation](https://github.com/xuebinqin/U-2-Net), [Apache-2.0](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) | u2net_human_seg.onnx |
| birefnet-general-lite | [BiRefNet Lite model card](https://huggingface.co/ZhengPeng7/BiRefNet_lite), [MIT](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE) | BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx |

The video tracker uses two checkpoints of
[SAM 2.1](https://github.com/facebookresearch/sam2), taken from the official
`dl.fbaipublicfiles.com/segment_anything_2/092824/` links. The repository states
that the model checkpoints and the code are [Apache-2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE),
which allows use in a commercial service. SHA-256 is pinned in scripts/download_models.py.

| Local name | File | Size |
|---|---|---|
| sam2.1-hiera-large | sam2.1_hiera_large.pt | 898 MB |
| sam2.1-hiera-base-plus | sam2.1_hiera_base_plus.pt | 324 MB |

Use the general-use DIS checkpoint. The separate academic comparison checkpoint
and the training datasets are outside this inventory. The release assets do not
supply independent license grants for each conversion. Confirm provenance with
the publishers before redistributing weights. No test footage is distributed.

## Python packages

| Scope | Packages | License |
|---|---|---|
| Engine | NumPy | BSD-3-Clause with bundled 0BSD, MIT, Zlib and CC0 components |
| Engine | opencv-python-headless | OpenCV Apache-2.0, packaging MIT, bundled FFmpeg LGPL-2.1+ |
| Engine | Pillow | MIT-CMU |
| Engine | ONNX Runtime | MIT |
| Engine | flatbuffers | Apache-2.0 |
| Engine | protobuf | BSD-3-Clause |
| Engine | packaging | Apache-2.0 or BSD-2-Clause |
| Server | FastAPI, Pydantic, pydantic-core, annotated-types, annotated-doc, typing-inspection, anyio, h11 | MIT |
| Server | Uvicorn, Starlette, Click, idna | BSD-3-Clause |
| Server | python-multipart, opentelemetry-api | Apache-2.0 |
| Server | typing-extensions | PSF-2.0 |
| Development | pytest, pluggy, iniconfig, Ruff, setuptools, pip | MIT |
| Development | HTTPX, httpcore | BSD-3-Clause |
| Development | certifi | MPL-2.0 |
| Development | Pygments | BSD-2-Clause |

For bundled libraries retain the wheel notices, including OpenCV's
LICENSE-3RD-PARTY.txt, ONNX Runtime ThirdPartyNotices and the Pillow and NumPy notices.

## Tracker packages

| Packages | License |
|---|---|
| SAM-2 (commit 2b90b9f5ceec907a1c18123530e92e794ad901a4, built without the optional CUDA component) | Apache-2.0 |
| torch | BSD-3-Clause; the wheel also carries Apache-2.0, BSD-2-Clause, BSL-1.0, ISC, MIT and Zlib parts |
| torchvision, omegaconf, antlr4-python3-runtime, portalocker, sympy, mpmath, networkx, Jinja2, MarkupSafe, fsspec | BSD |
| hydra-core, iopath, triton, filelock, PyYAML | MIT |
| tqdm | MPL-2.0 and MIT |
| cuda-bindings, cuda-pathfinder | Apache-2.0 |
| nvidia-nccl-cu13, nvidia-nvshmem-cu13, other nvidia-* runtime libraries | NVIDIA proprietary, see below |

Keep the LICENSE and notice files of the wheels. The torch wheels pull newer
nvidia-cublas and nvidia-nvjitlink than the gpu extra alone; ONNX Runtime 1.30.0
works with them.

Install on an NVIDIA machine after the gpu extra (about 5 GB more on disk):

```sh
python -m pip install -e '.[gpu,tracker,server,dev]'
SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation \
  "git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python scripts/download_models.py --tracker
```

The tracker runs when torch, SAM-2, the weights and a CUDA card with at least
3.5 GiB (5 GiB for the large model) are present; otherwise the engine uses the
earlier method. BOYAU_TRACKER is auto (default), none, or one model name.
BOYAU_TRACKER_TIMEOUT (default 180 seconds without progress) kills a stalled
tracker. The Docker image does not install the tracker.

## System tools

Python 3.12 (PSF-2.0), util-linux prlimit (GPL-2.0-or-later) and separate
[FFmpeg and ffprobe executables](https://ffmpeg.org/legal.html) are required.
Use a redistributable build with libvpx (BSD-3-Clause) and libwebp (BSD-3-Clause).
FFmpeg is LGPL-2.1+ by default. Enabling GPL components changes the build license.
Check ffmpeg -L and ffmpeg -buildconf on the deployment host. Exclude nonfree builds.
Codec patent permissions are separate from software licenses.

## Runtime selection and installation

Choose one wheel in the project Python 3.12 environment. Never combine the two
extras because the wheels own the same Python package. When switching, uninstall
the previous wheel first. If both were installed, remove both before reinstalling.

```sh
source .venv/bin/activate
export PIP_CACHE_DIR="$PWD/.venv/cache"
# CPU
python -m pip uninstall -y onnxruntime-gpu
python -m pip install -e '.[cpu,server,dev]'
```

```sh
source .venv/bin/activate
export PIP_CACHE_DIR="$PWD/.venv/cache"
# NVIDIA and CPU fallback
python -m pip uninstall -y onnxruntime
python -m pip install -e '.[gpu,server,dev]'
```

Both ONNX Runtime 1.30.0 variants use the [MIT license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE).
The [official CUDA EP compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
specifies CUDA 13 and cuDNN 9 for this PyPI GPU wheel. Boyau uses the cuda and
cudnn extras plus explicit cuBLAS and nvJitLink dependencies. It calls
`preload_dlls(directory="")` before opening the CUDA session.

NVIDIA's proprietary [CUDA Toolkit EULA and supplement](https://docs.nvidia.com/cuda/eula/index.html)
cover nvidia-cuda-runtime, nvidia-cuda-nvrtc, nvidia-cublas, nvidia-cufft,
nvidia-curand and nvidia-nvjitlink. The [cuDNN agreement](https://docs.nvidia.com/cudnn/reference/eula/)
covers nvidia-cudnn-cu13. Commercial application use is subject to NVIDIA's terms.
Keep notices and check redistributable component lists and applicable driver and
hosting terms before supplying an image to others. The host driver is separate.

Set BOYAU_DEVICE to auto (default, retry on CPU), cuda (fail if CUDA is unavailable)
or cpu. BOYAU_VRAM_GB defaults to 6 GiB per CUDA arena. CUDA context, library and
driver allocations can exceed this arena limit. Use a single worker. Use fresh
job folders for device comparisons because completed frames are cached.

For CPU containers run `docker compose up --build boyau`. On a host with NVIDIA
container support and Compose 2.30+ run `docker compose --profile gpu up --build boyau-gpu`
instead. Both services use the same data volume and port. Run only one.

## Painting algorithms

The effects are our own code written from published methods: anisotropic Kuwahara filtering
(Kyprianidis et al.), curved brush strokes (Hertzmann), pigment density (Bousseau et al.) and
XDoG lines (Winnemöller et al.). Parameters and ideas were compared with MIT projects
[cuneus](https://github.com/altunenes/cuneus), [painty](https://github.com/lindemeier/painty),
[painterJava](https://github.com/hertzmann/painterJava) and
[ReEzSynth](https://github.com/FuouM/ReEzSynth). No code was copied.

Reviewed and not used, as of December 2026: MatAnyone 2 (S-Lab License, non-commercial),
SAM2Matting (CC BY-NC), Sammie-Roto-2 and AniPainter (GPL-3.0). EbSynth-style synthesis needs
a legal check first: its README points to an Adobe patent on PatchMatch (US 8,861,869).
