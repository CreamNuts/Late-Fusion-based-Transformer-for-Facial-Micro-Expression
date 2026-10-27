# Dependency security review — refreshed 2026-10-25

This local proposal updates the dependency stack from commit
`d2e99561512bfb6d17033b168204c0ce283f7396` (2022-10-04). No push, pull request,
merge, or GitHub setting change was performed. Repository instructions and
`.agents/skills` were searched for; none were present. The actual private
Dependabot alert list was not accessed, so this review checks public advisories
and the provided alert information rather than claiming that alerts are closed.

## October 25 refresh and scope

The public remote still points to `master` at the base commit above, as verified
with a read-only `git ls-remote`. Before this refresh, a reverse application
check confirmed the existing checkout matched the October 12 patch. All prior
modified/untracked files and deliverables were preserved under the local task's
`evidence/2026-10-25/before/`; no user changes were reset.

The October 12 audit result was historical. Rechecking that environment against
current public data found **45 advisory records in four packages**: Pillow
12.3.0 (37), filelock 4.1.1 (6), certifi 2026.7.22 (1), and setuptools 84.0.0 (1).
The environment now changes only these four packages:

| Package | October 12 environment | October 25 proposal | Official fix evidence |
| --- | --- | --- | --- |
| Pillow | 12.3.0 | 13.0.0 | The six advisories below all identify 13.0.0 as the fixed version. |
| filelock | 4.1.1 | 4.2.4 | The six current advisory records require 4.2.1 or later; for example [the maintainer advisory](https://github.com/tox-dev/filelock/security/advisories/GHSA-2g95-wg33-c5x2). |
| certifi | 2026.7.22 | 2026.10.23 | [Compromised CA chain removal](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2); PyPI audit data recommends 2026.10.19 or later. The selected release is later than both published fix dates. |
| setuptools | 84.0.0 | 84.2.1 | [Legacy wheel installation path escape](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w), fixed in 84.1.0. |

The following official Pillow advisories affect the old 12.3.0 pin and identify
13.0.0 as fixed. Their descriptions are abbreviated here; no published exploit
code was executed:

| Advisory | Affected operation |
| --- | --- |
| [GHSA-c6hw-5grf-ff96](https://github.com/python-pillow/Pillow/security/advisories/GHSA-c6hw-5grf-ff96) | TIFF tile/RGBA decoding reads outside its buffer. |
| [GHSA-58r4-6rv3-gfh8](https://github.com/python-pillow/Pillow/security/advisories/GHSA-58r4-6rv3-gfh8) | ImageMorph accesses a zero-width image outside bounds. |
| [GHSA-8g5g-8vmr-9782](https://github.com/python-pillow/Pillow/security/advisories/GHSA-8g5g-8vmr-9782) | Lossless JPEG scaled decoding can overflow its output buffer. |
| [GHSA-pchr-8j38-3x4p](https://github.com/python-pillow/Pillow/security/advisories/GHSA-pchr-8j38-3x4p) | TIFF ColorMap metadata can cause an encoder buffer over-read. |
| [GHSA-q45j-58j2-45rg](https://github.com/python-pillow/Pillow/security/advisories/GHSA-q45j-58j2-45rg) | Short TIFF/JPEG strips expose uninitialized pixel memory. |
| [GHSA-p4wg-p73j-c528](https://github.com/python-pillow/Pillow/security/advisories/GHSA-p4wg-p73j-c528) | PDF append parsing can recurse without a bound. |

[Pillow 13.0.0](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html)
requires Python >=3.11. This preserves the proposal's Python 3.12/3.13 target,
but does not restore support for the original Python 3.9 environment. Removed
Pillow APIs include dtype-changing `Image.fromarray(..., mode=...)` and saving
I-mode images directly as PNG; the exercised RGB/uint8 preprocessing paths do
not require these operations. MTCNN's Pillow extraction, torchvision image/tensor
conversion, JPEG/PNG/TIFF decoding, and resizing passed with Pillow 13.

Current release metadata for all direct requirements was checked. Versions
without new audit findings were retained, including PyTorch 2.14.1, torchvision
0.29.1, pandas 2.3.3, Albumentations 1.3.1, and OpenCV 4.13.0.92. The latter three
intentionally avoid newer major/API migrations. `constraints.txt` now pins 37
validated transitive versions. An unconstrained resolution selected five
different versions, including python-dateutil 3.0.0; those untested upgrades
were not installed. The final 59-package resolution exactly matches the tested
environment. Constraints are version pins, not a platform-independent wheel
hash lock; Linux/CUDA-specific dependencies still need target validation.

The complete remote-to-local proposal changes **11 files**:

| Files | Reason |
| --- | --- |
| `requirements.txt`, `constraints.txt` | Patched direct/transitive versions and repeatable dependency selection. |
| `dataset/dataset.py` | Replace removed pandas DataFrame.append while retaining ordering/labels. |
| `preprocess/model.py` | Use torchvision's explicit weights API with the same intended ImageNet weights. |
| `model/fusion.py`, `preprocess/preprocess.py` | Explicit restricted CPU checkpoint loading. |
| `model/swin_transformer.py` | Restricted loading, explicit meshgrid indexing, and the original reentrant checkpoint behavior. |
| `tests/test_compatibility.py` | CPU compatibility and rejected-pickle regressions; image codec, TLS bundle, and lock smoke checks. |
| `README.md`, `SECURITY_REVIEW.md`, `.gitignore` | Installation/limitations, security evidence, and local artifact exclusions. |

The five production Python files above carry forward the original October 12
compatibility changes; no additional production Python changes were needed on
October 25. This refresh updates requirements, adds constraints and two tests,
and updates documentation. It is not solely a requirements change relative to
the public remote, and passing small CPU tests does not establish that direct
publication to the default branch is free of compatibility risk.

## Advisory coverage and selected versions

| Dependency | Original | Proposed | Relevant advisory coverage |
| --- | --- | --- | --- |
| Pillow | 8.1.0 | 13.0.0 | [CVE-2023-50447](https://github.com/advisories/GHSA-3f63-hfp8-52jq) first fixed in 10.2.0; July 2026 advisories required 12.3.0. The October advisories above make 12.3.0 insufficient and require 13.0.0. |
| torch / torchvision | 1.9.0+cu111 / 0.10.0+cu111 | 2.14.1 / 0.29.1 | [CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) requires 2.6.0; [CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) requires 2.10.0; the updated [CVE-2025-3000](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) range requires 2.13.0. The proposed pair is the current [torch patch release](https://github.com/pytorch/pytorch/releases/tag/v2.14.1) and corresponding torchvision release. |
| scikit-learn | 0.24.1 | 1.9.1 | [CVE-2020-28975](https://github.com/advisories/GHSA-jxfp-4rvq-9h9m) requires 1.0.1; later [CVE-2024-5206](https://github.com/advisories/GHSA-jw8x-6495-233v) requires 1.5.0. This code uses confusion-matrix metrics rather than the affected SVM/TF-IDF paths. |
| OpenCV | opencv-python 4.5.1.48 and headless 4.5.3.56 | headless 4.13.0.92 only | The bundled libwebp advisories for [GUI wheels](https://github.com/advisories/GHSA-qr4w-53vh-m672) and [headless wheels](https://github.com/advisories/GHSA-jh2j-j4j9-crg3) require 4.8.1.78. The current 4.x [wheel release](https://github.com/opencv/opencv-python/releases/tag/92) preserves the OpenCV 4 API. OpenCV 5.0.0.93 is newer, but this proposal avoids that major migration. No known PyPI advisory affects 4.13.0.92 in the checked databases. |
| tqdm | 4.56.0 | 4.70.1 | [CVE-2024-34062](https://github.com/tqdm/tqdm/security/advisories/GHSA-g7vv-2v7x-gj9p) requires 4.66.3. This project calls the progress-bar API rather than the affected CLI argument handling. |

The October 12 review retrieved full GitHub reviewed advisory lists then
available. The October 25 refresh checked current PyPI metadata, the six named
Pillow advisories and the first 100 reviewed Pillow entries. Additional GitHub
API pagination returned HTTP 403 (public API rate limit); it was stopped, with
no credential, account, or alternate-host workaround. Thus this report does not
claim a complete October 25 GitHub advisory-list retrieval. The full resolved
package lists were independently audited with current PyPI vulnerability data.
The PyTorch maintainer advisories
also include [tensorpipe/libuv](https://github.com/pytorch/pytorch/security/advisories/GHSA-2rj9-7h5r-q4h8)
(fixed in 2.9.0) and [flatbuffer parsing](https://github.com/pytorch/pytorch/security/advisories/GHSA-g6v3-crfc-cggj)
(fixed in 2.1.0). Those are covered by the proposed version. The maintainer's
Actions expression-injection advisory concerns PyTorch's own CI workflow,
which this repository does not contain.

## Compatibility decisions

- Python 3.12/3.13 is the new target. The original Python 3.9 and CUDA 11.1
  environment cannot be preserved while adopting this dependency stack.
  GPU wheel selection depends on the actual GPU and driver. README installation
  commands keep that choice explicit and support a separate CPU environment.
- `facenet-pytorch==2.6.0` has [published dependency constraints](https://pypi.org/pypi/facenet-pytorch/2.6.0/json)
  `torch>=2.2,<2.3`, `torchvision>=0.17,<0.18`, and `Pillow>=10.2,<10.3`.
  These conflict with the required security fixes. Version
  [2.5.3](https://pypi.org/pypi/facenet-pytorch/2.5.3/json) has no such upper
  bounds. Its bundled MTCNN weights, detection, and Pillow face extraction were
  tested with the new stack. No dependency overrides or `--no-deps` installs
  were used. Its internal `torch.load` calls rely on patched PyTorch's default
  restricted loader; this was exercised with the bundled tensor dictionaries.
- Albumentations 1.3.1 retains ReplayCompose, ToTensorV2, and the existing
  ShiftScaleRotate interface/defaults. Upgrading to 2.x would need a separate
  augmentation-semantics review. Pandas remains on 2.3.3 instead of 3.x.
- SMIC table construction uses a list of rows instead of the deleted
  `DataFrame.append` API. Ordering, selected subjects, labels, and empty results
  are tested. Model architecture, optical-flow parameters, and data paths are
  unchanged.
- The three repository checkpoint loaders now explicitly use
  `weights_only=True, map_location="cpu"`. Tensor state dictionaries load;
  unsupported pickle globals are rejected, with no unrestricted fallback.
  Historical checkpoints with custom/NumPy objects may need conversion in a
  trusted, isolated environment before use. Actual external checkpoint hashes
  and formats have not been verified.
- MobileNet uses the current torchvision weights API; the former
  `pretrained=True` path still selects ImageNet V1 weights. Swin meshgrid uses
  explicit `indexing="ij"`; activation checkpointing explicitly keeps the
  original reentrant behavior. The small-model test compares forward output
  and gradients with checkpointing enabled and disabled.
- One headless OpenCV wheel replaces the two conflicting `cv2` providers, as
  recommended by the [official packaging instructions](https://pypi.org/project/opencv-python-headless/4.13.0.92/).
  The code does not call OpenCV GUI functions. Unused moviepy, torchaudio, and
  the deprecated sklearn shim were removed. Torchsampler uses a fixed PyPI
  release instead of a mutable GitHub `master.zip` URL.

## Validation and evidence

Validation was rerun on October 25 using the existing independent virtual
environment on macOS 26.6.2 arm64,
CPython 3.13.15. All dependency/cache writes were confined to the task workspace
or temporary directories. Existing research environments, Blender, the other
project, and GUI/browser state were not modified. CPU/OpenCV worker counts were
limited to one; no GPU computation, training data, or external model weights
were downloaded. MTCNN's small weights ship inside its installed wheel.

- Installation of binary wheels succeeded; `uv pip check` passed.
- All dependency and project-module imports succeeded. `main.py --help`,
  `prepare.py --help`, Python compilation, and `git diff --check` passed.
- `python -m unittest discover -s tests -v`: **12 tests passed**. These cover
  synthetic SMIC features and augmentation replay, optical flow, sampling,
  CASME2/SAMM Excel metadata, TIM interpolation, small Swin/Fusion/TimeSFormer
  forward/backward paths, a ResNeXt bottleneck, bundled MTCNN/Pillow extraction,
  synthetic CPU landmark checkpoint loading, rejected pickle globals, metrics,
  and TensorBoard figure output, plus Pillow codec/torchvision interoperability
  and CA-bundle parsing/file-lock exclusion. Tests disable socket connections.
- `pip-audit==2.10.1` checked all **59 resolved runtime packages**: **0 known
  vulnerabilities, 0 skipped packages**. The 79-package environment including
  audit tooling also had 0 findings. Audits used `--disable-pip --no-deps` on
  complete resolved manifests, not just the direct requirements.
- Python 3.12/macOS 14 arm64 and Python 3.13/Linux x86_64 CPU wheel resolution
  passed with the final constraints. These are metadata checks, not runtime
  tests on Python 3.12 or Linux. The initial macOS 13 target failed because
  PyTorch publishes these Mac wheels for macOS 14 or later; the unsupported
  target's diagnostic was retained rather than relaxing version requirements.

The adjacent task `evidence/2026-10-25/` directory contains current metadata,
before/after manifests and audits, installation/CLI/test logs, preserved older
artifacts, and the refreshed validation summary. October 12 evidence remains
separate. `requirements.txt` plus `constraints.txt` select the tested macOS
runtime versions. Re-resolve, test, and re-audit before changing them or using
another platform.

## Remaining limits

Real SMIC/CASME2/SAMM data, the historic landmark/video checkpoints, full model
sizes, CUDA kernels, GPU memory, distributed training, and paper accuracy were
not validated. `main.py`/`train.py` still assume CUDA; a CPU smoke-test environment
does not make the complete training entry point CPU compatible. Confirm the
target OS, Python, GPU, driver, and trusted checkpoint files before using the
new stack for research.

The synthetic tests exposed existing numerical warnings in `meter.py`
(`np.divide(..., where=...)` without initialized `out` for missing classes) and
`dataset/tim.py` (complex-to-real casting). These calculations were kept out of
the security patch to avoid changing research metrics without a dedicated
review. Both need attention before treating new training metrics as a faithful
reproduction.

An audit result covers known package advisories as of this review; it is not a
complete native-library binary scan or a guarantee about untrusted model/data
files. Private Dependabot status must be checked after any separately approved
GitHub update. No publication action has been taken.
