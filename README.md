# Late Fusion-based Video Transformer for Facial Micro-expression Recognition
This implementation is ans official code on the paper [*Late Fusion-based Video Transformer for Facial Micro-expression Recognition*](https://www.mdpi.com/2076-3417/12/3/1169). In paper, we just validated one micro-facial dataset, SMIC. But we implemented our code to be able to expriment on the CASME2 and SAMM dataset for futher research.

## Requirements
The security update targets Python **3.12 or 3.13**, Pillow **13.0.0**,
PyTorch **2.14.1**, and TorchVision **0.29.1**. Pillow 12.3.0 is affected by the
October 2026 advisories and must not be used for this update. The original
paper used Python 3.9.6 / PyTorch 1.9.0;
the old CUDA 11.1 requirements contain known vulnerabilities and are no longer
the supported installation. Exact numerical reproduction of the paper with the
new stack has not been validated. See [the security review](SECURITY_REVIEW.md)
for advisory sources, compatibility decisions, and the validation limits.

Create a new virtual environment rather than upgrading an existing research
environment:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
```

Keep `requirements.txt` and `constraints.txt` together. The constraints preserve
the transitive versions exercised by the CPU checks; re-resolve, test, and audit
them when updating packages. The October 25 refresh also pins patched certifi,
filelock, and setuptools versions after the full dependency audit found newly
reported vulnerabilities in the previous environment.

On Apple Silicon macOS 14 or newer, install from PyPI:

```sh
.venv/bin/python -m pip install -r requirements.txt
```

For a CPU environment on Linux or Windows, install the CPU wheels first, then
the remaining requirements (use the equivalent virtual-environment executable
paths on Windows):

```sh
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

For NVIDIA training, choose the wheel index for the actual driver and GPU using
the [official PyTorch installer](https://pytorch.org/get-started/locally/), install
the same torch/torchvision versions first, then install `requirements.txt`.
CUDA 11.1 wheels cannot be used with this stack. GPU and distributed training
must be validated on the target system; `main.py` and `train.py` still require
CUDA. Intel macOS and older operating systems are not covered by this setup.

Only `opencv-python-headless` is installed because the code does not use OpenCV
windows. Do not install another `opencv-*` wheel into this environment: they all
provide the same `cv2` module. `facenet-pytorch==2.5.3` is intentional; its newer
2.6.0 release forces vulnerable torch and Pillow versions. Albumentations 1.3.1
retains the project's augmentation API and defaults.

The CPU compatibility checks use synthetic inputs, small models, and bundled
MTCNN weights; they do not download data or models:

```sh
MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mplconfig" XDG_CACHE_HOME="$PWD/.cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python main.py --help
.venv/bin/python prepare.py --help
```

All repository checkpoint loaders explicitly use `weights_only=True` and load
tensors on the CPU before the model moves to its device. Existing checkpoints
must contain a `state_dict` of tensors and supported primitive metadata. Custom
pickled objects are rejected; do not bypass the restriction with
`weights_only=False` or add unverified globals. Obtain checkpoints from a trusted
source and confirm their hash. Real historical checkpoints are not included in
the repository and were not validated in the security update.


## Prepare for Learning
In SMIC, there is no version of face crop. The upper body and background other than the face are not very related to facial micro-expressions, so they should be removed for learning. Then we used [MTCNN](https://github.com/timesler/facenet-pytorch) for face cropping. In addition, we also implemented code using [MobilenetV2](https://github.com/cunjian/pytorch_face_landmark) to obtain face alignment for futher research.

### Usage
You can prepare dataset by using `prepare.py`.
```
python3 prepare.py -h
usage: prepare.py [-h] [--dir DIR] [--gpu GPU] [--ext EXT]

optional arguments:
  -h, --help  show this help message and exit
  --dir DIR   Dataset directory. Ex) data/SMIC
  --gpu GPU   GPU number to use. If not available, use CPU
  --ext EXT   Choose image file extention in dataset
```

For cropping and face alignment, use the following command:
```
python3 prepare.py --dir /path/data/smic --gpu 0 --ext jpg
```
Cropped images and landmarks numpy files will be saved in the following directories separately: 

> Dataset path: `/path/data/smic`
> * Cropped images path: `/path/data/smic_CROP`
> * Landmarks path: `/path/data/smic_LANDMARK`

## Training and Validation
You can train and validate the models in paper by using `main.py`.
```
python3 main.py -h
usage: main.py [-h] [-tb TENSOR_BOARD] [-imgsize IMG_SIZE [IMG_SIZE ...]]
               [-feature {RGB,GRAY,GRAY_OF,ONLY_OF,RGB_OF}] [-interpol {linear,tim}] [-num_frames NUM_FRAMES]
               [-bs BATCH_SIZE] [-lr LR] [-ep EPOCH] [-gpu GPU [GPU ...]] [--imbalanced_sampler] [--subtb] [--visualize]
               MODEL DATA_PATH DATASET

positional arguments:
  MODEL                 Like ch{Num}_{Backbone}. You can choose {Num} in [1, 3, 4, 6] and {Backbone} in [resnext,
                        swin, timesformer].
  DATA_PATH             Dataset directory except dataset name. Ex) /home/data not /home/data/SMIC
  DATASET               Choose your dataset in ['SMIC', 'CASME2', 'SAMM', ;C]

optional arguments:
  -h, --help            show this help message and exit
  -tb TENSOR_BOARD      Tensorboad dir name
  -imgsize IMG_SIZE [IMG_SIZE ...]
                        1 int or 2 int like 120(H) 64(W). For 1 int, resize width and height same
  -feature {RGB,GRAY,GRAY_OF,ONLY_OF,RGB_OF}
                        Choose image mode or use OF with grayscale
  -interpol {linear,tim}
                        Choose using interpolation for fixed sequence length
  -num_frames NUM_FRAMES
                        Video length in frames
  -bs BATCH_SIZE        Train batch size
  -lr LR                Learning rate
  -ep EPOCH             Num of epochs
  -gpu GPU [GPU ...]    GPU number to use. If not available, use CPU
  --imbalanced_sampler  Flag to determine whether to use imbalanced sampler for balancing dataset with respect to class
  --subtb               Flag to determine whether to track each subject metric with Tensorboard
  --visualize           Flag to determine whether to visualize samples and predictions
```


For training and validation the paper's proposed model, use the following command:
```
python3 main.py ch3_1_fusion_cnn_like /path/data SMIC -imgsize 224 -feature GRAY_OF -interpol linear -num_frames 16 -bs 1 -ep 100 --imbalanced_sampler 
```
