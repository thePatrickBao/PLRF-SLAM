# PLRF-SLAM

Proactive LoFTR rescue for RGB-D SLAM under motion blur, built on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3).

Motion blur reduces the number of features that ORB-SLAM3 can track. Instead of running a learned matcher on every frame, this project monitors the number of tracking inliers and calls [LoFTR](https://github.com/zju3dv/LoFTR) only when tracking degrades. LoFTR matches the degraded frame with a recent keyframe, and one of two rescue methods is applied:

| Method | Output | How it works |
|---|---|---|
| **PLR** (Proactive LoFTR Rescue) | Camera pose | Lifts the LoFTR matches to 3D with the keyframe depth, solves the pose by PnP with RANSAC, and replaces the ORB-SLAM3 pose if the two are consistent |
| **PLRF** (PLR with Frame Output) | Sharpened frame | Sharpens the frame along the estimated blur direction where LoFTR finds reliable matches, then lets ORB-SLAM3 re-track it. The result is kept only if the number of inliers increases |

PLR also supports stereo input. PLRF requires RGB-D input.

## Code structure

| File | Purpose |
|---|---|
| `LoFTRMatcher.h/.cc` | LoFTR inference with ONNX Runtime |
| `AnchorManager.h/.cc` | Cache of recent keyframes used as anchors |
| `RescueModule.h/.cc` | Rescue module |
| `Tracking.h/.cc`, `Frame.h/.cc` | Modified ORB-SLAM3 files that trigger and apply the rescue |

Headers are in `include/`, sources are in `src/`.

## Requirements

Tested on Ubuntu 20.04 with an Intel Core i7-9750H and an NVIDIA GeForce GTX 1650 Max-Q.

- The dependencies of ORB-SLAM3 (Pangolin, OpenCV, Eigen3); see `Dependencies.md` and `apt-dependencies.txt`
- [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) 1.17.1, GPU version, with matching CUDA and cuDNN

## Installation

**1. ONNX Runtime.** Download the GPU package for Linux and extract it to `~/onnxruntime`, so that `~/onnxruntime/include` and `~/onnxruntime/lib` exist. To use another location, change `ONNXRUNTIME_ROOT_PATH` in `CMakeLists.txt`.

**2. LoFTR model.** Download `loftr_indoor.onnx` from the Releases page of this repository and place it in the `models` folder:

```bash
mkdir -p models
mv ~/Downloads/loftr_indoor.onnx models/
```

The model was converted from the official LoFTR indoor weights and takes 744 x 480 grayscale images. To use another location, set `export LOFTR_MODEL_PATH=/path/to/loftr_indoor.onnx`.

**3. Build.**

```bash
chmod +x build.sh
./build.sh
```

## Usage

Without any environment variable, the program runs the original ORB-SLAM3. PLR and PLRF are enabled with environment variables.

The examples below use a TUM RGB-D freiburg1 sequence. `associate.txt` is the RGB-depth association file created with the `associate.py` tool of the TUM RGB-D benchmark.

```bash
DATASET=/path/to/rgbd_dataset_freiburg1_desk
```

**ORB-SLAM3 (baseline)**

```bash
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM1.yaml \
    $DATASET $DATASET/associate.txt
```

**PLR**

```bash
LOFTR_PROACTIVE=1 LOFTR_TRIGGER_TH=250 LOFTR_THROTTLE=10 LOFTR_UNDIST=1 \
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM1.yaml \
    $DATASET $DATASET/associate.txt
```

**PLRF**

```bash
LOFTR_PROACTIVE=1 LOFTR_TRIGGER_TH=250 LOFTR_THROTTLE=15 LOFTR_UNDIST=1 \
LOFTR_SHARPEN=1 LOFTR_SHARPEN_RATIO=1 \
LOFTR_SHOCK_ITERS=4 LOFTR_SHOCK_DT=0.1 LOFTR_SHOCK_SIGMA=10 \
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM1.yaml \
    $DATASET $DATASET/associate.txt
```

**PLR with stereo input (EuRoC)**

```bash
LOFTR_PROACTIVE=1 LOFTR_TRIGGER_TH=150 LOFTR_THROTTLE=20 \
./Examples/Stereo/stereo_euroc Vocabulary/ORBvoc.txt Examples/Stereo/EuRoC.yaml \
    /path/to/V1_01_easy Examples/Stereo/EuRoC_TimeStamps/V101.txt
```

The estimated trajectory is saved to `CameraTrajectory.txt` and can be evaluated with [evo](https://github.com/MichaelGrupp/evo):

```bash
evo_ape tum $DATASET/groundtruth.txt CameraTrajectory.txt -a
```

## Parameters

| Variable | Description |
|---|---|
| `LOFTR_PROACTIVE` | Set to 1 to enable the rescue |
| `LOFTR_SHARPEN` | Set to 1 to use PLRF instead of PLR |
| `LOFTR_TRIGGER_TH` | Inlier threshold below which the rescue is triggered |
| `LOFTR_THROTTLE` | Minimum interval between two rescues, in frames |
| `LOFTR_UNDIST` | Set to 1 for images with lens distortion, such as TUM freiburg1 |
| `LOFTR_SHARPEN_RATIO` | The sharpened frame is accepted only if its number of inliers exceeds the original number times this ratio |
| `LOFTR_SHOCK_ITERS` | Number of shock filter iterations |
| `LOFTR_SHOCK_DT` | Step size of the shock filter |
| `LOFTR_SHOCK_SIGMA` | Standard deviation of the Gaussian for the weight map, in pixels |
| `LOFTR_MODEL_PATH` | Path to the LoFTR ONNX model |

The normal number of inliers depends on the scene, so `LOFTR_TRIGGER_TH` should be chosen for each sequence. The values used for TUM freiburg1 are:

| 360 | desk | desk2 | room | rpy | plant | teddy | floor | xyz |
|---|---|---|---|---|---|---|---|---|
| 240 | 250 | 180 | 180 | 280 | 160 | 150 | 100 | 350 |

## License

This project is based on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) and is released under the GPLv3 license. Feature matching uses [LoFTR](https://github.com/zju3dv/LoFTR).
