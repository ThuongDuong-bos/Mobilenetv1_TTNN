# MobileNetV1 TTNN

This repository contains a **MobileNetV1** implementation using **TTNN** on **Tenstorrent Wormhole**, with a **PyTorch reference model** for correctness validation.

## Project Structure

```
mobilenet/
├── reference/                # PyTorch MobileNetV1
│   ├── blocks.py             # Depthwise Separable block
│   └── mobilenet_v1.py
│
├── tt/
│   ├── blocks.py             # TT Conv2D + DWSeparable wrappers
│   ├── configs.py            # Conv2D configs per layer
│   ├── mobilenetv1_ttnn.py   # MobileNetV1 TTNN model
│   └── model_preprocessing.py# Weight processed: Torch → TTNN + Conv/BN folding
│
├── tests/
│   └── mobilenetv1_test.py   
│
├── info/log/                 # tt-perf-report logs
└── model0.pth                # Torch model weights
```

## What This Project Does

- Implements **MobileNetV1** using **TTNN**
- Uses **Conv + BatchNorm folding** during preprocessing
- Runs **Torch and TTNN inference** side-by-side
- Verifies correctness using **PCC**
- Supports **performance profiling** with `tt-perf-report`


## Getting Started

### Run Inference + PCC Check

```bash
python tests/mobilenetv1_test.py
```


## Performance Profiling

Run with Tracy enabled:

```bash
python -t tracy -r -p -v tests/mobilenetv1_test.py
```

Generate performance report:

```bash
tt-perf-report /output/dir > info/log/log_xx_xx.txt
```

## Notes

- Torch input: **NCHW**
- TTNN input: **NHWC**
- All TT tensors use **bfloat16**
- Conv behavior is configured in `tt/configs.py`

---
