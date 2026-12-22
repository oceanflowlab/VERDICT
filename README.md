# VERDICT: Unleashing Cross-Method Complementarity for Spatio-Temporal Video Grounding through Debate

<div align="center">

**[AAAI 2027]** Official implementation of VERDICT.

[Paper](https://arxiv.org/pdf/2612.33068) · [Project Page](https://seto8060.github.io/VERDICT/) · [Video](https://www.youtube.com/watch?v=mXpqP_8XDiM)

[Data and Predictions](#data-preparation) · [Reproduce the Main Results](#reproduce-the-main-results)

<!-- Place the paper teaser below the links once its image is included in the repository. -->

</div>

## ✨ Introduction

Most research on spatio-temporal video grounding (STVG) focuses on improving individual models. Yet different methods often make complementary errors on the same video and query. **How can we use their predictions together when the most reliable predictor varies across videos and scenes?** To answer this question, we propose Verified Evidential Reasoning over Disputed Intervals for Collaborative Spatio-Temporal Video Grounding (**VERDICT**), a training-free framework that uses structured debate to reconcile temporal proposals from two or three upstream predictors. It focuses on the clips where the proposals disagree and verifies the evidence for including or excluding each clip before refining the boundaries.

[![VERDICT framework showing how disputed clips are identified, debated, and scored to refine the final temporal interval.](figures/framework.png)](figures/framework.pdf)

The three stages shown above determine where to debate, what evidence to consider, and how to weigh it.

- **Consensus-Aware Region Decomposition (CARD)** identifies regions covered by some but not all proposals and partitions them into short clips. Each clip poses a local question: should it be included in the target interval?
- **Multi-Perspective Evidential Debate (MED)** asks two sides to argue for and against including each disputed clip. Both sides ground their arguments in concrete visual observations from complementary perspectives such as Entity, Action, and Continuity.
- **R² Scoring** separately evaluates whether the video supports each observation (*Reliability*) and whether that observation supports the side's decision (*Relevance*). VERDICT uses the resulting scores to reconstruct the final temporal interval.

On all tested method-pair settings on HC-STVG v1, HC-STVG v2, and VidSTG, VERDICT improves both m_tIoU and m_vIoU over the stronger input for each metric.

## 🛠️ Installation

### 1. Set up the inference environment

The released backend uses Linux and a single NVIDIA GeForce RTX 4090 (24 GB). From the repository root, create a Python 3.10 environment with FFmpeg and install the pinned dependencies. The PyTorch build uses CUDA 12.9 and requires a compatible NVIDIA driver.

```bash
conda create -n verdict -c conda-forge python=3.10 ffmpeg pip -y
conda activate verdict
python -m pip install -r requirements.txt
```

### 2. Download the model

VERDICT uses the pretrained [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) checkpoint. Set `MODEL_DIR` to a directory on your data drive and download the complete checkpoint there:

```bash
export MODEL_DIR=/path/to/data-mount/models/Qwen3-VL-8B-Instruct
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$MODEL_DIR"
```

For an existing checkpoint, set `MODEL_DIR` to its local directory and pass `--model "$MODEL_DIR"` at inference.

<a id="data-preparation"></a>

## 📦 Data Preparation

### 1. Download the upstream predictions

From the [VERDICT Releases page](https://github.com/oceanflowlab/VERDICT/releases), download `verdict-method-inputs.zip` under **Assets**. Save it as `data/verdict-method-inputs.zip` in the repository and leave it zipped. This single bundle contains the upstream temporal intervals and box tracks for all 15 settings.

### 2. Prepare annotations and videos for your benchmark

Set `ANNOTATIONS` to the parent directory for benchmark annotations. Prepare only the benchmark you plan to run.

```bash
export ANNOTATIONS=/path/to/annotations
```

- **HC-STVG v1.** Follow the [TA-STVG data preparation guide](https://github.com/HengLan/TA-STVG#dataset-preparation) and place the v1 test annotations at `$ANNOTATIONS/hc-stvg/annos/test.json`.
- **HC-STVG v2.** Copy `data/hc-stvg2/annos/test.json` from the [TA-STVG annotation archive](https://huggingface.co/Gstar666/TASTVG/blob/38e89a5895346d77cba87b0273f9ede95874befc/data.tar) to `$ANNOTATIONS/hc-stvg2/annos/test.json`. Save [STVG-R1’s `val_v2.json`](https://raw.githubusercontent.com/XiaowZhang00/stvg-r1/0bea9e57d5e26e3581d9f6f94f487352f71b08c9/hcstvgv2/anno_v2/val_v2.json) alongside it as `full.json` to cover all 2,000 validation samples.
- **VidSTG (Decl. and Inter.).** Download [test_annotations.json](https://github.com/Guaranteer/VidSTG-Dataset/blob/master/annotations/test_annotations.json) to `$ANNOTATIONS/vidstg/`. Both splits use this file. For frame-level evaluation, also place [validation-annotation.zip](https://huggingface.co/datasets/shangxd/vidor/blob/main/validation-annotation.zip) in that directory and leave it zipped.

For `--videos`, use the directory containing the original [HC-STVG video files](https://github.com/tzhhhh123/HC-STVG#readme) (`.mp4` or `.mkv`). For VidSTG, extract the [VidOR validation videos](https://huggingface.co/datasets/shangxd/vidor/blob/main/validation-video.zip) and point `--videos` to the parent of the numbered folders (e.g., `1009/10001787725.mp4`).

### 3. Choose a setting

| Dataset key | Evaluation split | Samples per setting | Available inputs (`--pair`) |
| --- | --- | ---: | --- |
| `hc-v1` | HC-STVG v1 test | 1,160 | `CG_TA`, `TA_STCAT`, `CG_STCAT`, `PTD_DeViL`, `CG_STCAT_TA` |
| `hc-v2` | HC-STVG v2 validation | 2,000 | `CG_TA`, `PTD_DeViL` |
| `vid-decl` | VidSTG declarative test queries | 4,610 | `CG_TA`, `TA_STCAT`, `CG_STCAT`, `PTD_DeViL` |
| `vid-inter` | VidSTG interrogative test queries | 5,693 | `CG_TA`, `TA_STCAT`, `CG_STCAT`, `PTD_DeViL` |

## 📊 Inference and Evaluation

### Reproduce the main results

Use the dataset key and input combination from the table above for both inference and evaluation. Set `VIDEOS` to the video root for that dataset and `WORK` to a directory on a dedicated data mount.

For example, to combine TA-STVG and STCAT on HC-STVG v1, check the inputs on CPU and then run inference:

```bash
export DATASET=hc-v1 PAIR=TA_STCAT
export VIDEOS=/path/to/hc-stvg-v1/videos
export WORK=/path/to/data-mount/experiments
mkdir -p "$WORK"
python -B run.py check --dataset "$DATASET" --pair "$PAIR" --annotations "$ANNOTATIONS" --videos "$VIDEOS"
python -B run.py infer \
  --dataset "$DATASET" --pair "$PAIR" --annotations "$ANNOTATIONS" \
  --videos "$VIDEOS" --model "$MODEL_DIR" --gpu 0 --work "$WORK"
```

Use the output directory printed by the inference command in place of `/path/to/run` below:

```bash
python -B evaluate.py --setting "$DATASET/$PAIR" --annotations "$ANNOTATIONS" \
  --predictions /path/to/run/predictions.jsonl --output evaluation.json
```

For the HC-STVG v1 three-input result (55.63 m_tIoU, 40.83 m_vIoU), set `PAIR=CG_STCAT_TA` before running the same commands.

## 📝 Citation

If you find our work helpful for your research, please consider citing our paper:

```bibtex
@inproceedings{shen2027verdict,
  title     = {{VERDICT}: Unleashing Cross-Method Complementarity for Spatio-Temporal Video Grounding through Debate},
  author    = {Shen, Tao and Zheng, Minghang and Wang, Junyang and Wei, Jingli and Yang, Hongyi and Liu, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
