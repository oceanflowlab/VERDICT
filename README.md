# VERDICT: Unleashing Cross-Method Complementarity for Spatio-Temporal Video Grounding through Debate

<div align="center">

**[AAAI 2027]** Official implementation of VERDICT.

[Data and Predictions](#data-preparation) · [Reproduce the Main Results](#reproduce-the-main-results)

<!-- Add Paper and Extended Version with Supplementary Material links here when public. -->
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

Download [verdict-inputs.zip from the v1.0 release](https://github.com/oceanflowlab/VERDICT/releases/download/v1.0/verdict-inputs.zip) and save it as `data/verdict-inputs.zip` in the repository. Leave it zipped. For CPU replay, you need only this archive and the annotations for the benchmark you want to evaluate.

**Annotations.** Follow the [TA-STVG data preparation guide](https://github.com/HengLan/TA-STVG#dataset-preparation) and set `ANNOTATIONS` to the directory containing the benchmark folders below.

```text
$ANNOTATIONS/
  hc-stvg/annos/test.json
  hc-stvg2/annos/test.json
  hc-stvg2/annos/full.json
  vidstg/annos/test.json
```

**HC-STVG v2.** Both method pairs use the same 2,000 validation IDs in `verdict-inputs.zip`. Copy `data/hc-stvg2/annos/test.json` from the [TA-STVG annotation archive](https://huggingface.co/Gstar666/TASTVG/blob/38e89a5895346d77cba87b0273f9ede95874befc/data.tar) to `$ANNOTATIONS/hc-stvg2/annos/test.json`. Save [STVG-R1’s `val_v2.json`](https://raw.githubusercontent.com/XiaowZhang00/stvg-r1/0bea9e57d5e26e3581d9f6f94f487352f71b08c9/hcstvgv2/anno_v2/val_v2.json) alongside it as `full.json`. The evaluator uses TA-STVG annotations for 1,902 samples and reads only the remaining 98 from `full.json`. This preserves the main table’s ground-truth boxes for the 534 shared samples whose boxes differ between releases.

<details>
<summary>Using the original VidSTG annotations</summary>

If you do not have the preprocessed VidSTG test file, place [test_annotations.json](https://github.com/Guaranteer/VidSTG-Dataset/blob/master/annotations/test_annotations.json) and [validation-annotation.zip](https://huggingface.co/datasets/shangxd/vidor/blob/main/validation-annotation.zip) in `$ANNOTATIONS/vidstg/`.

</details>

**For inference on videos**, also download the original videos for your benchmark. Pass the video directory to `--videos`, keeping the relative paths used in the input archive.

- **HC-STVG v1 and v2** — [Official dataset and video downloads](https://github.com/tzhhhh123/HC-STVG#readme).
- **VidSTG** — [Raw videos from VidOR](https://xdshang.github.io/docs/vidor.html) and [VidSTG splits and annotations](https://github.com/Guaranteer/VidSTG-Dataset#data). The VidSTG test set uses VidOR validation videos.

| Dataset key | Evaluation split | Samples per setting | Available inputs (`--pair`) |
| --- | --- | ---: | --- |
| `hc-v1` | HC-STVG v1 test | 1,160 | `CG_TA`, `TA_STCAT`, `CG_STCAT`, `PTD_DeViL` |
| `hc-v2` | HC-STVG v2 validation | 2,000 | `CG_TA`, `PTD_DeViL` |
| `vid-decl` | VidSTG declarative test queries | 4,610 | `CG_TA`, `TA_STCAT`, `CG_STCAT`, `PTD_DeViL` |
| `vid` | VidSTG interrogative test queries | 5,693 | `CG_TA`, `TA_STCAT`, `CG_STCAT` |

The three-input HC-STVG v1 setting is also available as `--dataset hc-v1 --pair CG_STCAT_TA`.

## 📊 Inference and Evaluation

### Reproduce the main results

Archived results can be evaluated on CPU with Python 3.10+ and NumPy. From the repository root, run:

```bash
export ANNOTATIONS=/path/to/local/annotations
python -B evaluate.py --annotations "$ANNOTATIONS" --three-input --output verification.json
```

This command reconstructs predictions from archived evidence and evaluates them on CPU. It reports m_tIoU, m_vIoU, vIoU@0.3, and vIoU@0.5 for all ten main-table settings. The `--three-input` flag includes the additional HC-STVG v1 experiment. Two results to check are:

| HC-STVG v1 setting | m_tIoU (%) | m_vIoU (%) |
| --- | ---: | ---: |
| TA-STVG × STCAT | 55.01 | 40.43 |
| CG-STVG × STCAT × TA-STVG | 55.63 | 40.83 |

The archived PTD × DeViL result on all 4,610 VidSTG declarative queries includes Interaction (A2/N2) rescoring. It reproduces 53.16% m_tIoU, 36.26% m_vIoU, 51.26% vIoU@0.3, and 35.62% vIoU@0.5. To replay this setting alone, pass `--setting vid-decl/PTD_DeViL` in place of `--three-input`.

### Reproduce the VidSTG interrogative results

With the VidSTG test annotations, run all four supplementary-table pairs on CPU:

```bash
python -B evaluate.py --inter --annotations "$ANNOTATIONS" --output vid-inter.json
```

The evaluator replays the archived evidence, including Interaction (A2/N2), for all 5,693 queries per pair. It reports the four frame-level metrics and computes each gain over the stronger input before rounding. For the three task-specific pairs, a frame covered by exactly one proposal uses its box. Other frames use TA-STVG for the two pairs containing TA-STVG and CG-STVG for CG × STCAT.

For PTD × DeViL, the evaluator uses PTD's boxes where it has coverage within its proposal and uses DeViL's boxes to fill gaps within DeViL's proposal. Run `--setting vid/PTD_DeViL` to replay this pair alone. It is included for CPU replay. The `vid` inference inputs listed above cover the three task-specific pairs.

### Run VERDICT on videos

To run VERDICT with TA-STVG and STCAT on HC-STVG v1, set `--videos` to the video root and `--work` to an existing directory on a dedicated data mount:

```bash
python -B run.py infer \
  --dataset hc-v1 --pair TA_STCAT --annotations "$ANNOTATIONS" \
  --videos /path/to/hc-stvg-v1/videos --model "$MODEL_DIR" \
  --gpu 0 --work /path/to/data-mount/experiments
```

The launcher prints the output directory. To evaluate the run, pass its `predictions.jsonl` to the evaluator:

```bash
python -B evaluate.py --setting hc-v1/TA_STCAT --annotations "$ANNOTATIONS" \
  --predictions /path/to/run/predictions.jsonl --output evaluation.json
```

For other settings, use the dataset key and method pair listed in [Data Preparation](#data-preparation). For the main table and the VidSTG interrogative table, pass the same `dataset/pair` to `--setting` for evaluation. By default, VERDICT uses Entity, Action, and Continuity on HC-STVG and adds Interaction on VidSTG.

## 📝 Citation

If you find our work helpful for your research, please consider citing our paper:

```bibtex

```
