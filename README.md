# What, Where, and Which: Progressive Cost-Space Modeling for Open-Vocabulary Remote Sensing Image Segmentation

Official implementation of PCS-Seg.

**Bobo Xi, Zhixin Cai, Xinyu Wen, Yun Zhang, and Jiaojiao Li<sup>*</sup>**

## Introduction

PCS-Seg is an open-vocabulary remote sensing image segmentation framework that progressively models image-text matching costs across cost construction, spatial propagation, and category interaction. It addresses three questions: **what** category evidence should be globally allocated, **where** spatial evidence should propagate, and **which** categories should interact.

The framework consists of three modules:

- **Quota-guided unbalanced optimal transport (QUOT)** uses image-level semantic quotas to guide global pixel-category assignment and construct the initial cost volume.
- **Phase- and decoherence-modulated window attention (PDMWA)** combines cost coherence, DINO-derived structural distances, and local uncertainty to constrain spatial cost propagation.
- **Image-adaptive semantic graph aggregation (ISGA)** combines textual semantics with current-image cost evidence to construct sparse category relations.

PCS-Seg is trained on a source dataset and evaluated across remote sensing datasets using their text-defined category names, without target-domain annotations for training or model selection. This repository contains training, evaluation, prediction visualization, and QUOT response-analysis code.

## Framework

![Overview of PCS-Seg](assets/framework.png)

QUOT calibrates CLIP and DINO matching responses before fusion. Each subsequent aggregation layer applies PDMWA for spatial propagation and ISGA for category interaction, followed by a dual-stream decoder for pixel-level prediction.

## Main results

We separately train on DLRSD and iSAID and evaluate on the eight datasets in OVRSISBench. The following results are reported in the paper, in percent:

| Training source | Avg. mIoU / mACC | OOD-7 mIoU / mACC |
| --- | ---: | ---: |
| DLRSD | 44.56 / 60.72 | 39.04 / 56.48 |
| iSAID | 34.88 / 58.03 | 28.18 / 53.60 |

Avg. is the equal-weight average over all eight evaluation datasets. OOD-7 averages the seven datasets other than the training source. These averages correspond to m-mIoU and m-mACC in the paper.

## Dataset preparation

Download DLRSD, iSAID, Potsdam, Vaihingen, LoveDA, UAVid, UDD5, and VDD from the dataset package provided by [RSKT-Seg](https://github.com/LiBingyu01/RSKT-Seg):

- [Baidu Netdisk](https://pan.baidu.com/s/1eXPwAbXRIecuy0-ZR6u0-Q?pwd=USTC) (password: `USTC`)
- [OneDrive](https://1drv.ms/f/c/69a773fee5342110/EnsFZEJptAlHgHmyPUkdoksBN-SUP9JPdu-VC_ePsCLEtg?e=cEX1oC)
- [Hugging Face](https://huggingface.co/datasets/kkk2026/OVRSISBenchtest/tree/main)

Place the prepared datasets under `datasets/`.

## Installation

Clone the repository and create the environment on Linux:

```bash
git clone https://github.com/Ynanyuan/PCS-Seg.git
cd PCS-Seg
conda create -n PCS-Seg python=3.8
conda activate PCS-Seg
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

- Linux with Python ≥ 3.8 required
- Ensure that the versions of PyTorch, TorchVision, and Detectron2 are compatible. For more information, refer to [pytorch.org](https://pytorch.org) and the [Detectron2 install guide](https://detectron2.readthedocs.io/tutorials/install.html).

## Pretrained weights

### CLIP

The default configurations use [CLIP ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt), which is downloaded automatically on first use.

### DINO / RSIB

Download the [RSIB checkpoint](https://drive.google.com/file/d/1kH0wDM_Hl4sEQJG8JjILCo0RTx65X7zV/view) provided by [GSNet](https://github.com/yecy749/GSNet), save it as `pretrained/RSIB.pth`, and set:

```bash
export RSIB_CKPT=pretrained/RSIB.pth
```

### PCS-Seg checkpoints

PCS-Seg checkpoint and result download links:

- [Baidu Netdisk](https://pan.baidu.com/s/145HzB2DqBm4orvoRAwqO9w?pwd=46ky) (password: `46ky`)
- [Hugging Face](https://huggingface.co/yunanyuan/PCS-Seg_ckpt)

## Training and evaluation

Training (2 GPUs):

```bash
sh scripts/train.sh configs/vitb_384_isaid.yaml 2 outputs/pcs_isaid
sh scripts/train.sh configs/vitb_384_dlrsd.yaml 2 outputs/pcs_dlrsd
```

Evaluation (2 GPUs):

```bash
sh scripts/eval.sh configs/vitb_384_isaid.yaml 2 outputs/pcs_isaid
sh scripts/eval.sh configs/vitb_384_dlrsd.yaml 2 outputs/pcs_dlrsd
```

Train and evaluate both models sequentially:

```bash
sh scripts/run.sh
```

## Visualization

Edit the paths and dataset settings in the corresponding script before running.

Segmentation visualization:

```bash
sh scripts/vis.sh
```

QUOT response visualization:

```bash
sh scripts/quot.sh
```

## Citation

If you use PCS-Seg in your research, please cite our paper. The BibTeX entry and paper link will be added when the publication metadata is available.

## Acknowledgements

This project builds on the following open-source projects:

- [Detectron2](https://github.com/facebookresearch/detectron2)
- [CLIP](https://github.com/openai/CLIP)
- [DINO](https://github.com/facebookresearch/dino)
- [CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg)
- [GSNet](https://github.com/yecy749/GSNet)
- [RSKT-Seg and OVRSISBench](https://github.com/LiBingyu01/RSKT-Seg)

We thank the authors and dataset contributors for making their work available. Please follow the original licenses and citation requirements when using their code, pretrained weights, and datasets.
