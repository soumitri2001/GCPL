<div align="center">

# Towards Generative Class Prompt Learning for Fine-grained Visual Recognition

### **BMVC 2024 (Oral)**

[![arXiv](https://img.shields.io/badge/arXiv-2409.01835-b31b1b.svg)](https://arxiv.org/abs/2409.01835)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://soumitri2001.github.io/GCPL/)
[![Video](https://img.shields.io/badge/Video-YouTube-red.svg)](https://youtu.be/G3cKgSaTDJs)

[Soumitri Chattopadhyay](https://scholar.google.com/citations?hl=en&user=AyMx6O4AAAAJ&view_op=list_works&sortby=pubdate)<sup>1</sup> · [Sanket Biswas](https://scholar.google.com/citations?hl=en&user=J-VlCNYAAAAJ&view_op=list_works&sortby=pubdate)<sup>2</sup> · [Emanuele Vivoli](https://scholar.google.com/citations?hl=en&user=BCzPjawAAAAJ&view_op=list_works&sortby=pubdate)<sup>2,3</sup> · [Josep Lladós](https://scholar.google.com/citations?hl=en&user=92pWl-AAAAAJ&view_op=list_works&sortby=pubdate)<sup>2</sup>

<sup>1</sup>University of North Carolina at Chapel Hill &nbsp;&nbsp;|&nbsp;&nbsp; <sup>2</sup>Computer Vision Center, Universitat Autònoma de Barcelona &nbsp;&nbsp;|&nbsp;&nbsp; <sup>3</sup>MICC, University of Florence

</div>

<p align="center">
  <img src="static/images/fullmethod.png" width="100%" alt="GCPL and CoMPLe overview">
</p>

**GCPL** learns a `[CLASS]` token from a few labeled exemplars using a frozen text-to-image latent diffusion model. **CoMPLe** jointly learns all class tokens with a contrastive noise-reconstruction loss. At inference, the learned tokens condition a diffusion classifier.

More figures and results are on the [project page](https://soumitri2001.github.io/GCPL/).

## Setup

```bash
conda env create -f src/environment.yaml
conda activate gcpl
export DATASET_ROOT=/path/to/datasets
cd src
```

Stable Diffusion v1.4 (`CompVis/stable-diffusion-v1-4`) is downloaded from Hugging Face on the first run. Dataset folders must sit under `DATASET_ROOT` using the layouts in `diffusion/dataset/`.

## Usage

### 1. Prepare class prompts

```bash
mkdir -p prompts_gcpl
python scripts/transform_prompts.py -d cars
```

This creates the learned-token prompts used by both methods.

### 2. Train

**GCPL** learns each class token independently:

```bash
python train_gcpl.py \
  --dataset cars \
  --n_shots 16 \
  --seed 1
```

Embeddings are saved under `saved_embeds/vanilla/rerun/num_vectors=1/cars-train-16shot/`.

**CoMPLe** learns all class tokens jointly. On first run, it samples the support set and caches it under `.images_<n_shots>shot_seed<seed>/<dataset>/<class_name>/`:

```bash
python train_comple.py \
  --dataset cars \
  --n_shots 16 \
  --seed 1 \
  --version mse_clr \
  --gamma 0.001
```

Embeddings are saved under `saved_embeds/comple/mse_clr/gamma=0.001/cars/16shots_seed1/ep_final/`. `--version` is required; `mse_clr` is the contrastive MSE variant.

### 3. Run few-shot classification

GCPL:

```bash
python inference_multigpu.py \
  --dataset cars \
  --embeds_path ./saved_embeds/vanilla/rerun/num_vectors=1/cars-train-16shot \
  --method vanilla \
  --n_samples 50 \
  --to_keep 1
```

CoMPLe:

```bash
python inference_multigpu.py \
  --dataset cars \
  --embeds_path ./saved_embeds/comple/mse_clr/gamma=0.001/cars/16shots_seed1/ep_final \
  --method comple \
  --n_samples 50 \
  --to_keep 1
```

Each run prints its output folder under `fewshot_results/`. Compute accuracy with:

```bash
python scripts/print_acc.py --folder <output-folder>
```

## Acknowledgements

GCPL and CoMPLe build heavily on the [Diffusers Textual Inversion example](https://github.com/huggingface/diffusers/tree/main/examples/textual_inversion) (Gal et al., [paper](https://arxiv.org/abs/2208.01618)) for class-token training, and on the [Diffusion Classifier codebase](https://github.com/diffusion-classifier/diffusion-classifier) (Li et al., [paper](https://arxiv.org/abs/2303.16203)) for few-shot inference. We thank the authors for releasing their code.

## Citation

```bibtex
@inproceedings{chattopadhyay2024towards,
  title     = {Towards Generative Class Prompt Learning for Fine-grained Visual Recognition},
  author    = {Chattopadhyay, Soumitri and Biswas, Sanket and Vivoli, Emanuele and Lladós, Josep},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2024}
}
```
