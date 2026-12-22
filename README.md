# Multimodal Hateful Meme Classification

**English** | [Italiano](README.it.md)

[![Python Version](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Version](https://img.shields.io/badge/PyTorch-1.7%2B-orange.svg)](https://pytorch.org/)

## Overview

This repository contains the project developed for the **Analisi di Social Network e Media** (Social Network and Media Analysis) course of the Master's degree in Computer Engineering at the **University of Calabria**, completed in **September 2023**.

A detailed description of the work is available in the [project report](docs/Relazione%20progetto%20ASNM.pdf) and in the [presentation](docs/Presentazione%20progetto%20ASNM.pptx) in the `docs/` folder (both in Italian).

## Table of Contents

- [Objective](#objective)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Authors](#authors)
- [References](#references)

## Objective

The goal of the project is to design and train a **multimodal deep learning model** that classifies memes as *Hateful* or *Not-Hateful*, using both the image and the text of each meme.

The project compares several deep learning architectures, focusing on feature extraction from images and text and on how the two modalities are fused for classification. The dataset was released by Facebook for the Hateful Memes Challenge and contains 9,000 samples (8,500 for training and 500 for testing). At the end of the challenge, participants were ranked by the performance of their models ([top solutions of the competition](https://github.com/drivendataorg/hateful-memes/tree/main)).

## Repository Structure

| Path | Description |
| --- | --- |
| `data/` | Training and test annotations. The images must be downloaded from [Kaggle](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset/code) and placed in `data/img/`. |
| `docs/` | Project report and presentation. |
| `models/` | Model checkpoints. The trained weights are not included because of their size; contact the author to obtain them and reproduce the results. |
| `impl2.ipynb` | Training and evaluation pipeline of the second implementation. |
| `clip_cross.ipynb` | Training and evaluation pipeline of the CLIP-based model with cross fusion (third implementation). |
| `requirements.txt` | Python dependencies. |

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/francesco4ai/hateful-meme-classifier.git
   cd hateful-meme-classifier
   ```
2. Create a conda virtual environment:
   ```bash
   conda create -n meme_classifier python=3.7
   ```
3. Activate the environment:
   ```bash
   conda activate meme_classifier
   ```
4. Install the dependencies:
   ```bash
   pip install --user --requirement requirements.txt
   ```

## Dataset

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset/code). Each sample consists of two attributes and a class label:

| Field | Description |
| --- | --- |
| Image | The visual content of the meme. |
| Text | The text transcribed from the meme image. |
| Label | Binary label: `0` for *Not-Hateful*, `1` for *Hateful*. |

The training set is imbalanced, with **5,450** *Not-Hateful* samples and **3,050** *Hateful* samples.

## Methodology

### Preprocessing

1. **Class balancing**: the training set was balanced through downsampling.
2. **Image preprocessing**:
   - text was removed from the images to reduce noise during feature extraction;
   - images were resized to 224x224 pixels.
3. **Text preprocessing**: the text was left unchanged to preserve its rhetorical and contextual meaning.

The project went through several implementations, each aimed at improving classification performance through changes to the architecture and to the feature extraction techniques.

### First implementation

- **Image model**: Vision Transformer `dinov2-base`
- **Text model**: Sentence Transformer `sentence-t5-large`
- **Fusion**: dense layers on the concatenated embeddings (768 dimensions each)
- **Outcome**: loss of 0.021 after 50 epochs, but performance close to that of a dummy classifier.

### Second implementation

- **Image model**: `google/vit-base-patch16-224-in21k`
- **Text model**: `all-mpnet-base-v2`
- **Fusion**: dense layers on the concatenated embeddings (768 dimensions each)
- **Outcome**: no significant improvement in the evaluation scores.

### Third implementation: CLIP-based model

The third implementation is a **CLIP-based model** that follows the architecture described in [HateClipper](https://github.com/gokulkarthik/hateclipper).

- **Image encoder**: `openai/clip-vit-large-patch14`
- **Text encoder**: Transformer with masked self-attention
- **Fusion variants**:
  - **Concatenation fusion**: concatenation of the image and text embeddings;
  - **Align fusion**: element-wise product of the embeddings;
  - **Cross fusion**: matrix product of the embeddings, followed by flattening.

The **cross fusion** variant achieved the best performance and was selected as the final model.

<p align="center">
    <img src="docs/img/model_arch.png" alt="Architecture of the CLIP-based model" width="600"/>
    <br/>
    <em>Architecture of the CLIP-based model.</em>
</p>

## Results

Examples of *Not-Hateful* and *Hateful* memes from the dataset:

<p align="center">
    <img src="docs/img/meme_examples.png" alt="Examples of Not-Hateful and Hateful memes" width="500"/>
</p>

The final CLIP-based model with cross fusion reached an **AUC of 0.72** on the test set.

<p align="center">
    <img src="docs/img/scores.png" alt="Evaluation scores" width="400"/>
    <img src="docs/img/confusion_matrix.png" alt="Confusion matrix" width="400"/>
    <img src="docs/img/ROC.png" alt="ROC curve" width="400"/>
</p>

## Authors

- [Francesco De Luca](https://github.com/francesco4ai)

The project was developed in collaboration with [Fulvio D'Atri](https://github.com/fulvio9999) and [Simone Amirato](https://github.com/SimoneA27).

## References

[1] Kiela, D., Firooz, H., Mohan, A., Goswami, V., Singh, A., Ringshia, P., Testuggine, D. **The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes.** *Advances in neural information processing systems* (2020). [link](https://proceedings.neurips.cc/paper/2020/file/1b84c4cee2b8b3d823b30e2d604b1878-Paper.pdf)

[2] Kumar, G. K., Nandakumar, K. **Hate-CLIPper: Multimodal Hateful Meme Classification based on Cross-modal Interaction of CLIP Features.** *Proceedings of the second workshop on NLP for positive impact (NLP4PI)* (2022). [link](https://arxiv.org/abs/2210.05916)
