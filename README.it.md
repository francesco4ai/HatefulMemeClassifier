# Classificazione multimodale di meme d'odio

[English](README.md) | **Italiano**

[![Python Version](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Version](https://img.shields.io/badge/PyTorch-1.7%2B-orange.svg)](https://pytorch.org/)

## Panoramica

Questo repository contiene il progetto realizzato per l'esame di **Analisi di Social Network e Media** del corso di Laurea Magistrale in Ingegneria Informatica dell'**Università della Calabria**, completato a **settembre 2023**.

Una descrizione dettagliata del lavoro è disponibile nella [relazione di progetto](docs/Relazione%20progetto%20ASNM.pdf) e nella [presentazione](docs/Presentazione%20progetto%20ASNM.pptx) presenti nella cartella `docs/`.

## Indice

- [Obiettivo](#obiettivo)
- [Struttura del repository](#struttura-del-repository)
- [Installazione](#installazione)
- [Dataset](#dataset)
- [Metodologia](#metodologia)
- [Risultati](#risultati)
- [Autori](#autori)
- [Riferimenti](#riferimenti)

## Obiettivo

L'obiettivo del progetto è progettare e addestrare un **modello di deep learning multimodale** in grado di classificare i meme come *Hateful* (d'odio) o *Not-Hateful* (non d'odio), sfruttando sia l'immagine sia il testo di ciascun meme.

Il progetto confronta diverse architetture di deep learning, concentrandosi sull'estrazione delle feature da immagini e testi e sulle modalità di fusione delle due componenti ai fini della classificazione. Il dataset è stato rilasciato da Facebook per l'Hateful Memes Challenge e contiene 9.000 campioni (8.500 per l'addestramento e 500 per il test). Al termine della competizione, i partecipanti sono stati classificati in base alle prestazioni dei rispettivi modelli ([migliori soluzioni della competizione](https://github.com/drivendataorg/hateful-memes/tree/main)).

## Struttura del repository

| Percorso | Descrizione |
| --- | --- |
| `data/` | Annotazioni di addestramento e di test. Le immagini vanno scaricate da [Kaggle](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset/code) e inserite nella cartella `data/img/`. |
| `docs/` | Relazione e presentazione del progetto. |
| `models/` | Checkpoint dei parametri del modello. I pesi addestrati non sono inclusi a causa delle loro dimensioni; per ottenerli e riprodurre i risultati è possibile contattare l'autore. |
| `impl2.ipynb` | Pipeline di addestramento e valutazione della seconda implementazione. |
| `clip_cross.ipynb` | Pipeline di addestramento e valutazione del modello basato su CLIP con cross fusion (terza implementazione). |
| `requirements.txt` | Dipendenze Python. |

## Installazione

1. Clonare il repository:
   ```bash
   git clone https://github.com/francesco4ai/hateful-meme-classifier.git
   cd hateful-meme-classifier
   ```
2. Creare un ambiente virtuale con conda:
   ```bash
   conda create -n meme_classifier python=3.7
   ```
3. Attivare l'ambiente:
   ```bash
   conda activate meme_classifier
   ```
4. Installare le dipendenze:
   ```bash
   pip install --user --requirement requirements.txt
   ```

## Dataset

Il dataset è disponibile su [Kaggle](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset/code). Ogni campione è composto da due attributi e da un'etichetta di classe:

| Campo | Descrizione |
| --- | --- |
| Immagine | Il contenuto visivo del meme. |
| Testo | Il testo trascritto dall'immagine del meme. |
| Etichetta | Valore binario: `0` per *Not-Hateful*, `1` per *Hateful*. |

Il training set presenta uno sbilanciamento tra le classi, con **5.450** campioni *Not-Hateful* e **3.050** campioni *Hateful*.

## Metodologia

### Preprocessing

1. **Bilanciamento delle classi**: il training set è stato bilanciato tramite downsampling.
2. **Preprocessing delle immagini**:
   - rimozione del testo dalle immagini, per ridurre il rumore durante l'estrazione delle feature;
   - ridimensionamento delle immagini a 224x224 pixel.
3. **Preprocessing del testo**: il testo non è stato modificato, per preservarne il significato retorico e contestuale.

Il progetto si è articolato in più implementazioni, ciascuna volta a migliorare le prestazioni di classificazione attraverso modifiche all'architettura e alle tecniche di estrazione delle feature.

### Prima implementazione

- **Modello per le immagini**: Vision Transformer `dinov2-base`
- **Modello per il testo**: Sentence Transformer `sentence-t5-large`
- **Fusione**: layer densi sugli embedding concatenati (768 dimensioni ciascuno)
- **Esito**: loss pari a 0,021 dopo 50 epoche, ma prestazioni vicine a quelle di un classificatore dummy.

### Seconda implementazione

- **Modello per le immagini**: `google/vit-base-patch16-224-in21k`
- **Modello per il testo**: `all-mpnet-base-v2`
- **Fusione**: layer densi sugli embedding concatenati (768 dimensioni ciascuno)
- **Esito**: nessun miglioramento significativo delle metriche di valutazione.

### Terza implementazione: modello basato su CLIP

La terza implementazione è un **modello basato su CLIP** che segue l'architettura descritta in [HateClipper](https://github.com/gokulkarthik/hateclipper).

- **Encoder delle immagini**: `openai/clip-vit-large-patch14`
- **Encoder del testo**: Transformer con masked self-attention
- **Varianti di fusione**:
  - **Concatenation fusion**: concatenazione degli embedding di immagine e testo;
  - **Align fusion**: prodotto elemento per elemento degli embedding;
  - **Cross fusion**: prodotto matriciale degli embedding, seguito da un'operazione di flattening.

La variante **cross fusion** ha ottenuto le prestazioni migliori ed è stata scelta come modello finale.

<p align="center">
    <img src="docs/img/model_arch.png" alt="Architettura del modello basato su CLIP" width="600"/>
    <br/>
    <em>Architettura del modello basato su CLIP.</em>
</p>

## Risultati

Esempi di meme *Not-Hateful* e *Hateful* tratti dal dataset:

<p align="center">
    <img src="docs/img/meme_examples.png" alt="Esempi di meme Not-Hateful e Hateful" width="500"/>
</p>

Il modello finale basato su CLIP con cross fusion ha raggiunto un'**AUC di 0,72** sul test set.

<p align="center">
    <img src="docs/img/scores.png" alt="Metriche di valutazione" width="400"/>
    <img src="docs/img/confusion_matrix.png" alt="Matrice di confusione" width="400"/>
    <img src="docs/img/ROC.png" alt="Curva ROC" width="400"/>
</p>

## Authors

- [Francesco De Luca](https://github.com/francesco4ai)

Il progetto è stato sviluppato in collaborazione con [Fulvio D'Atri](https://github.com/fulvio9999) and [Simone Amirato](https://github.com/SimoneA27).

## References

[1] Kiela, D., Firooz, H., Mohan, A., Goswami, V., Singh, A., Ringshia, P., Testuggine, D. **The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes.** *Advances in neural information processing systems* (2020). [link](https://proceedings.neurips.cc/paper/2020/file/1b84c4cee2b8b3d823b30e2d604b1878-Paper.pdf)

[2] Kumar, G. K., Nandakumar, K. **Hate-CLIPper: Multimodal Hateful Meme Classification based on Cross-modal Interaction of CLIP Features.** *Proceedings of the second workshop on NLP for positive impact (NLP4PI)* (2022). [link](https://arxiv.org/abs/2210.05916)

