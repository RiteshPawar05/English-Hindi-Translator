---
marp: true
theme: uncover
class: invert
size: 16:9
paginate: true
header: 'Advanced Topics in Machine Learning'
footer: 'English to Hindi Transformer Translation'
transition: slide
style: |
  section {
    background-color: #0f172a;
    background-image: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    font-family: 'Segoe UI', system-ui, sans-serif;
    padding: 30px 50px; /* Reduced from 50px 80px */
    display: flex;
    flex-direction: column;
    justify-content: flex-start; /* Move content up from center */
  }
  h1 {
    color: #38bdf8;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    font-size: 1.8em; /* Reduced from 2.0em */
    margin-bottom: 0.2em;
  }
  h2 {
    color: #818cf8;
    border-bottom: 1px solid #38bdf8; /* Thinner border */
    padding-bottom: 4px;
    margin: 0.2em 0; /* Tightened margins */
    width: 100%;
    font-size: 1.2em; /* Significantly reduced from 1.5em */
  }
  h3 {
    color: #818cf8;
    font-size: 1.0em; /* Reduced from 1.1em */
    margin-top: 0.3em;
    margin-bottom: 0.1em;
    text-align: left;
  }
  ul, li {
    text-align: left;
    font-size: 0.75em; /* Reduced from 0.8em */
    line-height: 1.2;
    margin-bottom: 0.1em;
  }
  p {
    text-align: left;
    font-size: 0.75em; /* Reduced from 0.8em */
    line-height: 1.2;
    margin: 0.3em 0;
  }
  strong {
    color: #f472b6;
  }
  table {
    box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    border-radius: 6px;
    background: rgba(255,255,255,0.05);
    font-size: 0.65em; /* Significantly reduced to fit all rows */
    width: 100%;
    margin-top: 0.5em;
  }
  th {
    background-color: rgba(56, 189, 248, 0.2);
    color: #38bdf8;
    padding: 4px;
  }
  td {
    padding: 4px;
  }
  code {
    color: #a78bfa;
    background: rgba(0,0,0,0.4);
    padding: 0.2em 0.4em;
    border-radius: 4px;
    font-size: 0.85em;
  }
  .mermaid {
    background: white;
    padding: 10px;
    border-radius: 10px;
    transform: scale(0.85);
    margin: -10px auto;
  }
---

# 🌐 English to Hindi Transformer

**Advanced Topics in Machine Learning — Semester Project**

A from-scratch implementation of the Transformer architecture ("Attention Is All You Need", Vaswani et al., 2017) for English to Hindi machine translation.

---

## 🎯 1. Project Objectives

- **Core Goal**: Build a fully functional Neural Machine Translation (NMT) system capable of translating English text to Hindi.
- **Methodology**: Implement the original Transformer architecture strictly from scratch using PyTorch.
- **Educational Aim**: Avoid high-level abstractions (like HuggingFace `AutoModelForSeq2SeqLM`) to deeply understand Attention mechanisms, Positional Encoding, and Encoder-Decoder dynamics.
- **Deployment**: Provide an interactive web interface for real-time translation using Streamlit.

---

## 🧠 2. The Transformer Architecture

### 🔄 1. The Encoder Pipeline
- **Input**: Raw English Sequence
- **Preparation**: Word Embeddings + Positional Encoding
- **Processing**: Passes through **6 stacked Encoder Blocks**
- **Output**: Generates a rich Context Memory

### 🔄 2. The Decoder Pipeline
- **Input**: Target Hindi Sequence
- **Preparation**: Word Embeddings + Positional Encoding
- **Decoding**: Passes through **6 Decoder Blocks** (attends to Encoder's Context Memory)
- **Generation**: Dense Linear Layer + Softmax ➔ **Final Hindi Translation**

- **Parallel Processing**: Unlike RNNs, the entire sequence is processed simultaneously, enabling highly efficient GPU training.

---

## 🏗️ 3. Architecture Deep Dive

- **Multi-Head Attention**: Allows the model to jointly attend to information from different representation subspaces at different positions. (8 Heads used)
- **Positional Encoding**: Injected into the embeddings to give the model information about the relative or absolute position of the tokens in the sequence.
- **Feed-Forward Networks**: Applied to each position separately and identically (dim: 2048) after the attention mechanisms.
- **Layer Normalization**: Applied before each sub-layer, with residual connections around each of the two sub-layers (Add & Norm).

---

## ⚙️ 4. Hyperparameters & Configuration

A centralized `config.py` manages the model architecture definitions:

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| **d_model** | `512` | Dimensionality of the embeddings |
| **Attention Heads** | `8` | Number of Multi-Head Attention heads |
| **Encoder/Decoder Layers** | `6` | Number of stacked blocks |
| **Feed-Forward dim** | `2048` | Inner-layer dimension of FFN |
| **Dropout** | `0.1` | Regularization technique |
| **Max Sequence Length** | `150` | Max padding length for tokens |

---

## 📊 5. Dataset & Preprocessing

- **Dataset utilized**: *IITB English-Hindi Corpus* (`cfilt/iitb-english-hindi` via HuggingFace).
- **Subset Training**: Filtered to **80,000** parallel sentence pairs to optimize for compute constraints.
- **Tokenization**: 
  - Custom trained Word-Level/BPE Tokenizers for both English and Hindi.
  - Vocabulary generated dynamically during the `dataset.py` build sequence.
  - Special Tokens injected: `[PAD]`, `[UNK]`, `[SOS]`, `[EOS]`.

---

## 🚀 6. Training Methodology

- **Optimizer**: Adam Optimizer with a learning rate of `1e-4`.
- **Loss Function**: `CrossEntropyLoss`.
- **Label Smoothing**: Applied at `0.1` to prevent the model from becoming overconfident, improving generalization capability.
- **Batching**: Trained with a batch size of `32` over `10` epochs.
- **Platform**: Hardware-accelerated training using Google Colab's **T4 GPU** using the `train_colab.ipynb` pipeline.
- Model checkpoints (weights) and tokenizer binaries (`.json`) are exported iteratively.

---

## 💻 7. System Implementation

1. **`model.py`**: The architectural core (Encoder, Decoder, Multi-Head Attention, Positional Encoding).
2. **`dataset.py`**: Data pipeline, dynamic tokenizer training, and PyTorch `DataLoader`.
3. **`train.py`**: Training loop orchestrator, validation, and greedy decoding algorithm for evaluation.
4. **`app.py`**: Streamlit web frontend for live interacting and demonstrations.

---

## 🌐 8. Web Application (Streamlit)

- Provides an interactive, user-friendly UI for demonstrating the model.
- **Live Translation**: Users paste English text, and the backend Tokenizes -> Decodes (Greedy Search) -> De-tokenizes -> Renders the Hindi text.
- Connects directly to the PyTorch saved checkpoints (`tmodel_*.pt`).
- Completely containerized logic within `app.py` requiring minimal setup (`streamlit run app.py`).

---

## ✅ 9. Conclusion & Capabilities demonstrated

- **Mathematical Implementation**: Successfully translated the core math of Vaswani et al. into working PyTorch tensors.
- **End-to-End ML Pipeline**: Managed data sourcing, tokenization setup, architecture building, hyperparameter tuning, model training, and web deployment.
- **Result**: A functional, custom-built, parallel NMT system tailored specifically for English-to-Hindi tasks.

---

### Thank You
**Questions & Demonstrations**
