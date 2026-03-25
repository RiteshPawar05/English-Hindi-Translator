# 🌐 English to Hindi Transformer

A **from-scratch** implementation of the Transformer architecture ("Attention Is All You Need", Vaswani et al., 2017) for English → Hindi machine translation.

> **Course:** Advanced Topics in Machine Learning — Semester Project

---

## 📂 Project Structure

| File | Purpose |
|------|---------|
| `model.py` | Full Transformer architecture (Encoder, Decoder, Multi-Head Attention, Positional Encoding) |
| `dataset.py` | Data loading, tokenizer training, and PyTorch Dataset/DataLoader |
| `config.py` | Centralized hyperparameters and path configuration |
| `train.py` | Training loop with validation and greedy decoding |
| `app.py` | Streamlit web UI for live translation |
| `train_colab.ipynb` | Google Colab notebook for GPU-accelerated training |
| `requirements.txt` | Python dependencies |

---

## 🚀 How to Train on Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com) → Click **File** → **Upload notebook** → Upload `train_colab.ipynb`.

2. Look at the **left sidebar** in Colab, click the **Folder icon** 📁, then click the **Upload button** 📄⬆️. Upload these 5 files:
   - `config.py`
   - `dataset.py`
   - `model.py`
   - `train.py`
   - `requirements.txt`

3. **Enable GPU**: Top menu → Runtime → Change runtime type → Hardware accelerator → **T4 GPU**.

4. **Run all cells** sequentially (Runtime → Run all).
   - The notebook will verify your files, install dependencies, download the IITB EN-HI dataset, and train for 10 epochs.
   - Estimated training time: **~2 hours** on T4.

5. After training completes, the final cell will create **two zip files**. Download them from the left sidebar:
   - `atml_trained_weights.zip`
   - `atml_tokenizers.zip`

---

## 🖥️ Running the Web App Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place downloaded files** from Kaggle into this project folder:
   ```
   ATML Project/
   ├── app.py
   ├── config.py
   ├── model.py
   ├── tokenizer_en.json     ← from Kaggle
   ├── tokenizer_hi.json     ← from Kaggle
   └── weights/              ← from Kaggle
       ├── tmodel_00.pt
       ├── ...
       └── tmodel_09.pt
   ```

3. **Launch the UI:**
   ```bash
   streamlit run app.py
   ```

4. Open `http://localhost:8501` in your browser and start translating!

---

## 🏗️ Architecture Overview

```
Input (EN) → [Embedding + Pos Encoding] → Encoder (×6) → Encoder Output
                                                              ↓
Input (HI) → [Embedding + Pos Encoding] → Decoder (×6) → Linear → Softmax → Output (HI)
```

| Hyperparameter | Value |
|----------------|-------|
| d_model | 512 |
| Attention Heads | 8 |
| Encoder/Decoder Layers | 6 |
| Feed-Forward dim | 2048 |
| Dropout | 0.1 |
| Max Sequence Length | 150 |
| Dataset | IITB EN-HI (80k pairs) |
| Optimizer | Adam (lr=1e-4) |
| Loss | CrossEntropy + Label Smoothing (0.1) |

---

## 📦 Dependencies

- Python 3.8+
- PyTorch
- HuggingFace `datasets` & `tokenizers`
- Streamlit
- tqdm
