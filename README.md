# Super AI Season 6 — Word Segmentation (NLP Track) ✂️

ระบบตัดคำภาษาไทยระดับ character ด้วย **CharBiLSTM + Viterbi Decoding**  
ฝึกบน LST20 Corpus และ predict บน hackathon test set

---

## 🧠 Pipeline Overview

```
ข้อความภาษาไทย
  ↓
Character-level Tokenization
  ↓
B/I/E Label Encoding (Begin / Inside / End of word)
  ↓
CharBiLSTM Sequence Tagger (2 layers, hidden=256)
  ↓
Constrained Viterbi Decoding
  ↓
submission.csv
```

---

## 🔑 เทคนิคสำคัญ

| เทคนิค | รายละเอียด |
|---|---|
| **CharBiLSTM** | Bidirectional LSTM ระดับ character |
| **B/I/E Labels** | แทนคำด้วย Begin / Inside / End |
| **Viterbi Decoding** | Constrained decoding ป้องกัน label ที่เป็นไปไม่ได้ |
| **Type Embedding** | Embedding ประเภทตัวอักษร (ไทย/อังกฤษ/เลข) |
| **LST20 Corpus** | Dataset มาตรฐานสำหรับ Thai NLP |
| **Early Stopping** | patience=2 ป้องกัน overfit |

---

## ⚙️ Config หลัก

```python
CHAR_EMB_DIM = 128
TYPE_EMB_DIM = 16
HIDDEN_DIM   = 256
NUM_LAYERS   = 2
EPOCHS       = 6
PATIENCE     = 2
LR           = 2e-3
BATCH_SIZE   = 1024
```

---

## 📁 โครงสร้างไฟล์

```
WordSegmentation/
├── notebooks/
│   └── word_segmentation_600372.ipynb   # main script
├── data/
│   └── (วางไฟล์ dataset ที่นี่)
│       └── LST20_Corpus/
│           ├── train/
│           ├── eval/
│           └── test/
├── src/
├── requirements.txt
└── .gitignore
```

---

## 🚀 วิธีรัน

> แนะนำรันบน Google Colab GPU

```bash
pip install -r requirements.txt
```

1. วาง dataset ใน Google Drive → `MyDrive/Word_Segmentation/Dataset/`
2. Mount Drive แล้วรัน Cell 1 → 2
3. ผลลัพธ์จะอยู่ใน `outputs/submission.csv`

---

## 📊 Metric

- **F1-score (macro)** วัดที่ระดับ character label (B/I/E)

---

## 🛠️ Libraries

`torch` · `numpy` · `pandas` · `scikit-learn` · `tqdm`

---

*Super AI Engineer Season 6 — Word Segmentation (NLP Track)*
