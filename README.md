# 📡 PostScan — Social Media Post Analyzer
#uvicorn api.main:app --reload --port 8000
### Fake News Detection + Virality Score · CPU-optimized · No BERT

---

## Architecture

```
Frontend (HTML/JS)
      ↓
FastAPI Backend  (api/main.py)
      ↓
┌────────────────────────────┐
│  Fake News Model (LSTM)    │  → Binary classification
│  Virality Calculator       │  → Rule-based heuristics
└────────────────────────────┘
      ↓
JSON Response → Frontend Display
```

---

## Quick Start

### 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### 2 — Download the dataset
Download **Fake.csv** and **True.csv** from:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Place them in `data/`:
```
project/data/Fake.csv
project/data/True.csv
```

### 3 — Train the model
```bash
cd project/
python model/train.py
```
This saves:
- `model/model.pt`   — trained LSTM weights
- `model/vocab.pkl`  — vocabulary mapping

Training takes ~5–10 min on a laptop CPU (5 epochs, ~44 k samples).

### 4 — Start the API
```bash
uvicorn api.main:app --reload --port 8000
```

### 5 — Open the app
Visit: http://localhost:8000

---

## Model Design

### 🔴 Fake News LSTM
| Layer      | Config                          |
|------------|---------------------------------|
| Embedding  | vocab=10 000, dim=128, pad_idx=0 |
| LSTM       | hidden=128, layers=1            |
| Dropout    | 0.3                             |
| Linear     | 128 → 1                         |
| Sigmoid    | → probability [0, 1]            |

- **Loss**: Binary Cross Entropy  
- **Optimizer**: Adam (lr=1e-3)  
- **Epochs**: 5  
- **Device**: CPU  

### 🔵 Virality Calculator (rule-based)
```python
score = (
    min(len(text)/280, 1.0) * 0.40  +  # length
    text.count("!")   * 0.05         +  # exclamation
    num_ALL_CAPS_words * 0.03        +  # shouting
    text.count("#")   * 0.04         +  # hashtags
    text.count("?")   * 0.02         +  # questions
    len(re.findall(r"\d+%", text)) * 0.03   # statistics
)
score = min(score, 1.0)
```
| Score     | Category |
|-----------|----------|
| 0.0 – 0.3 | Low      |
| 0.3 – 0.7 | Medium   |
| 0.7 – 1.0 | High     |

---

## API Reference

### `POST /analyze`
```json
// Request
{ "text": "Breaking news example!" }

// Response
{
  "fake_news": { "label": "Fake", "confidence": 0.91 },
  "virality":  { "score": 0.76,  "category": "High" },
  "warning":   "⚠️ This post is likely FAKE and highly viral — handle with caution!"
}
```

### `GET /health`
```json
{ "status": "ok" }
```

---

## Project Structure

```
project/
├── data/
│   ├── Fake.csv          ← download from Kaggle
│   └── True.csv          ← download from Kaggle
├── model/
│   ├── lstm_model.py     ← LSTM architecture
│   ├── train.py          ← training pipeline
│   ├── inference.py      ← prediction helper
│   ├── model.pt          ← saved weights  (after training)
│   └── vocab.pkl         ← vocabulary     (after training)
├── api/
│   └── main.py           ← FastAPI app
├── utils/
│   ├── preprocess.py     ← tokenize / encode / vocab
│   └── virality.py       ← rule-based virality score
├── frontend/
│   └── index.html        ← single-file UI
└── requirements.txt
```
