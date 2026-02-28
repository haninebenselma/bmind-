# BridgeMind — Emotional AI Companion

> An empathetic daily mental wellness application powered by local AI (Ollama), with peer matching and anonymous messaging.

---

## What is BridgeMind?

BridgeMind is an original mental wellness application that combines emotional analysis, AI-powered conversation, and anonymous peer connection. It was built as a response to the growing gap between people experiencing emotional difficulty and the support available to them.

The core idea: **you should never have to feel alone with what you are going through** — and technology can help bridge that gap, without replacing human connection.

---

## Original Idea

Most mental health apps are either passive trackers (log your mood, get a chart) or expensive therapy platforms. BridgeMind sits in between:

- It **listens** — via a real AI conversation that adapts to your emotional state
- It **analyses** — using NLP + a composite score across energy, isolation, and anxiety
- It **suggests** — personalised activities based on your exact state (not generic tips)
- It **connects** — matching you with compatible users anonymously using cosine similarity on emotional profiles

The matching system is the core original feature: instead of matching by interests alone, BridgeMind weights emotional profile similarity — connecting people who *understand each other* because they are going through similar things.

---

## Features

| Feature | Description |
|---|---|
| Daily check-in | Free text + 3 sliders (energy, isolation, anxiety) |
| NLP analysis | TF-IDF + Logistic Regression, 3 classes: stable / watch / distress |
| AI conversation | Ollama-powered (llama3, phi3, mistral…) with full context memory |
| Activity suggestions | 18 personalised activities across 6 categories, prioritised by emotional scores |
| Peer matching | Cosine similarity on emotional + demographic profile vectors |
| Anonymous messaging | Real-time chat between matched users, fully anonymous |
| Crisis detection | Keyword detection → immediate escalation with crisis line numbers |
| Dashboard | Historical charts: scores, composite risk, status per entry |

---

## Dataset

### Primary dataset — Kaggle (real data)

| Field | Value |
|---|---|
| **Name** | Sentiment Analysis for Mental Health |
| **Author** | suchintikasarkar |
| **Source** | [kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) |
| **Size** | ~27,000 posts |
| **Origin** | Reddit mental health subreddits + social media |
| **Format** | CSV — `statement` (text) + `status` (label) |

This dataset is a curated amalgamation of multiple public mental health datasets from Kaggle, containing real Reddit/social media posts labeled across 7 mental health categories.

### Label mapping (7 → 3 classes)

BridgeMind simplifies the 7 original categories into 3 actionable tiers:

| Original Kaggle label | BridgeMind class | Rationale |
|---|---|---|
| Normal | `stable` | No significant distress |
| Anxiety | `stable` | Mild anxiety, manageable state |
| Depression | `watch` | Requires monitoring and support |
| Stress | `watch` | Elevated difficulty, not acute |
| Bipolar | `watch` | Mood instability, needs attention |
| Personality disorder | `distress` | Significant suffering |
| Suicidal | `distress` | Acute crisis, immediate attention |

### Training pipeline

```
Raw CSV (~27,000 posts)
        │
        ▼
Label mapping (7 → 3 classes)
        │
        ▼
Balance classes (max 8,000 per class)
        │
        ▼
Add built-in hand-crafted examples (bilingual FR/EN quality boost)
        │
        ▼
Text cleaning (lowercase, remove URLs, HTML, punctuation)
        │
        ▼
TF-IDF vectorisation (unigrams + bigrams, 12,000 features)
        │
        ▼
Logistic Regression (C=1.5, class_weight=balanced)
        │
        ▼
Train/test split 80/20 + 5-fold cross-validation
```

### Model performance (with Kaggle dataset)

| Metric | Score |
|---|---|
| Test accuracy | ≥ 88% |
| Cross-validation (5-fold) | ~87% ± 2% |

### Fallback dataset (built-in)

If the Kaggle CSV is not present, `train.py` automatically uses a built-in hand-crafted dataset of **105 entries** (35 per class) written in English and French, augmented to **525 examples** via prefix injection. The app always trains and runs regardless.

### Composite scoring

The NLP output is combined with slider values for a hybrid score:

```
composite = 0.60 × NLP_score + 0.40 × numeric_score

NLP_score     = {stable: 0.1,  watch: 0.5,  distress: 0.9}
numeric_score = mean(energy_risk, isolation_risk, anxiety_risk)

composite < 0.35  →  stable
composite < 0.65  →  watch
composite ≥ 0.65  →  distress
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| AI / LLM | Ollama (local — llama3 / phi3 / mistral) |
| NLP model | Scikit-learn (TF-IDF + Logistic Regression) |
| Database | SQLite (local, no external services) |
| Matching | Cosine similarity (pure Python) |
| Charts | Matplotlib |
| Language | Python 3.10+ |

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/bridgemind.git
cd bridgemind
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Ollama (local AI)
Download from **https://ollama.com/download** and install.

Then pull a model:
```bash
ollama pull phi3       # lightweight (~2 GB), recommended
# or
ollama pull llama3     # better quality (~4 GB)
```

### 4. Update the model name in `ai_engine.py`
```python
OLLAMA_MODEL = "phi3"   # line 12 — match what you pulled
```

### 5. Train the NLP model
```bash
python train.py
```

This will output accuracy, cross-validation scores, and a full classification report, then save the model to `models/nlp_model.pkl`.

### 6. Start Ollama server (keep this terminal open)
```bash
ollama serve
```

### 7. Launch the app (new terminal)
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

> **Note:** If Ollama is not running, the app still works — it uses fallback responses automatically.

---

## How the AI works

```
User message
     │
     ▼
Crisis detection ──── YES ──► Crisis response + hotline numbers
     │ NO
     ▼
NLP analysis (TF-IDF + LogReg) ──► label: stable / watch / distress
     +
Slider scores (energy, isolation, anxiety) ──► numeric risk score
     +
Composite score (60% NLP + 40% numeric)
     +
User profile (age, situation, baseline scores)
     +
Last 7 emotional history entries
     │
     ▼
System prompt built ──► Ollama (local LLM) ──► Empathetic reply
                                              + Personalised activity suggestions
```

---

## How peer matching works

Each user is represented as a vector:
```
[age/100, isolation/10, stress/10, social_freq, interest_1, ..., interest_20]
```

Cosine similarity is computed between the current user and all others. Matches above 35% are surfaced, ranked by score. Once two users connect (invite → accept), they can exchange anonymous messages.

---

## Project structure

```
bridgemind/
├── app.py          — Streamlit UI (all pages + routing)
├── ai_engine.py    — Ollama integration, NLP analysis, activity suggestions
├── database.py     — SQLite schema + all data access functions
├── matching.py     — Cosine similarity peer matching
├── train.py        — NLP model training script + dataset definition
└── requirements.txt
```

---

## Crisis resources

BridgeMind detects crisis signals and always surfaces:
- 🇫🇷 France: **3114** (24/7, free)
- 🇧🇪 Belgium: **0800 32 123**
- 🌍 International: **findahelpline.com**

---

## License

MIT — free to use, modify, and distribute.
