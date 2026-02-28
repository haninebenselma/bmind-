"""
train.py - BridgeMind v4
NLP model training using a real public mental health dataset.

PRIMARY DATASET:
  "Sentiment Analysis for Mental Health" — Kaggle (suchintikasarkar)
  URL: https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health
  ~27,000 Reddit/social media posts labeled across 7 mental health categories.

LABEL MAPPING (7 original → 3 BridgeMind classes):
  Normal, Anxiety              → stable
  Depression, Stress, Bipolar  → watch
  Personality disorder, Suicidal → distress

If the Kaggle dataset is not found locally, the script automatically falls back
to the built-in hand-crafted dataset so the app always works.
"""

import os, re, json, pickle, random, sys
from pathlib import Path
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

Path("models").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

print("=" * 60)
print("  BridgeMind v4 — NLP Model Training")
print("=" * 60)

# ── Label mapping: 7 Kaggle classes → 3 BridgeMind classes ────────────────────
LABEL_MAP = {
    # stable — person is managing, not in acute difficulty
    "Normal":   "stable",
    "Anxiety":  "stable",   # mild anxiety mapped to stable/watch boundary

    # watch — struggling, needs monitoring
    "Depression": "watch",
    "Stress":     "watch",
    "Bipolar":    "watch",

    # distress — significant suffering, needs attention
    "Personality disorder": "distress",
    "Suicidal":             "distress",
}

# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)       # remove URLs
    text = re.sub(r"<[^>]+>", " ", text)               # remove HTML tags
    text = re.sub(r"[^a-z\s'àâéèêëîïôùûüç]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Try to load the Kaggle dataset
# ══════════════════════════════════════════════════════════════════════════════
texts, labels = [], []

kaggle_paths = [
    "data/Combined Data.csv",
    "data/combined_data.csv",
    "data/mental_health.csv",
    "data/data.csv",
    "Combined Data.csv",
]

kaggle_found = False
for path in kaggle_paths:
    if Path(path).exists():
        print(f"\n  Found dataset: {path}")
        try:
            df = pd.read_csv(path)
            print(f"  Columns: {list(df.columns)}")

            # Auto-detect text and label columns
            text_col  = None
            label_col = None

            for col in df.columns:
                cl = col.lower().strip()
                if cl in ("statement", "text", "post", "content", "message"):
                    text_col = col
                if cl in ("status", "label", "class", "category", "mental_health"):
                    label_col = col

            if text_col is None:
                text_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
            if label_col is None:
                label_col = df.columns[-1]

            print(f"  Text column : '{text_col}'")
            print(f"  Label column: '{label_col}'")

            # Drop missing
            df = df[[text_col, label_col]].dropna()
            df.columns = ["text", "label"]

            # Show original label distribution
            print(f"\n  Original label distribution:")
            for k, v in df["label"].value_counts().items():
                print(f"    {str(k):<30} {v}")

            # Map labels
            df["mapped"] = df["label"].map(LABEL_MAP)
            unmapped = df["mapped"].isna().sum()
            if unmapped > 0:
                unique_labels = df[df["mapped"].isna()]["label"].unique()
                print(f"\n  Unmapped labels ({unmapped} rows): {unique_labels}")
                # Try case-insensitive mapping
                lower_map = {k.lower(): v for k, v in LABEL_MAP.items()}
                df["mapped"] = df.apply(
                    lambda r: r["mapped"] if pd.notna(r["mapped"])
                    else lower_map.get(str(r["label"]).lower().strip()),
                    axis=1
                )

            df = df.dropna(subset=["mapped"])
            print(f"\n  Mapped distribution:")
            for k, v in df["mapped"].value_counts().items():
                print(f"    {k:<12} {v}")

            # Balance classes (max 8000 per class to keep training fast)
            max_per_class = 8000
            balanced = []
            for cls in ["stable", "watch", "distress"]:
                subset = df[df["mapped"] == cls]
                if len(subset) > max_per_class:
                    subset = subset.sample(max_per_class, random_state=42)
                balanced.append(subset)
            df = pd.concat(balanced).sample(frac=1, random_state=42)

            texts  = df["text"].tolist()
            labels = df["mapped"].tolist()
            kaggle_found = True
            print(f"\n  Total after balancing: {len(texts)} examples")
            break

        except Exception as e:
            print(f"  Error reading {path}: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Fallback: built-in hand-crafted dataset
# ══════════════════════════════════════════════════════════════════════════════
BUILTIN_DATASET = [
    # STABLE
    ("I feel good today, had a nice walk outside", "stable"),
    ("Feeling productive and happy, connected with friends", "stable"),
    ("Great day overall, enjoyed some quiet time reading", "stable"),
    ("I am doing well, things are going smoothly at work", "stable"),
    ("Felt energetic today, went for a run and it helped a lot", "stable"),
    ("Had a lovely dinner with family, feeling grateful", "stable"),
    ("I feel calm and balanced today, no worries at all", "stable"),
    ("Good mood, finished my tasks and relaxed in the evening", "stable"),
    ("Feeling optimistic about the future, had a good sleep", "stable"),
    ("Today was peaceful, I enjoyed my hobbies and felt content", "stable"),
    ("Met a friend for coffee, felt really connected", "stable"),
    ("Feeling motivated, started a new project I love", "stable"),
    ("Had a productive morning, energy levels are good", "stable"),
    ("Feeling cheerful and light today, no stress at all", "stable"),
    ("Enjoyed a relaxing evening, feeling at peace", "stable"),
    ("Today was good, spent time in nature and felt refreshed", "stable"),
    ("I laughed a lot today, feeling joyful and present", "stable"),
    ("Feeling stable and positive, had a nice conversation", "stable"),
    ("Good energy today, things feel manageable", "stable"),
    ("Feeling connected and supported, good day overall", "stable"),
    ("Je me sens bien aujourd hui, productif et calme", "stable"),
    ("Bonne journee, j ai passe du temps avec des amis", "stable"),
    ("Tout va bien, je suis detendu et content", "stable"),
    ("Feeling rested and clear headed this morning", "stable"),
    ("Had a wonderful walk in the park, feeling refreshed", "stable"),
    ("Things are going well, I feel supported and grounded", "stable"),
    ("Positive day, accomplished what I set out to do", "stable"),
    ("Feeling light and happy, no particular worries today", "stable"),
    ("Had a good night sleep, woke up feeling great", "stable"),
    ("Feeling thankful, small things made me smile today", "stable"),
    ("I woke up feeling rested, had a calm morning routine", "stable"),
    ("Reconnected with an old friend, heart feels full", "stable"),
    ("Completed a creative project, feeling proud and satisfied", "stable"),
    ("Took a long bath and meditated, really at peace today", "stable"),
    ("The weather was beautiful and I went for a long bike ride", "stable"),
    # WATCH
    ("Feeling a bit tired and not very motivated today", "watch"),
    ("Had some stress at work, feeling slightly overwhelmed", "watch"),
    ("Not the best day, feeling a little down but okay", "watch"),
    ("I feel a bit disconnected from people around me lately", "watch"),
    ("Struggled to focus today, feeling somewhat anxious", "watch"),
    ("Feeling low energy, did not sleep well last night", "watch"),
    ("A bit worried about some things, hard to relax", "watch"),
    ("Feeling somewhat isolated, missing social contact", "watch"),
    ("Today was tough, felt some sadness but managing", "watch"),
    ("Not feeling great, a bit stressed and tired", "watch"),
    ("Feeling flat and unmotivated, hard to get things done", "watch"),
    ("Some anxiety crept in today, feeling a bit on edge", "watch"),
    ("Felt lonely this afternoon, wished I had more contact", "watch"),
    ("Struggling a bit with negative thoughts today", "watch"),
    ("Low mood today, not sure why, just feeling off", "watch"),
    ("Feeling restless and a bit overwhelmed by everything", "watch"),
    ("Hard to concentrate, feeling scattered and stressed", "watch"),
    ("Feeling somewhat withdrawn, not much energy to socialize", "watch"),
    ("Had moments of sadness today, feeling fragile", "watch"),
    ("Feeling a bit lost and unsure, some worry today", "watch"),
    ("Je suis un peu fatigue et stresse ces derniers temps", "watch"),
    ("Pas une tres bonne journee, je me sens un peu seul", "watch"),
    ("Feeling undervalued and slightly burnt out at work", "watch"),
    ("Today felt heavy, not sure if I am okay", "watch"),
    ("Feeling disconnected and somewhat sad, no energy", "watch"),
    ("Struggled to get through the day, feeling drained", "watch"),
    ("Some dark thoughts today but pushed through them", "watch"),
    ("Feeling like I am falling behind, some anxiety present", "watch"),
    ("Not great today, feeling more isolated than usual", "watch"),
    ("Low mood persisting for a few days now, a bit worried", "watch"),
    ("Cried a little today for no clear reason, feeling sensitive", "watch"),
    ("Social anxiety hit me today, avoided going out", "watch"),
    ("Feel like I need more rest but cannot stop the noise in my head", "watch"),
    ("Missed a deadline and feel guilty, hard to shake it off", "watch"),
    ("Not motivated to cook or eat properly today, just tired", "watch"),
    # DISTRESS
    ("I feel completely hopeless and empty inside", "distress"),
    ("Can not get out of bed, everything feels meaningless", "distress"),
    ("I have been crying all day and I don't know why", "distress"),
    ("Feeling like a burden to everyone around me", "distress"),
    ("I can not cope anymore, everything is falling apart", "distress"),
    ("Thinking that no one would miss me if I disappeared", "distress"),
    ("I feel utterly alone and trapped with no way out", "distress"),
    ("Nothing brings me joy anymore, I feel completely numb", "distress"),
    ("I have lost all interest in life and the things I loved", "distress"),
    ("The pain feels unbearable and I see no future ahead", "distress"),
    ("I feel so isolated and invisible, no one understands me", "distress"),
    ("Cannot stop the dark thoughts, feeling desperate", "distress"),
    ("I am exhausted from pretending I am okay every day", "distress"),
    ("Feeling completely broken and like there is no hope left", "distress"),
    ("I can not see the point of anything anymore", "distress"),
    ("Everything feels overwhelming and I want to give up", "distress"),
    ("I feel like I am disappearing and no one notices", "distress"),
    ("The sadness is crushing me, I can barely function", "distress"),
    ("I feel worthless and like a failure in everything", "distress"),
    ("I have been having thoughts of not wanting to be here", "distress"),
    ("Je me sens completement perdu et sans espoir", "distress"),
    ("Je n arrive plus a me lever, tout me semble inutile", "distress"),
    ("I feel like I am drowning and no one is helping me", "distress"),
    ("Feeling terrified and completely out of control inside", "distress"),
    ("I have stopped eating and caring about myself entirely", "distress"),
    ("I feel numb and detached from reality most of the time", "distress"),
    ("The emptiness inside me is getting worse every day", "distress"),
    ("I feel like I am at my breaking point and cannot hold on", "distress"),
    ("I have withdrawn from everyone and stopped communicating", "distress"),
    ("Feeling like the world would be better without me in it", "distress"),
    ("I cannot remember the last time I felt anything good", "distress"),
    ("Every morning I wake up and wish I had not", "distress"),
    ("I have given up trying to feel better, nothing works", "distress"),
    ("Everything I do feels pointless and I have no reason to continue", "distress"),
    ("I am completely hollow inside, no emotion left at all", "distress"),
]

if not kaggle_found:
    print("\n  Kaggle dataset not found — using built-in dataset.")
    print("  To use the real dataset, download it from Kaggle:")
    print("  https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health")
    print("  and place 'Combined Data.csv' in the data/ folder.\n")

    # Augment with prefixes
    PREFIXES = {
        "stable":   ["Today ", "Honestly, ", "Overall, ", "Right now, "],
        "watch":    ["Lately ", "I think ", "Not sure but ", "These days "],
        "distress": ["I feel like ", "Every day ", "Deeply ", "I just "],
    }
    random.seed(42)
    augmented = []
    for text, label in BUILTIN_DATASET:
        augmented.append((text, label))
        for prefix in PREFIXES[label]:
            augmented.append((prefix + text[0].lower() + text[1:], label))
    random.shuffle(augmented)
    texts  = [t for t, l in augmented]
    labels = [l for t, l in augmented]

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Always augment with built-in data (boosts minority class quality)
# ══════════════════════════════════════════════════════════════════════════════
if kaggle_found:
    print("\n  Adding built-in hand-crafted examples for quality boost...")
    PREFIXES = {
        "stable":   ["Today ", "Honestly, ", "Overall, ", "Right now, "],
        "watch":    ["Lately ", "I think ", "Not sure but ", "These days "],
        "distress": ["I feel like ", "Every day ", "Deeply ", "I just "],
    }
    random.seed(42)
    for text, label in BUILTIN_DATASET:
        texts.append(text)
        labels.append(label)
        for prefix in PREFIXES[label]:
            texts.append(prefix + text[0].lower() + text[1:])
            labels.append(label)
    print(f"  Total after adding built-in: {len(texts)} examples")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Clean and train
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n  Final dataset: {len(texts)} examples")
print("  Class distribution:")
for k, v in Counter(labels).items():
    print(f"    {k:<12} {v}")

texts_clean = [clean(t) for t in texts]

# Remove empty texts
pairs = [(t, l) for t, l in zip(texts_clean, labels) if t.strip()]
texts_clean = [p[0] for p in pairs]
labels      = [p[1] for p in pairs]

X_train, X_test, y_train, y_test = train_test_split(
    texts_clean, labels,
    test_size=0.20, random_state=42, stratify=labels
)

print(f"\n  Train: {len(X_train)} | Test: {len(X_test)}")

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
        min_df=2,
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        C=1.5,
        random_state=42,
        class_weight="balanced",
        solver="lbfgs",
    )),
])

print("\n  Training...")
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
cv     = cross_val_score(pipeline, texts_clean, labels, cv=5, scoring="accuracy")

print(f"\n  Test accuracy : {acc*100:.1f}%")
print(f"  CV 5-fold     : {cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%")
print(f"\n{classification_report(y_test, y_pred)}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Save model + metadata
# ══════════════════════════════════════════════════════════════════════════════
with open("models/nlp_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

info = {
    "accuracy":      round(acc, 4),
    "cv_mean":       round(float(cv.mean()), 4),
    "cv_std":        round(float(cv.std()), 4),
    "labels":        ["stable", "watch", "distress"],
    "n_train":       len(X_train),
    "n_test":        len(X_test),
    "dataset":       "Kaggle: suchintikasarkar/sentiment-analysis-for-mental-health" if kaggle_found else "Built-in hand-crafted dataset",
    "kaggle_used":   kaggle_found,
    "label_mapping": LABEL_MAP,
}
with open("models/model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print(f"\n  Model saved  → models/nlp_model.pkl")
print(f"  Info saved   → models/model_info.json")
print(f"  Dataset used : {'Kaggle real dataset' if kaggle_found else 'Built-in fallback'}")
print(f"  Target ≥ 85% : {'PASSED' if acc >= 0.85 else 'check class balance'}")
print("\n" + "=" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Instructions if Kaggle dataset missing
# ══════════════════════════════════════════════════════════════════════════════
if not kaggle_found:
    print("""
  HOW TO USE THE REAL KAGGLE DATASET:
  ─────────────────────────────────────────────────────────
  1. Go to: https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health
  2. Click "Download" (requires free Kaggle account)
  3. Extract and place "Combined Data.csv" in the data/ folder
  4. Run: python train.py

  OR use the Kaggle CLI:
    pip install kaggle
    # Place your kaggle.json API key in ~/.kaggle/
    kaggle datasets download -d suchintikasarkar/sentiment-analysis-for-mental-health
    unzip sentiment-analysis-for-mental-health.zip -d data/
    python train.py
  ─────────────────────────────────────────────────────────
""")