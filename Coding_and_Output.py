import os
import random

import numpy as np
import pandas as pd

import urllib.request
import urllib.error

import re
import nltk
import emoji

nltk.download("punkt_tab")
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit

import joblib

import gc
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from transformers.utils import logging
from sklearn.metrics import accuracy_score, f1_score

logging.set_verbosity_error()

SEED = 2501243

random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = f"./data/66/"
MODEL_DIR = f"./model/{SEED}/"

os.makedirs(MODEL_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VALID_PATH = os.path.join(DATA_DIR, "valid.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
BEST_LR_MODEL_PATH = os.path.join(MODEL_DIR, "best_lr_pipeline.joblib")

LR_MODEL_URL = "https://drive.google.com/uc?export=download&id=1YagHEJO9ox_wCUZTy10RkGCQGKLLeg5S"

# Load datasets

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
valid_df = pd.read_csv(VALID_PATH)

def ensure_local_lr_model(local_path, model_url):
    if os.path.exists(local_path):
        print(f"Existing LR model found locally: {local_path}")
        return True

    if model_url and model_url.startswith("http"):
        try:
            print(f"Downloading LR model from: {model_url}")
            urllib.request.urlretrieve(model_url, local_path)
            print(f"Downloaded LR model to: {local_path}")
            return True
        except (urllib.error.URLError, ValueError, OSError) as e:
            print(f"Model download failed: {e}")

    return False

# Basic EDA

print("\n" + "="* 40 + "\nTask 2: Basic EDA\n" + "=" * 40)

for df, name in zip([train_df, test_df, valid_df], ['Train', 'Test', 'Validation']):
    print("-" * 40)
    print(f'Name: {name}')
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns}")
    print(f"Missing values:\n{df.isnull().sum()}\n")
    print(df.head(1))

# Preprocessing setup

stop_words = set(stopwords.words("english"))
negation_words = {"not", "no", "never", "nor", "without"}
stop_words = stop_words - negation_words
lemmatizer = WordNetLemmatizer()

def expand_contractions(text):
    text = str(text)

    contractions = {
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "won't": "will not",
        "wouldn't": "would not",
        "can't": "can not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "n't": " not"
    }

    text_lower = text.lower()
    for k, v in contractions.items():
        text_lower = text_lower.replace(k, v)

    return text_lower

def remove_urls(text):
    url_pattern = re.compile(r"https?://\S+|www\.\S+")
    return url_pattern.sub(r"", text)

def remove_html_tags(text):
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return text

def convert_emojis_to_words(text):
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text_sentiment(text):
    text = str(text)
    text = expand_contractions(text)
    text = remove_urls(text)
    text = remove_html_tags(text)
    text = convert_emojis_to_words(text)

    tokens = word_tokenize(text)
    #tokens = [lemmatizer.lemmatize(token).lower() for token in tokens] --- IGNORE --- Worst performance with lemmatization
    tokens = [token for token in tokens if token.isalnum()]
    tokens = [token for token in tokens if token not in stop_words]

    return " ".join(tokens)


# Data Preprocessing

print("\n" + "="* 40 + "\nTask 2: Data Preprocessing\n" + "=" * 40)

train_df["text_clean"] = train_df["text"].fillna("").apply(preprocess_text_sentiment)
valid_df["text_clean"] = valid_df["text"].fillna("").apply(preprocess_text_sentiment)
test_df["text_clean"]  = test_df["text"].fillna("").apply(preprocess_text_sentiment)

print("Sample of cleaned text:")
train_df[["text", "text_clean"]].head()

print("\n" + "="* 40 + "\nData Splitting\n" + "=" * 40)

X_train_text = train_df["text_clean"]
y_train = train_df["sentiment"]

X_valid_text = valid_df["text_clean"]
y_valid = valid_df["sentiment"]

print("Train size:", len(X_train_text))
print("Valid size:", len(X_valid_text))
print("Labels:", sorted(y_train.unique()))

# Data Vectorization

print("\n" + "="* 40 + "\nTask 2: Data Vectorization\n" + "=" * 40)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000
)

X_train = vectorizer.fit_transform(X_train_text)
X_valid = vectorizer.transform(X_valid_text)

print("X_train shape:", X_train.shape)
print("X_valid shape:", X_valid.shape)

# Model Training / Loading with Grid Search

print("\n" + "="* 40 + "\nTask 2: Logistic Regression Training with Grid Search\n" + "=" * 40)

best_lr_pipeline = None

if ensure_local_lr_model(BEST_LR_MODEL_PATH, LR_MODEL_URL):
    best_lr_pipeline = joblib.load(BEST_LR_MODEL_PATH)
    print("Loaded LR model from local storage or download.")
else:
    combined_df = pd.concat([train_df, valid_df], ignore_index=True)

    X_combined = combined_df["text_clean"]
    y_combined = combined_df["sentiment"]

    test_fold = [-1] * len(train_df) + [0] * len(valid_df)
    ps = PredefinedSplit(test_fold=test_fold)

    lr_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(
            max_iter=2000,
            random_state=SEED
        ))
    ])

    param_grid = {
        "tfidf__ngram_range": [(1,1), (1,2)],
        "tfidf__max_features": [5000, 10000, 15000],
        "tfidf__min_df": [1, 2, 5],
        "clf__C": [0.1, 1.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"]
    }

    grid = GridSearchCV(
        estimator=lr_pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=ps,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_combined, y_combined)

    print("Best Params:")
    print(grid.best_params_)

    print("\nBest Validation Macro F1:")
    print(grid.best_score_)

    best_lr_pipeline = grid.best_estimator_
    joblib.dump(best_lr_pipeline, BEST_LR_MODEL_PATH)
    print(f"Best LR model saved to: {BEST_LR_MODEL_PATH}")

# Best Model Evaluation

print("\n" + "="* 40 + "\nTask 2: Best Model Evaluation\n" + "=" * 40)

valid_preds = best_lr_pipeline.predict(valid_df["text_clean"])

print("Validation Accuracy:", accuracy_score(valid_df["sentiment"], valid_preds))
print("Validation Macro F1:", f1_score(valid_df["sentiment"], valid_preds, average="macro"))
print(classification_report(valid_df["sentiment"], valid_preds))

labels_sorted = sorted(y_train.unique())
print("Confusion Matrix:")
cm = confusion_matrix(valid_df["sentiment"], valid_preds)
cm_df = pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted)
print(cm_df)

# LLM Predictions

print("\n" + "="* 40 + "\nTask 2: LLM Predictions\n" + "=" * 40)

MODEL_CANDIDATES = ["Qwen/Qwen2.5-0.5B-Instruct",
                    "alibaba-pai/DistilQwen2.5-0.5B-Instruct",
                    "HuggingFaceTB/SmolLM2-1.7B-Instruct"]

PROMPTS = {
    "Prompt_1": """Classify the sentiment of the following review as either negative or positive.
Think step by step about whether the review expresses satisfaction or dissatisfaction, but do not show your reasoning.
Return only one word: negative or positive.

Review: {text}
Answer:""",

    "Prompt_2": """Example 1:
Review: This product broke after one day and I want a refund.
Answer: negative

Example 2:
Review: Works perfectly and I would buy it again.
Answer: positive

Example 3:
Review: Terrible quality and very disappointing overall.
Answer: negative

Example 4:
Review: Excellent value for money and arrived exactly as described.
Answer: positive

Now classify the sentiment of the following review.
Return only one word: negative or positive.

Review: {text}
Answer:""",

    "Prompt_3": """You are an expert sentiment analysis system for product reviews.
Your job is to classify each review as either negative or positive.
Do not explain your answer.
Return only one word from this set: negative, positive.

Review: {text}
Label:""",

    "Prompt_4": """Classify the sentiment of the following review as negative or positive.
Return only one word: negative or positive.

Important:
Return only one word: negative or positive.
Do not explain.
Do not write anything except the label.

Review: {text}
Answer:
Classify the sentiment of the following review as negative or positive.
Return only one word: negative or positive.

Important:
Return only one word: negative or positive.
Do not explain.
Do not write anything except the label.

Review: {text}
Answer:
""",

    "Prompt_5": """Definitions:
negative = the review expresses dissatisfaction, complaint, criticism, disappointment, frustration, or a bad experience.
positive = the review expresses satisfaction, approval, praise, happiness, recommendation, or a good experience.

Task:
Read the review carefully and decide which definition matches best.
Return only one word: negative or positive.

Review: {text}
Answer:"""
}

# Normalize output

def normalize_llm_label(raw_text):
    if raw_text is None:
        return "positive"

    text = str(raw_text).strip().lower()
    text = text.replace("\n", " ").strip()

    if text == "negative":
        return "negative"
    if text == "positive":
        return "positive"

    if re.search(r"\bnegative\b", text):
        return "negative"
    if re.search(r"\bpositive\b", text):
        return "positive"

    return "positive"


def load_generator(model_name):
    print(f"\nLoading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer
    )

    print(f"Model '{model_name}' loaded successfully.")
    return tokenizer, model, generator


def unload_model(tokenizer, model, generator):
    del tokenizer
    del model
    del generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_with_prompt(generator, text, prompt_template, max_new_tokens=8):
    prompt = prompt_template.format(text=str(text))

    output = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False
    )[0]["generated_text"]

    pred = normalize_llm_label(output)
    return pred, output


val_subset = valid_df.sample(min(100, len(valid_df)), random_state=SEED).copy()

# Model Evaluation

print("\n" + "="* 40 + "\nTask 2: LLM Evaluation\n" + "=" * 40)

all_llm_results = []

for model_name in MODEL_CANDIDATES:
    tokenizer, model, generator = load_generator(model_name)

    try:
        for prompt_name, prompt_template in PROMPTS.items():
            preds = []

            print(f"Running {model_name} | {prompt_name}...")

            for text in val_subset["text"]:
                pred, _ = predict_with_prompt(generator, text, prompt_template)
                preds.append(pred)

            acc = accuracy_score(val_subset["sentiment"], preds)
            macro_f1 = f1_score(val_subset["sentiment"], preds, average="macro")

            all_llm_results.append({
                "model_name": model_name,
                "prompt": prompt_name,
                "accuracy": acc,
                "macro_f1": macro_f1
            })

            print("Accuracy :", round(acc, 4))
            print("Macro F1 :", round(macro_f1, 4))

    except Exception as e:
        print(f"Error while evaluating {model_name}: {e}")

    finally:
        unload_model(tokenizer, model, generator)

# Results dataframe

llm_results_df = pd.DataFrame(all_llm_results).sort_values(
    ["macro_f1", "accuracy"],
    ascending=False
).reset_index(drop=True)

print("\nAll model/prompt results:")
print(llm_results_df)

#Best model selection

print("\n" + "="* 40 + "\nTask 2: LLM Best Model Selection\n" + "=" * 40)

BEST_LLM = llm_results_df.iloc[0]["model_name"]
BEST_PROMPT = llm_results_df.iloc[0]["prompt"]

print(f"\nBEST_LLM: {BEST_LLM}")
print(f"BEST_PROMPT: {BEST_PROMPT}")


best_tokenizer, best_model, best_generator = load_generator(BEST_LLM)
best_prompt_template = PROMPTS[BEST_PROMPT]

# Final Test Predictions
print("\n" + "="* 40 + "\nTask 3: Test Prediction LR and LLM all prompts\n" + "=" * 40)

# LR predictions
test_df["out_label_LR"] = best_lr_pipeline.predict(test_df["text_clean"])

# All prompt predictions using BEST_LLM
for prompt_name, prompt_template in PROMPTS.items():
    col_name = f"out_label_{prompt_name}"
    preds = []

    print(f"Generating test predictions with {BEST_LLM} | {prompt_name}")

    for text in test_df["text"]:
        pred, _ = predict_with_prompt(best_generator, text, prompt_template)
        preds.append(pred)

    test_df[col_name] = preds

# Save test predictions
print("\n" + "="* 40 + "\nTask 3: Save Test Predictions\n" + "=" * 40)

output_path = TEST_PATH
test_df.to_csv(output_path, index=False)

print(f"Saved test predictions to: {output_path}")

# Comparing outputs of LR and LLM

print("\n" + "="* 40 + "\nTask 3: Comparing Outputs of LR and LLM\n" + "=" * 40)

from sklearn.metrics import classification_report, confusion_matrix

# LR predictions
lr_valid_preds = best_lr_pipeline.predict(valid_df["text_clean"])
lr_valid_probs = best_lr_pipeline.predict_proba(valid_df["text_clean"]).max(axis=1)

# Best LLM predictions
best_llm_preds = []
for text in valid_df["text"]:
    pred, _ = predict_with_prompt(best_generator, text, best_prompt_template)
    best_llm_preds.append(pred)

comparison_summary = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "accuracy": accuracy_score(valid_df["sentiment"], lr_valid_preds),
        "macro_f1": f1_score(valid_df["sentiment"], lr_valid_preds, average="macro")
    },
    {
        "model": f"LLM ({BEST_LLM} | {BEST_PROMPT})",
        "accuracy": accuracy_score(valid_df["sentiment"], best_llm_preds),
        "macro_f1": f1_score(valid_df["sentiment"], best_llm_preds, average="macro")
    }
])


# Comparison Summary

print("\n" + "="* 40 + "\nTask 3: Comparison Summary\n" + "=" * 40)

print("Validation comparison summary:")
print(comparison_summary)

print("\nLR classification report:")
print(classification_report(valid_df["sentiment"], lr_valid_preds))

print("\nBest LLM classification report:")
print(classification_report(valid_df["sentiment"], best_llm_preds))

# Example of disagreement between LR and LLM

print("\n" + "=" * 40 + "\nTask 3: Example Analysis\n" + "=" * 40)

analysis_df = valid_df.copy()
analysis_df["lr_pred"] = lr_valid_preds
analysis_df["lr_confidence"] = lr_valid_probs
analysis_df["llm_pred"] = best_llm_preds

analysis_df["lr_correct"] = analysis_df["lr_pred"] == analysis_df["sentiment"]
analysis_df["llm_correct"] = analysis_df["llm_pred"] == analysis_df["sentiment"]

def explain_example(row):
    if row["lr_correct"] and row["llm_correct"]:
        if row["lr_confidence"] >= 0.90:
            return "Both models are correct. Logistic Regression is highly confident. This suggests the text contains strong sentiment words."
        return "Both models are correct, but Logistic Regression is less confident. This suggests the text may rely more on context."

    if row["lr_correct"] and not row["llm_correct"]:
        return "Logistic Regression is correct while the LLM is not. This suggests the text contains strong sentiment keywords that the LLM may have missed."

    if not row["lr_correct"] and row["llm_correct"]:
        return "The LLM is correct while Logistic Regression is not. This suggests the text contains context-dependent sentiment that the LLM understood better."

    if row["lr_confidence"] >= 0.90:
        return "Both models are wrong, but Logistic Regression is highly confident. This suggests misleading sentiment words or mixed sentiment."

    return "Both models are wrong and Logistic Regression is not confident. This suggests ambiguous sentiment with weak keyword signals."

analysis_df["comment"] = analysis_df.apply(explain_example, axis=1)

# Select diverse examples
both_correct = analysis_df[(analysis_df["lr_correct"]) & (analysis_df["llm_correct"])].head(5)
lr_only = analysis_df[(analysis_df["lr_correct"]) & (~analysis_df["llm_correct"])].head(5)
llm_only = analysis_df[(~analysis_df["lr_correct"]) & (analysis_df["llm_correct"])].head(5)
both_wrong = analysis_df[(~analysis_df["lr_correct"]) & (~analysis_df["llm_correct"])].head(5)

examples_df = pd.concat([both_correct, lr_only, llm_only, both_wrong], axis=0).drop_duplicates()

if len(examples_df) < 20:
    extra = analysis_df.sort_values("lr_confidence").head(20)
    examples_df = pd.concat([examples_df, extra], axis=0).drop_duplicates().head(20)

examples_df = examples_df[[
    "text",
    "text_clean",
    "sentiment",
    "lr_pred",
    "lr_confidence",
    "llm_pred",
    "lr_correct",
    "llm_correct",
    "comment"
]].reset_index(drop=True)

print("Selected examples for Task 3:")
print(examples_df)

print("\n" + "="* 40 + "\nTask 3: Performance Justification\n" + "=" * 40)

lr_acc = accuracy_score(valid_df["sentiment"], lr_valid_preds)
lr_f1 = f1_score(valid_df["sentiment"], lr_valid_preds, average="macro")

llm_acc = accuracy_score(valid_df["sentiment"], best_llm_preds)
llm_f1 = f1_score(valid_df["sentiment"], best_llm_preds, average="macro")

print("Practical justification:")
if lr_f1 > llm_f1:
    print(
        "Logistic Regression performs better overall on the validation set. "
        "This suggests that sentiment within the text is expressed through keywords repeated across reviews. "
        "TF-IDF and Logistic Regression can capture these patterns effectively. "
    )
elif llm_f1 > lr_f1:
    print(
        "The LLM performs better overall on the validation set. "
        "This suggests that sentiment within the text is expressed through contextual cues, phrasing or wording that the LLM can capture. "
    )
else:
    print(
        "Both models perform very similarly overall on the validation set. "
        "In practical terms, this suggests that the dataset may contain many reviews with sentiment patterns that are already fairly easy to separate. "
    )

print("\nTheoretical justification:")
print(
    "Logistic Regression with TF-IDF can effecivly capture sentiment in text when the sentiment is expressed through specific keywords or n-grams that are repeated across reviews. "
    "However, it struggles when sentiment is more context-dependent or when keywords are used for both positive and negative sentiment. "
)

print(
    "In contrast, LLMs demonstrate the capability of understanding more context-dependant sentiment. "
    "However, they depend heavily on promp engineering. "
)
