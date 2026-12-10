# CE807 Text Classification Assignment
# Student ID: 2501385
# Muhammed Baris Govercin
#
# Usage:
#   pip install transformers torch scikit-learn nltk pandas numpy accelerate
#   python code.py
#
# Data must be at: ./data/67/train.csv, valid.csv, test.csv
# Models saved to: ./model/2501385/

# Fix: remove current directory from sys.path so that code.py
# does not shadow Python built-in code module.
import sys, os as _os
_this_dir = _os.path.dirname(_os.path.abspath(__file__))
for _p in [_this_dir, '', '.']:
    if _p in sys.path:
        sys.path.remove(_p)

import numpy as np
import pandas as pd
import os
import pickle
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ─── Configuration ────────────────────────────────────────────────

student_id = 2501385

np.random.seed(student_id)
torch.manual_seed(student_id)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(student_id)

DATA_PATH      = './data/67'
train_file     = os.path.join(DATA_PATH, 'train.csv')
val_file       = os.path.join(DATA_PATH, 'valid.csv')
test_file      = os.path.join(DATA_PATH, 'test.csv')

MODEL_PATH      = f'./model/{student_id}'
MODEL_DIS_DIR   = os.path.join(MODEL_PATH, 'model_dis')
MODEL_UNSUP_DIR = os.path.join(MODEL_PATH, 'model_unsup')
os.makedirs(MODEL_DIS_DIR,   exist_ok=True)
os.makedirs(MODEL_UNSUP_DIR, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Student ID: {student_id}')
print(f'Device: {device}')
print(f'CUDA available: {torch.cuda.is_available()}')

# ─── Utility Functions ────────────────────────────────────────────

def read_data(file_name):
    df = pd.read_csv(file_name)
    print(f'{file_name} has {len(df)} data points')
    return df


def print_metrics(y_true, y_pred, dataset_name='Dataset'):
    print(f"\n{'='*60}")
    print(f'Performance Metrics - {dataset_name}')
    print(f"{'='*60}")
    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    print(f'Accuracy:  {acc:.4f}')
    print(f'Macro F1:  {macro_f1:.4f}')
    print('\nClassification Report:')
    print(classification_report(y_true, y_pred))
    print('Confusion Matrix:')
    print(confusion_matrix(y_true, y_pred))
    return {'accuracy': acc, 'macro_f1': macro_f1}

# ─── Preprocessing ────────────────────────────────────────────────

stop_words  = set(stopwords.words('english'))
stemmer     = PorterStemmer()
lemmatizer  = WordNetLemmatizer()


def preprocess_text(text, lowercase=True, remove_html=True, remove_punct=True,
                    remove_stopwords=False, use_stemming=False, use_lemmatization=False):
    if not isinstance(text, str):
        return ''
    if remove_html:
        text = re.sub(r'<[^>]+>', ' ', text)
    if lowercase:
        text = text.lower()
    if remove_punct:
        text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if remove_stopwords or use_stemming or use_lemmatization:
        words = text.split()
        if remove_stopwords:
            words = [w for w in words if w not in stop_words]
        if use_stemming:
            words = [stemmer.stem(w) for w in words]
        if use_lemmatization:
            words = [lemmatizer.lemmatize(w) for w in words]
        text = ' '.join(words)
    return text


preprocessing_configs = {
    'raw':           {'lowercase': False, 'remove_html': False, 'remove_punct': False},
    'basic':         {'lowercase': True,  'remove_html': True,  'remove_punct': True},
    'stopwords':     {'lowercase': True,  'remove_html': True,  'remove_punct': True,  'remove_stopwords': True},
    'stemming':      {'lowercase': True,  'remove_html': True,  'remove_punct': True,  'remove_stopwords': True, 'use_stemming': True},
    'lemmatization': {'lowercase': True,  'remove_html': True,  'remove_punct': True,  'remove_stopwords': True, 'use_lemmatization': True},
}

# ─── LR Experiment Grid ───────────────────────────────────────────

def run_lr_experiment(train_df, val_df, preprocess_config, vectorizer_type='tfidf',
                      ngram_range=(1, 1), max_features=50000, C=1.0):
    train_texts = train_df['text'].apply(lambda x: preprocess_text(x, **preprocess_config))
    val_texts   = val_df['text'].apply(  lambda x: preprocess_text(x, **preprocess_config))

    if vectorizer_type == 'count':
        vectorizer = CountVectorizer(ngram_range=ngram_range, max_features=max_features)
    else:
        vectorizer = TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)

    X_train = vectorizer.fit_transform(train_texts)
    X_val   = vectorizer.transform(val_texts)
    y_train = train_df['sentiment'].values
    y_val   = val_df['sentiment'].values

    lr = LogisticRegression(C=C, max_iter=1000, random_state=student_id, solver='lbfgs')
    lr.fit(X_train, y_train)

    train_f1 = f1_score(y_train, lr.predict(X_train), average='macro')
    val_pred = lr.predict(X_val)
    val_f1   = f1_score(y_val, val_pred, average='macro')
    val_acc  = accuracy_score(y_val, val_pred)

    return {
        'train_f1': train_f1, 'val_f1': val_f1, 'val_acc': val_acc,
        'model': lr, 'vectorizer': vectorizer, 'preprocess_config': preprocess_config
    }

# ─── LLM Helpers ─────────────────────────────────────────────────

def postprocess_llm_output(pred_text):
    pred_text = pred_text.strip().lower()
    pos_score = pred_text.count('positive')
    neg_score = pred_text.count('negative')
    if pos_score > neg_score:
        return 'positive'
    elif neg_score > pos_score:
        return 'negative'
    elif pred_text == 'pos':
        return 'positive'
    elif pred_text == 'neg':
        return 'negative'
    positive_words = {'good', 'great', 'love', 'excellent', 'best', 'amazing', 'wonderful'}
    negative_words = {'bad', 'terrible', 'hate', 'worst', 'awful', 'horrible', 'poor'}
    words = set(pred_text.split())
    if words & positive_words:
        return 'positive'
    elif words & negative_words:
        return 'negative'
    return 'positive'


def llm_predict(model, tokenizer, texts, prompt_template, device, batch_size=8):
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch_texts  = texts[i:i + batch_size]
        batch_inputs = [prompt_template.format(text=str(t)[:400]) for t in batch_texts]
        encoded = tokenizer(
            batch_inputs, return_tensors='pt',
            max_length=512, truncation=True, padding=True
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(**encoded, max_new_tokens=10)
        for out in outputs:
            pred = tokenizer.decode(out, skip_special_tokens=True)
            predictions.append(postprocess_llm_output(pred))
        done = min(i + batch_size, len(texts))
        if done % 200 == 0 or done >= len(texts):
            print(f'  Processed {done}/{len(texts)} samples...')
    return predictions

# ─── Prompts ──────────────────────────────────────────────────────

prompts = {
    'Prompt_1': (
        "Classify the sentiment of this product review as 'positive' or 'negative'. "
        "Review: {text} Sentiment:"
    ),
    'Prompt_2': (
        "You are a sentiment analysis expert. Read the following product review and "
        "determine if the customer's overall experience was positive or negative. "
        "Review: {text} The sentiment is:"
    ),
    'Prompt_3': (
        "Examples:\n"
        "Review: This product works great and I love it! Sentiment: positive\n"
        "Review: Terrible quality, broke after one week. Sentiment: negative\n"
        "Review: Good value for the price, works as expected. Sentiment: positive\n\n"
        "Review: {text} Sentiment:"
    ),
    'Prompt_4': (
        "Analyze this product review step by step. Consider the key words, the overall "
        "tone, and whether the reviewer recommends the product. Then classify the "
        "sentiment as 'positive' or 'negative'. Review: {text} Classification:"
    ),
    'Prompt_5': (
        "Task: Sentiment Classification\n"
        "Labels: positive, negative\n"
        "Instructions: Read the product review and output only the sentiment label.\n"
        "Review: {text}\nLabel:"
    ),
}

# ─── Required Functions ───────────────────────────────────────────

def train_dis(train_file, val_file, model_dir):
    """
    Train Logistic Regression classifier.
    Runs grid search across 60 configurations, selects best by validation macro F1,
    then saves model, vectorizer, and preprocessing config to model_dir.
    """
    print('\n' + '=' * 60)
    print('TRAINING LOGISTIC REGRESSION (DISCRIMINATIVE)')
    print('=' * 60)

    train_df = read_data(train_file)
    val_df   = read_data(val_file)

    # Grid search
    print('Running grid search over 60 configurations...')
    print(f"{'Config':<15} {'Vec':<7} {'Ngram':<8} {'C':<6} {'Train F1':<10} {'Val F1':<10} {'Val Acc':<10}")
    print('-' * 66)

    results = []
    for config_name, config in preprocessing_configs.items():
        for vec_type in ['count', 'tfidf']:
            for ngram in [(1, 1), (1, 2)]:
                for c_val in [0.1, 1.0, 10.0]:
                    result = run_lr_experiment(train_df, val_df, config, vec_type, ngram, C=c_val)
                    result.update({'config_name': config_name, 'vec_type': vec_type, 'ngram': ngram, 'C': c_val})
                    results.append(result)
                    print(f"{config_name:<15} {vec_type:<7} {str(ngram):<8} {c_val:<6.1f} "
                          f"{result['train_f1']:<10.4f} {result['val_f1']:<10.4f} {result['val_acc']:<10.4f}")

    best_idx    = max(range(len(results)), key=lambda i: results[i]['val_f1'])
    best_result = results[best_idx]

    print(f"\nBest config: {best_result['config_name']}, {best_result['vec_type']}, "
          f"ngram={best_result['ngram']}, C={best_result['C']}")
    print(f"Val F1: {best_result['val_f1']:.4f}, Val Acc: {best_result['val_acc']:.4f}")

    # Retrain on best config
    config   = best_result['preprocess_config']
    vec_type = best_result['vec_type']
    ngram    = best_result['ngram']
    C        = best_result['C']

    train_texts = train_df['text'].apply(lambda x: preprocess_text(x, **config))
    val_texts   = val_df['text'].apply(  lambda x: preprocess_text(x, **config))

    vectorizer = TfidfVectorizer(ngram_range=ngram, max_features=50000) if vec_type == 'tfidf' \
                 else CountVectorizer(ngram_range=ngram, max_features=50000)
    X_train = vectorizer.fit_transform(train_texts)
    X_val   = vectorizer.transform(val_texts)
    y_train = train_df['sentiment'].values
    y_val   = val_df['sentiment'].values

    print('\nStart training...')
    lr = LogisticRegression(C=C, max_iter=1000, random_state=student_id, solver='lbfgs')
    lr.fit(X_train, y_train)
    print('Done training.')

    print_metrics(y_train, lr.predict(X_train), 'Training Set')
    print_metrics(y_val,   lr.predict(X_val),   'Validation Set')

    pickle.dump(lr,         open(os.path.join(model_dir, 'model.sav'),  'wb'))
    pickle.dump(vectorizer, open(os.path.join(model_dir, 'vocab.sav'),  'wb'))
    pickle.dump(config,     open(os.path.join(model_dir, 'config.sav'), 'wb'))
    print(f'\nModel saved to {model_dir}')
    print('\n' + '=' * 60)
    print('TRAINING COMPLETE')
    print('=' * 60)


def test_dis(test_file, model_dir):
    """
    Load trained LR model and generate predictions on the test set.
    Saves out_label_LR column to test_file.
    Returns: numpy array of predicted labels.
    """
    print('\n' + '=' * 60)
    print('TESTING LOGISTIC REGRESSION (DISCRIMINATIVE)')
    print('=' * 60)

    test_df    = read_data(test_file)
    lr         = pickle.load(open(os.path.join(model_dir, 'model.sav'),  'rb'))
    vectorizer = pickle.load(open(os.path.join(model_dir, 'vocab.sav'),  'rb'))
    config     = pickle.load(open(os.path.join(model_dir, 'config.sav'), 'rb'))
    print(f'Model loaded from {model_dir}')

    test_texts  = test_df['text'].apply(lambda x: preprocess_text(x, **config))
    X_test      = vectorizer.transform(test_texts)
    predictions = lr.predict(X_test)

    print(f'Predictions generated for {len(predictions)} test samples')
    print(f'Distribution: {pd.Series(predictions).value_counts().to_dict()}')

    for col in ['out_label_model_1', 'out_label_model_2']:
        if col in test_df.columns:
            test_df.drop(col, axis=1, inplace=True)

    test_df['out_label_LR'] = predictions
    test_df.to_csv(test_file, index=False)
    print(f'Predictions saved to {test_file}')
    print('\n' + '=' * 60)
    print('TESTING COMPLETE')
    print('=' * 60)
    return predictions


def train_unsup(train_file, val_file, model_dir):
    """
    Select best Flan-T5 model and evaluate all 5 prompts on the validation set.
    Saves the model and tokenizer to model_dir.
    """
    print('\n' + '=' * 60)
    print('EVALUATING LLM PROMPTING (UNSUPERVISED)')
    print('=' * 60)

    val_df = read_data(val_file)

    # LLM Selection on 100-sample subset
    llm_candidates = ['google/flan-t5-small', 'google/flan-t5-base', 'google/flan-t5-large']
    val_subset  = val_df.sample(n=min(100, len(val_df)), random_state=student_id).reset_index(drop=True)
    test_prompt = "Classify the sentiment of this product review as 'positive' or 'negative'. Review: {text} Sentiment:"

    print(f'Testing {len(llm_candidates)} LLMs on {len(val_subset)} validation samples...\n')
    llm_scores = {}
    for model_name in llm_candidates:
        print(f"{'='*50}\nTesting: {model_name}")
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
            preds = llm_predict(mdl, tok, val_subset['text'].tolist(), test_prompt, device)
            f1  = f1_score(val_subset['sentiment'].values, preds, average='macro')
            acc = accuracy_score(val_subset['sentiment'].values, preds)
            llm_scores[model_name] = {'f1': f1, 'accuracy': acc}
            print(f'  Macro F1: {f1:.4f}, Accuracy: {acc:.4f}')
            del mdl, tok
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f'  Error: {e}')
            llm_scores[model_name] = {'f1': 0.0, 'accuracy': 0.0}

    best_llm = max(llm_scores, key=lambda x: llm_scores[x]['f1'])
    print(f'\nBest LLM: {best_llm} (F1: {llm_scores[best_llm]["f1"]:.4f})')

    # Load best LLM and evaluate all 5 prompts
    print(f'\nLoading {best_llm}...')
    tokenizer = AutoTokenizer.from_pretrained(best_llm)
    model     = AutoModelForSeq2SeqLM.from_pretrained(best_llm).to(device)
    print('Model loaded.')

    val_texts = val_df['text'].tolist()
    y_val     = val_df['sentiment'].values

    prompt_results = {}
    for prompt_name, prompt_template in prompts.items():
        print(f"\n{'-'*50}\nEvaluating {prompt_name}...")
        preds   = llm_predict(model, tokenizer, val_texts, prompt_template, device)
        metrics = print_metrics(y_val, preds, f'Validation - {prompt_name}')
        prompt_results[prompt_name] = metrics

    print(f"\n{'='*60}\nPROMPT COMPARISON SUMMARY")
    print(f"{'Prompt':<15} {'Macro F1':<12} {'Accuracy':<12}")
    print('-' * 39)
    for name, m in prompt_results.items():
        print(f"{name:<15} {m['macro_f1']:<12.4f} {m['accuracy']:<12.4f}")

    best_prompt = max(prompt_results, key=lambda x: prompt_results[x]['macro_f1'])
    print(f'\nBest prompt: {best_prompt} (F1: {prompt_results[best_prompt]["macro_f1"]:.4f})')

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f'Model saved to {model_dir}')

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print('\n' + '=' * 60)
    print('EVALUATION COMPLETE')
    print('=' * 60)


def test_unsup(test_file, model_dir):
    """
    Run all 5 prompts on the test set and save predictions to test_file.
    Adds out_label_Prompt_1 ... out_label_Prompt_5 columns.
    """
    print('\n' + '=' * 60)
    print('TESTING LLM PROMPTING (UNSUPERVISED)')
    print('=' * 60)

    test_df = pd.read_csv(test_file)
    print(f'Loaded {len(test_df)} test samples')

    if os.path.exists(os.path.join(model_dir, 'config.json')):
        print(f'Loading model from {model_dir}...')
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model     = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)
    else:
        raise FileNotFoundError(f'No saved model found at {model_dir}. Run train_unsup first.')

    test_texts = test_df['text'].tolist()

    for prompt_name, prompt_template in prompts.items():
        print(f"\n{'-'*50}\nRunning {prompt_name} on {len(test_texts)} samples...")
        preds = llm_predict(model, tokenizer, test_texts, prompt_template, device)
        test_df[f'out_label_{prompt_name}'] = preds
        print(f'Distribution: {pd.Series(preds).value_counts().to_dict()}')

    test_df.to_csv(test_file, index=False)
    print(f'\nAll predictions saved to {test_file}')

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print('\n' + '=' * 60)
    print('TESTING COMPLETE')
    print('=' * 60)

# ─── Main ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    train_dis(train_file, val_file, MODEL_DIS_DIR)
    test_dis(test_file, MODEL_DIS_DIR)
    train_unsup(train_file, val_file, MODEL_UNSUP_DIR)
    test_unsup(test_file, MODEL_UNSUP_DIR)

    # Final verification
    final_test = pd.read_csv(test_file)
    required   = ['out_label_LR', 'out_label_Prompt_1', 'out_label_Prompt_2',
                  'out_label_Prompt_3', 'out_label_Prompt_4', 'out_label_Prompt_5']
    print('\n=== FINAL VERIFICATION ===')
    for col in required:
        if col in final_test.columns:
            print(f'  [OK] {col}: {final_test[col].value_counts().to_dict()}')
        else:
            print(f'  [MISSING] {col}')
