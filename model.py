"""
NumPy Text Classifier from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - clean_text
def clean_text(text: str) -> str:
    # TODO: Lowercase text and replace non-alphabetic chars with spaces
    text = text.lower()
    lst = list(text)
    for i in range (len(lst)):
        if not lst[i].isalpha():
            lst[i] = " "
    return "".join(lst).rstrip()

# Step 2 - tokenize
def tokenize(text: str) -> list:
    # TODO: Split cleaned text on whitespace into non-empty word tokens
    return text.split()

# Step 3 - tokenize_corpus
def tokenize_corpus(texts: list) -> list:
    # TODO: Apply clean_text and tokenize to every document so the full corpus becomes a list of token lists.
    ans = []
    for text in texts:
        text_clean = clean_text(text)
        ans.append(tokenize(text_clean))
    return ans

# Step 4 - split_train_val_test_indices
def split_train_val_test_indices(n_samples: int, val_fraction: float, test_fraction: float, seed: int = 0) -> tuple:
    # TODO: Produce shuffled index arrays that partition n_samples into train/val/test
    n_val = int(n_samples * val_fraction)
    n_test = int(n_samples * test_fraction)
    n_train = n_samples - n_val - n_test
    np.random.seed(seed)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:(n_train + n_val)]
    text_idx = indices[(n_train + n_val):]
    return train_idx, val_idx, text_idx

# Step 5 - count_word_frequencies
def count_word_frequencies(tokenized_docs: list) -> dict:
    # TODO: Return a dict mapping each unique token to its total count...
    dic = dict()
    for token in tokenized_docs:
        for text in token:
            if text not in dic:
                dic[text] = 0
            dic[text] += 1
    return dic

# Step 6 - build_vocabulary
def build_vocabulary(word_counts: dict, max_size: int) -> dict:
    # TODO: Keep the top max_size most frequent words; map each to an index in [0, V).
    lst = []
    for word, counts in word_counts.items(): 
        lst.append((word, counts))
    lst.sort(key=lambda x: (-x[1], x[0]))
    dic = dict()
    for i in range (min(max_size, len(lst))):
        dic[lst[i][0]] = i
    return dic

# Step 7 - tokens_to_bow
import numpy as np
def tokens_to_bow(tokens: list, vocab: dict) -> np.ndarray:
    # TODO: Convert one document's token list into a bag-of-words count vector...
    V = len(vocab)
    ans = np.zeros(V, dtype=float)
    for token in tokens:
        if token in vocab:
            ans[vocab[token]] += 1
    return ans

# Step 8 - corpus_to_bow_matrix
def corpus_to_bow_matrix(tokenized_docs: list, vocab: dict) -> np.ndarray:
    # TODO: Stack per-document BoW vectors into a 2-D count matrix for a whole corpus.
    n_text, V = len(tokenized_docs), len(vocab)
    ans = np.zeros((n_text, V), dtype=float)
    for i in range (n_text):
        ans[i] = tokens_to_bow(tokenized_docs[i], vocab)
    return ans

# Step 9 - compute_document_frequencies
def compute_document_frequencies(bow_matrix: np.ndarray) -> np.ndarray:
    # TODO: Count docs where each term appears at least once (df, shape (V,))
    V = bow_matrix.shape[1]
    ans = np.zeros(V, dtype=int)
    for i in range (bow_matrix.shape[0]):
        c = np.where(bow_matrix[i] > 0, 1, 0)
        ans += c 
    return ans

# Step 10 - compute_idf
def compute_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
    # TODO: Compute smoothed IDF idf_j = log((n_docs + 1) / (df_j + 1)) + 1
    return np.log((n_docs + 1)/(df + 1)) + 1

# Step 11 - transform_tfidf
def transform_tfidf(bow_matrix: np.ndarray, idf: np.ndarray) -> np.ndarray:
    # TODO: Multiply BoW counts by the fitted IDF vector to produce TF-IDF features.
    tfidf = bow_matrix * idf
    return tfidf

# Step 12 - fit_tfidf
def fit_tfidf(bow_train: np.ndarray) -> np.ndarray:
    # TODO: Fit IDF on the training BoW matrix by chaining DF and IDF.
    N_train, V = bow_train.shape 
    df = compute_document_frequencies(bow_train)
    return compute_idf(df, N_train)

# Step 13 - sigmoid
def sigmoid(z: np.ndarray) -> np.ndarray:
    # TODO: Map logits to probabilities with a numerically stable logistic sigmoid.
    return 1/(1 + np.exp(-z))

# Step 14 - logistic_predict_proba
def logistic_predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    # TODO: Return P(y=1|x) for each row via linear scores and sigmoid
    p = sigmoid(X @ w + b)
    return p

# Step 15 - binary_cross_entropy
def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray, w: np.ndarray, l2_lambda: float) -> float:
    # TODO: Compute mean binary cross-entropy plus L2 penalty on the weights.
    BCE = -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))
    return BCE + (l2_lambda/2) * np.sum(w**2)

# Step 16 - logistic_gradients
def logistic_gradients(X: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, w: np.ndarray, l2_lambda: float) -> tuple:
    """Compute gradients of BCE+L2 w.r.t. weights and bias for one full batch.

    Args:
        X: Feature matrix of shape (N, D).
        y_true: Binary labels of shape (N,).
        y_prob: Predicted probabilities of shape (N,).
        w: Weight vector of shape (D,).
        l2_lambda: L2 regularization strength.

    Returns:
        Tuple (dw, db) with dw shape (D,) and db a float.
    """
    # TODO: Compute gradients of BCE+L2 w.r.t. weights and bias for one full batch.
    r = y_prob - y_true
    dw = (1/X.shape[0]) * X.T @ r + l2_lambda * w 
    db = np.mean(r)
    return dw, db

# Step 17 - initialize_logistic_params
def initialize_logistic_params(n_features: int) -> tuple:
    # TODO: Return a zero weight vector of shape (n_features,) and bias 0.0
    w, b = np.zeros(n_features, dtype=float), 0.0
    return w, b

# Step 18 - gradient_descent_step
def gradient_descent_step(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lr: float, l2_lambda: float) -> tuple:
    # TODO: Run one full-batch gradient descent update; return (w_new, b_new, loss).
    y_prob = logistic_predict_proba(X, w, b)
    loss = binary_cross_entropy(y, y_prob, w, l2_lambda)
    dw, db = logistic_gradients(X, y, y_prob, w, l2_lambda)
    w_new, b_new = w - lr*dw, b - lr*db 
    return w_new, b_new, loss

# Step 19 - train_logistic_regression
def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float, l2_lambda: float, n_epochs: int) -> tuple:
    # TODO: Initialize params and run n_epochs of full-batch GD, recording loss...
    w, b = initialize_logistic_params(X.shape[1])
    losses = []
    for _ in range (n_epochs):
        w, b, loss = gradient_descent_step(X, y, w, b, lr, l2_lambda)
        losses.append(loss)
    return w, b, losses

# Step 20 - predict_labels
def predict_labels(proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert predicted probabilities into hard binary labels.

    Args:
        proba: 1-D array of probabilities in [0, 1], shape (N,).
        threshold: Decision threshold; proba >= threshold maps to 1.

    Returns:
        Integer array of shape (N,) with values in {0, 1}.
    """
    # TODO: Convert probabilities to hard binary labels via the threshold...
    return np.where(proba >= threshold, 1, 0)

# Step 21 - confusion_counts
def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    # TODO: Return the four confusion-matrix counts (tp, fp, tn, fn) as Python ints
    TP, FP, TN, FN = 0,0,0,0
    for i in range (y_true.shape[0]):
        if y_pred[i] == 1 and y_true[i] == 1:
            TP += 1
        elif y_pred[i] == 1 and y_true[i] == 0:
            FP += 1
        elif y_pred[i] == 0 and y_true[i] == 0:
            TN += 1
        else:
            FN += 1
    return TP, FP, TN, FN

# Step 22 - metrics_from_counts
def metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    # TODO: Derive precision, recall, F1, and accuracy from confusion counts...
    precision, recall, f1, acc = 0.0,0.0,0.0,0.0
    if (tp + fp) != 0:
        precision = tp/(tp + fp)
    if (tp + fn) != 0:
        recall = tp/(tp + fn)
    if (precision + recall) != 0:
        f1 = 2*precision*recall/(precision + recall)
    if (tp + fp + tn + fn) != 0:
        acc = (tp + tn)/(tp + fp + tn + fn)
    return {'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': acc}

# Step 23 - tune_decision_threshold
def tune_decision_threshold(y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray = None) -> tuple:
    # TODO: Find the decision threshold that maximizes F1 on validation data.
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 101)
    best_threshold, best_f1 = -1, -np.inf
    for threshold in thresholds:
        y_pred = predict_labels(proba, threshold)
        TP, FP, TN, FN = confusion_counts(y_true, y_pred)
        f1 = metrics_from_counts(TP, FP, TN, FN)['f1']
        if best_f1 < f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold, best_f1

# Step 24 - evaluate_predictions
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # TODO: Bundle confusion counts and classification metrics into one report dict
    TP, FP, TN, FN = confusion_counts(y_true, y_pred)
    m = metrics_from_counts(TP, FP, TN, FN)
    return {
        'tp': TP,
        'fp': FP,
        'tn': TN,
        'fn': FN,
        'precision': m['precision'], 'recall': m['recall'], 'f1': m['f1'], 'accuracy': m['accuracy']
    }

# Step 25 - vectorize_texts
def vectorize_texts(texts: list, vocab: dict, idf: np.ndarray) -> np.ndarray:
    # TODO: Clean, tokenize, BoW, and TF-IDF transform a list of raw strings.
    bow_matrix = corpus_to_bow_matrix(tokenize_corpus(texts), vocab)
    return transform_tfidf(bow_matrix, idf)

# Step 26 - predict_text
def predict_text(text: str, vocab: dict, idf: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5) -> int:
    """Label a single raw message with the fitted classifier.

    Args:
        text: Raw input string.
        vocab: Fitted word -> column index map.
        idf: Fitted IDF vector, shape (V,).
        w: Logistic weight vector, shape (V,).
        b: Logistic bias scalar.
        threshold: Decision threshold for the positive class.

    Returns:
        Predicted label as int 0 or 1.
    """
    # TODO: label a single unseen raw message using fitted model artifacts
    x = vectorize_texts([text], vocab, idf)
    proba= logistic_predict_proba(x, w, b)
    return int(predict_labels(proba, threshold)[0])

# Step 27 - collect_prediction_errors
def collect_prediction_errors(texts: list, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # TODO: Gather raw messages that are false positives vs false negatives...
    dic = dict()
    dic['false_positives'] = []
    dic['false_negatives'] = []
    for i in range (len(y_true)):
        if y_pred[i] == 1 and y_true[i] == 0:
            dic['false_positives'].append(texts[i])
        elif y_pred[i] == 0 and y_true[i] == 1:
            dic['false_negatives'].append(texts[i])
    return dic

