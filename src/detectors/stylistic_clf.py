import numpy as np
from sklearn.linear_model import LogisticRegression

def extract_features(text: str):
    tokens = text.split()
    length = len(tokens)
    avg_word_len = np.mean([len(t) for t in tokens]) if tokens else 0
    num_exclaim = text.count("!")
    num_question = text.count("?")
    return np.array([length, avg_word_len, num_exclaim, num_question], dtype=float)

class StylisticDetector:
    def __init__(self):
        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, texts, labels):
        X = np.vstack([extract_features(t) for t in texts])
        self.clf.fit(X, labels)

    def predict_proba(self, texts):
        X = np.vstack([extract_features(t) for t in texts])
        return self.clf.predict_proba(X)[:, 1]
