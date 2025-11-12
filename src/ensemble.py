import numpy as np

class SimpleEnsemble:
    def __init__(self, detectors, weights=None):
        self.detectors = detectors
        self.weights = np.array(weights) if weights is not None else np.ones(len(detectors))

    def predict_proba(self, text: str) -> float:
        probs = []
        for d in self.detectors:
            if hasattr(d, "predict_proba"):
                p = d.predict_proba([text])[0]
            else:
                p = d.predict(text)
            probs.append(p)
        return float(np.average(probs, weights=self.weights))

    def predict(self, text: str, threshold: float = 0.5) -> int:
        return int(self.predict_proba(text) >= threshold)
