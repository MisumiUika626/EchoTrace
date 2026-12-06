"""Small experimental softmax regression over frozen embeddings; no model fine-tuning."""

import math


class FrozenHead:
    def __init__(self, classes, *, epochs=80, rate=0.2, l2=0.001):
        self.classes = classes
        self.epochs, self.rate, self.l2 = epochs, rate, l2
        self.weights = None
        self.bias = [0.0] * classes

    def predict_proba(self, vector):
        if self.weights is None or len(vector) != len(self.weights[0]):
            raise ValueError("unfitted head or invalid vector shape")
        if not all(math.isfinite(x) for x in vector):
            raise ValueError("nonfinite vector")
        scores = [sum(a * b for a, b in zip(w, vector)) + bias for w, bias in zip(self.weights, self.bias)]
        highest = max(scores)
        values = [math.exp(s - highest) for s in scores]
        total = sum(values)
        return [v / total for v in values]

    def fit(self, vectors, allowed_sets):
        if not vectors or len(vectors) != len(allowed_sets):
            raise ValueError("missing training data")
        dimension = len(vectors[0])
        if not dimension or any(len(v) != dimension or not all(math.isfinite(x) for x in v) for v in vectors):
            raise ValueError("invalid training vectors")
        if any(not labels or not set(labels) <= set(range(self.classes)) for labels in allowed_sets):
            raise ValueError("invalid allowed label sets")
        self.weights = [[0.0] * dimension for _ in range(self.classes)]
        self.bias = [0.0] * self.classes
        for _ in range(self.epochs):
            for vector, allowed in zip(vectors, allowed_sets):
                probabilities = self.predict_proba(vector)
                # A true allowed set is retained; no invented unique gold label.
                for label in range(self.classes):
                    error = probabilities[label] - (1 / len(allowed) if label in allowed else 0.0)
                    self.weights[label] = [
                        w - self.rate * (error * x + self.l2 * w) for w, x in zip(self.weights[label], vector)
                    ]
                    self.bias[label] -= self.rate * error
        return self
