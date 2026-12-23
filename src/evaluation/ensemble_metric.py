"""Ensemble metric: an MLP classifier that integrates the surface-similarity
metrics (BLEU, ROUGE-1, ROUGE-2, BERTScore, SentenceBERT) to predict human
validity judgments (paper, Section 2.2.3 and Table 4).

The ensemble metric reaches the highest correlation with human ratings
among all automatic metrics in the paper (correlation tau = 0.707, Table 4).
"""
import numpy as np
from sklearn.neural_network import MLPClassifier

FEATURES = ["bleu", "rouge1", "rouge2", "bertscore", "sentencebert"]


def feature_vector(scores):
    return [scores[k] for k in FEATURES]


def train_ensemble(annotated):
    """annotated: list of dicts with surface-metric scores and 'human_valid'."""
    X = np.array([feature_vector(a["scores"]) for a in annotated])
    y = np.array([int(a["human_valid"]) for a in annotated])
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=0)
    clf.fit(X, y)
    return clf


def predict_validity(clf, scores):
    return bool(clf.predict([feature_vector(scores)])[0])
