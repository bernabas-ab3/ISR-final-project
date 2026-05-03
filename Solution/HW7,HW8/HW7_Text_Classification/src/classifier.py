from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
import numpy as np


def train_logistic_regression(features, labels):
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    model = LogisticRegression(max_iter=1000)
    model.fit(features, encoded_labels)
    return model, label_encoder


def cross_validate(features, labels, n_splits=5):
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []

    for train_index, test_index in kfold.split(features, encoded_labels):
        train_x = features[train_index]
        test_x = features[test_index]
        train_y = encoded_labels[train_index]
        test_y = encoded_labels[test_index]

        model = LogisticRegression(max_iter=1000)
        model.fit(train_x, train_y)
        predictions = model.predict(test_x)
        scores.append(accuracy_score(test_y, predictions))

    return np.mean(scores), np.std(scores)
