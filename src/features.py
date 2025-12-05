import os
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

try:
    from .data_prep import generate_engineered_features
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.data_prep import generate_engineered_features


def build_feature_pipeline():
    """
    Return a tuple (vectorizer, scaler, transform_fn) where transform_fn(texts)
    returns hstack([tfidf, scaled_numeric]).
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, analyzer='word')
    scaler = StandardScaler(with_mean=False)

    def transform_fn(texts):
        tfidf = vectorizer.transform(texts)
        numeric = generate_engineered_features(texts)
        numeric_scaled = scaler.transform(numeric)
        return sp.hstack([tfidf, numeric_scaled])

    def fit_transform_fn(texts):
        tfidf = vectorizer.fit_transform(texts)
        numeric = generate_engineered_features(texts)
        scaler.fit(numeric)
        numeric_scaled = scaler.transform(numeric)
        return sp.hstack([tfidf, numeric_scaled])

    return vectorizer, scaler, transform_fn, fit_transform_fn
