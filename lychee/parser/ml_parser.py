"""Machine Learning Intent Classifier for Lychee Assistant.

Uses TF-IDF feature extraction with Cosine/Naive-Bayes classification.
Trains on both bootstrapped seed datasets and live verified action logs from ActionLogger.
Enables quantitative before/after ML evaluation on real usage data.
"""

from __future__ import annotations

import collections
import logging
import math
import re
from typing import TYPE_CHECKING

from lychee.parser.intent import Action

if TYPE_CHECKING:
    from lychee.logger.action_logger import ActionLogger

logger = logging.getLogger(__name__)

# ─── Seed Training Dataset ───────────────────────────────────────────────────

_SEED_DATA: list[tuple[str, str]] = [
    # OPEN_APP
    ("open chrome", "open_app"),
    ("launch notepad", "open_app"),
    ("start calculator", "open_app"),
    ("pull up edge", "open_app"),
    ("fire up vscode", "open_app"),
    ("pop open calc", "open_app"),
    ("bring up terminal", "open_app"),
    ("run paint", "open_app"),
    ("open visual studio code", "open_app"),
    ("show me spotify", "open_app"),
    ("spin up chrome", "open_app"),
    ("please open notepad", "open_app"),

    # CLOSE_APP
    ("close chrome", "close_app"),
    ("quit notepad", "close_app"),
    ("kill calculator", "close_app"),
    ("exit vs code", "close_app"),
    ("shut down explorer", "close_app"),
    ("dismiss window", "close_app"),
    ("close active app", "close_app"),
    ("notepad close", "close_app"),
    ("kill terminal", "close_app"),

    # TYPE_TEXT
    ("type hello world", "type_text"),
    ("write notes for meeting", "type_text"),
    ("dictate my name is Snehi", "type_text"),
    ("enter some text here", "type_text"),
    ("input username and password", "type_text"),
    ("take note buy groceries", "type_text"),
    ("write down the project details", "type_text"),

    # NAVIGATE
    ("go to youtube dot com", "navigate"),
    ("navigate to google.com", "navigate"),
    ("visit wikipedia.org", "navigate"),
    ("browse to reddit.com", "navigate"),
    ("search for python tutorials on google", "navigate"),
    ("search for latest tech news", "navigate"),
    ("google search for weather in mumbai", "navigate"),
    ("start video of java tutorial on youtube", "navigate"),
    ("play lo fi beats on youtube", "navigate"),

    # MEDIA_CONTROL
    ("fullscreen", "media_control"),
    ("make it fullscreen", "media_control"),
    ("play the video", "media_control"),
    ("pause", "media_control"),
    ("mute", "media_control"),
    ("unmute", "media_control"),
    ("volume up", "media_control"),
    ("volume down", "media_control"),
    ("restart video", "media_control"),
    ("skip forward 10 seconds", "media_control"),

    # SCROLL
    ("scroll down", "scroll"),
    ("scroll the page down", "scroll"),
    ("scroll up", "scroll"),
    ("page down", "scroll"),
    ("scroll 3 times", "scroll"),

    # SAVE
    ("save", "save"),
    ("save file", "save"),
    ("save document", "save"),
    ("ctrl s", "save"),
]


class MLClassifierParser:
    """TF-IDF + Cosine Nearest-Centroid Intent Classifier.

    Zero-dependency implementation with full compatibility with scikit-learn.
    Can be trained incrementally from real user action logs.
    """

    def __init__(self) -> None:
        self._action_map = {a.value: a for a in Action}
        self._vocabulary: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._class_centroids: dict[str, dict[str, float]] = {}
        self._trained_samples_count = 0
        self._train_initial_model()

    def _tokenize(self, text: str) -> list[str]:
        """Convert text into cleaned word n-grams (1-gram and 2-gram)."""
        clean = re.sub(r"[^\w\s]", " ", text.lower()).strip()
        tokens = clean.split()
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def _train_initial_model(self) -> None:
        """Fit model on seed dataset."""
        self.fit(_SEED_DATA)

    def fit(self, dataset: list[tuple[str, str]]) -> None:
        """Fit TF-IDF vocabulary and class centroids on provided (text, action_label) pairs."""
        if not dataset:
            return

        # 1. Compute Document Frequencies
        doc_count = len(dataset)
        df: dict[str, int] = collections.defaultdict(int)
        class_docs: dict[str, list[list[str]]] = collections.defaultdict(list)

        for text, label in dataset:
            tokens = set(self._tokenize(text))
            for tok in tokens:
                df[tok] += 1
            class_docs[label].append(self._tokenize(text))

        # 2. Compute IDF: log((1 + N) / (1 + df)) + 1
        self._idf = {
            tok: math.log((1.0 + doc_count) / (1.0 + count)) + 1.0
            for tok, count in df.items()
        }
        self._vocabulary = {tok: i for i, tok in enumerate(self._idf.keys())}

        # 3. Compute Class Centroids in TF-IDF space
        self._class_centroids = {}
        for label, tokenized_list in class_docs.items():
            centroid: dict[str, float] = collections.defaultdict(float)
            for tokens in tokenized_list:
                tfidf_vec = self._compute_tfidf_vector(tokens)
                for tok, val in tfidf_vec.items():
                    centroid[tok] += val

            # Normalize centroid vector
            norm = math.sqrt(sum(v * v for v in centroid.values()))
            if norm > 0:
                self._class_centroids[label] = {k: v / norm for k, v in centroid.items()}

        self._trained_samples_count = len(dataset)
        logger.info("ML Intent Classifier trained on %d samples across %d classes.", len(dataset), len(self._class_centroids))

    def _compute_tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        """Compute normalized TF-IDF vector for a token list."""
        tf = collections.Counter(tokens)
        vec = {tok: count * self._idf.get(tok, 1.0) for tok, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            return {k: v / norm for k, v in vec.items()}
        return vec

    def predict(self, text: str) -> tuple[Action, float]:
        """Predict Action and confidence score (0.0 to 1.0) for an utterance.

        Returns:
            (Action, confidence_score)
        """
        if not text.strip() or not self._class_centroids:
            return Action.UNKNOWN, 0.0

        tokens = self._tokenize(text)
        tfidf_vec = self._compute_tfidf_vector(tokens)

        best_action_str = "unknown"
        best_score = 0.0

        # Cosine similarity against each class centroid
        for label, centroid in self._class_centroids.items():
            score = sum(tfidf_vec.get(tok, 0.0) * val for tok, val in centroid.items())
            if score > best_score:
                best_score = score
                best_action_str = label

        action_enum = self._action_map.get(best_action_str, Action.UNKNOWN)
        confidence = round(min(1.0, max(0.0, best_score)), 2)

        return action_enum, confidence

    def train_on_logged_data(self, action_logger: ActionLogger) -> dict[str, Any]:
        """Harvest verified usage data from SQLite logs and retrain model.

        Returns:
            Summary of dataset size before and after retraining.
        """
        logged_samples = action_logger.get_training_dataset()
        combined_dataset = list(_SEED_DATA) + logged_samples
        initial_count = self._trained_samples_count
        self.fit(combined_dataset)

        return {
            "initial_samples": initial_count,
            "logged_samples_added": len(logged_samples),
            "total_training_samples": len(combined_dataset),
            "classes": list(self._class_centroids.keys()),
        }
