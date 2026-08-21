"""Unit tests for MLClassifierParser — TF-IDF classification and log-driven incremental training."""

from pathlib import Path

# pyrefly: ignore [missing-import]
import pytest

from lychee.logger.action_logger import ActionLogger
from lychee.parser.intent import Action, Intent
from lychee.parser.ml_parser import MLClassifierParser


@pytest.fixture
def ml_classifier() -> MLClassifierParser:
    return MLClassifierParser()


@pytest.fixture
def temp_logger(tmp_path: Path) -> ActionLogger:
    db_file = tmp_path / "test_ml_lychee.db"
    return ActionLogger(db_path=db_file)


class TestMLClassifierParser:
    """Test suite for MLClassifierParser."""

    def test_predict_standard_phrases(self, ml_classifier: MLClassifierParser):
        action, conf = ml_classifier.predict("open google chrome")
        assert action == Action.OPEN_APP
        assert conf > 0.0

        action, conf = ml_classifier.predict("close the active window")
        assert action == Action.CLOSE_APP
        assert conf > 0.0

        action, conf = ml_classifier.predict("save this file")
        assert action == Action.SAVE
        assert conf > 0.0

    def test_predict_unknown_gibberish(self, ml_classifier: MLClassifierParser):
        action, conf = ml_classifier.predict("qwertyuiop 987654321")
        assert action == Action.UNKNOWN
        assert conf == 0.0

    def test_incremental_training_from_logs(
        self,
        ml_classifier: MLClassifierParser,
        temp_logger: ActionLogger,
    ):
        # Add new novel phrasing to logs
        intent = Intent(action=Action.TYPE_TEXT, target="", confidence=1.0)
        temp_logger.log_action(
            "sess-1",
            "scribe my dictation onto the page",
            intent,
            {"success": True, "duration_ms": 50},
            "llm_planner",
        )

        res = ml_classifier.train_on_logged_data(temp_logger)
        assert res["logged_samples_added"] == 1
        assert res["total_training_samples"] > res["initial_samples"]

        # Now model has learned this novel vocabulary
        action, conf = ml_classifier.predict("scribe my dictation")
        assert action == Action.TYPE_TEXT
        assert conf > 0.0
