"""Tests for PatternMiner — transaction transformation, FP-Growth, and macro suggestions."""

import sqlite3
from pathlib import Path
import pandas as pd
import pytest

from lychee.mining.pattern_miner import PatternMiner, _format_action_item


@pytest.fixture
def synthetic_sessions() -> list[list[str]]:
    """Synthetic dataset with known co-occurrence patterns:
    - 'open_app:chrome' and 'navigate:youtube.com' co-occur in 4/5 sessions (support = 0.8)
    - 'open_app:notepad' and 'type_text' co-occur in 3/5 sessions (support = 0.6)
    """
    return [
        ["open_app:chrome", "navigate:youtube.com", "media_control:play"],
        ["open_app:chrome", "navigate:youtube.com", "open_app:notepad", "type_text"],
        ["open_app:chrome", "navigate:youtube.com", "type_text"],
        ["open_app:notepad", "type_text"],
        ["open_app:chrome", "navigate:youtube.com", "open_app:notepad", "type_text"],
    ]


# ─── Unit Tests for Helper & Core Methods ─────────────────────────────────────


class TestPatternMinerHelpers:
    """Test item formatting and helper logic."""

    def test_format_action_item(self):
        assert _format_action_item("open_app", "chrome") == "open_app:chrome"
        assert _format_action_item("close_app", "notepad") == "close_app:notepad"
        assert _format_action_item("type_text", "hello") == "type_text"
        assert _format_action_item("navigate", "https://www.youtube.com/watch") == "navigate:youtube.com"
        assert _format_action_item("navigate", "google.com") == "navigate:google.com"
        assert _format_action_item("media_control", "", {"command": "play"}) == "media_control:play"
        assert _format_action_item("click", "Submit") == "click:submit"
        assert _format_action_item("scroll", "") == "scroll"


class TestPatternMinerMining:
    """Test FP-Growth mining and Association Rule synthesis."""

    def test_to_transaction_matrix(self, synthetic_sessions: list[list[str]]):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix(synthetic_sessions)

        assert isinstance(matrix, pd.DataFrame)
        assert len(matrix) == len(synthetic_sessions)
        assert "open_app:chrome" in matrix.columns
        assert "navigate:youtube.com" in matrix.columns
        assert "open_app:notepad" in matrix.columns
        assert "type_text" in matrix.columns

        # Verify boolean values
        assert matrix.loc[0, "open_app:chrome"] == True
        assert matrix.loc[3, "open_app:chrome"] == False

    def test_mine_frequent_itemsets(self, synthetic_sessions: list[list[str]]):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix(synthetic_sessions)
        itemsets = miner.mine_frequent_itemsets(df=matrix, min_support=0.5)

        assert not itemsets.empty
        assert "support" in itemsets.columns
        assert "itemsets" in itemsets.columns

        # Check for known high-support itemset {chrome, youtube} with support = 0.8 (4/5)
        chrome_youtube = frozenset({"open_app:chrome", "navigate:youtube.com"})
        matched = itemsets[itemsets["itemsets"] == chrome_youtube]
        assert len(matched) == 1
        assert matched.iloc[0]["support"] == pytest.approx(0.8, 0.01)

    def test_mine_association_rules(self, synthetic_sessions: list[list[str]]):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix(synthetic_sessions)
        itemsets = miner.mine_frequent_itemsets(df=matrix, min_support=0.5)
        rules = miner.mine_association_rules(itemsets=itemsets, min_confidence=0.6)

        assert not rules.empty
        assert "antecedents" in rules.columns
        assert "consequents" in rules.columns
        assert "confidence" in rules.columns
        assert "lift" in rules.columns

        # Verify chrome -> youtube rule exists
        rule_match = rules[
            (rules["antecedents"] == frozenset({"open_app:chrome"})) &
            (rules["consequents"] == frozenset({"navigate:youtube.com"}))
        ]
        assert len(rule_match) == 1
        assert rule_match.iloc[0]["confidence"] == pytest.approx(1.0, 0.01)

    def test_suggest_macros(self, synthetic_sessions: list[list[str]]):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix(synthetic_sessions)
        itemsets = miner.mine_frequent_itemsets(df=matrix, min_support=0.4)
        rules = miner.mine_association_rules(itemsets=itemsets, min_confidence=0.5)
        macros = miner.suggest_macros(rules=rules, top_n=3, min_lift=1.0)

        assert len(macros) > 0
        m = macros[0]
        assert "trigger_actions" in m
        assert "suggested_action" in m
        assert "support" in m
        assert "confidence" in m
        assert "lift" in m
        assert "suggested_name" in m
        assert isinstance(m["suggested_name"], str)
        assert len(m["suggested_name"]) > 0


class TestPatternMinerEdgeCases:
    """Test edge cases with empty or sparse sessions."""

    def test_empty_sessions(self):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix([])
        assert matrix.empty

        itemsets = miner.mine_frequent_itemsets(df=matrix)
        assert itemsets.empty

        rules = miner.mine_association_rules(itemsets=itemsets)
        assert rules.empty

        macros = miner.suggest_macros(rules=rules)
        assert macros == []

    def test_sparse_single_session(self):
        miner = PatternMiner()
        matrix = miner.to_transaction_matrix([["open_app:notepad"]])
        itemsets = miner.mine_frequent_itemsets(df=matrix, min_support=0.5)
        assert not itemsets.empty

        # Single item cannot form rules (length < 2)
        rules = miner.mine_association_rules(itemsets=itemsets)
        assert rules.empty

        macros = miner.suggest_macros(rules=rules)
        assert macros == []

    def test_load_sessions_from_sqlite_db(self, tmp_path: Path):
        db_path = tmp_path / "test_mining.db"
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE action_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT,
                parameters_json TEXT,
                confidence REAL NOT NULL,
                parser_type TEXT NOT NULL,
                execution_success INTEGER NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO action_logs (session_id, timestamp, raw_text, action, target, confidence, parser_type, execution_success)
            VALUES ('sess_1', '2026-08-25 10:00:00', 'open chrome', 'open_app', 'chrome', 1.0, 'rule_exact', 1)
        """)
        conn.execute("""
            INSERT INTO action_logs (session_id, timestamp, raw_text, action, target, confidence, parser_type, execution_success)
            VALUES ('sess_1', '2026-08-25 10:00:05', 'open youtube', 'navigate', 'https://youtube.com', 1.0, 'rule_exact', 1)
        """)
        conn.commit()
        conn.close()

        miner = PatternMiner(db_path=str(db_path))
        sessions = miner.load_sessions()

        assert len(sessions) == 1
        assert sessions[0] == ["open_app:chrome", "navigate:youtube.com"]
