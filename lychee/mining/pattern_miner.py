"""Pattern Miner — discovers frequent action patterns and candidate macros.

Mines the action_logs SQLite database table using FP-Growth and Association Rule
mining (via mlxtend) to identify frequently co-occurring action sequences across
user sessions.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import urllib.parse
from typing import Any

# Ensure Windows stdout/stderr handles UTF-8 (emojis and unicode chars) cleanly
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

try:
    from mlxtend.preprocessing import TransactionEncoder
except Exception:
    class TransactionEncoder:  # type: ignore[no-redef]
        """Pure-Python TransactionEncoder matching mlxtend's interface."""

        def __init__(self) -> None:
            self.columns_: list[str] = []
            self.columns_mapping_: dict[str, int] = {}

        def fit(self, X: list[list[str]]) -> TransactionEncoder:
            unique_items = sorted(set(item for row in X for item in row))
            self.columns_ = unique_items
            self.columns_mapping_ = {item: i for i, item in enumerate(unique_items)}
            return self

        def transform(self, X: list[list[str]], sparse: bool = False) -> np.ndarray:
            matrix = np.zeros((len(X), len(self.columns_)), dtype=bool)
            for i, row in enumerate(X):
                for item in row:
                    if item in self.columns_mapping_:
                        matrix[i, self.columns_mapping_[item]] = True
            return matrix

        def fit_transform(self, X: list[list[str]], sparse: bool = False) -> np.ndarray:
            return self.fit(X).transform(X, sparse=sparse)

from lychee.config import MIN_CONFIDENCE, MIN_SUPPORT

logger = logging.getLogger(__name__)


def _format_action_item(action: str, target: str | None, params: dict[str, Any] | None = None) -> str:
    """Format an action and target into a consistent, readable item name.

    Examples:
        - action='open_app', target='chrome' -> 'open_app:chrome'
        - action='type_text' -> 'type_text'
        - action='navigate', target='https://www.youtube.com' -> 'navigate:youtube.com'
    """
    act = (action or "unknown").strip().lower()
    tgt = (target or "").strip().lower()

    if act in ("open_app", "close_app", "minimize", "maximize"):
        return f"{act}:{tgt}" if tgt else act

    if act == "navigate":
        if tgt:
            parsed = urllib.parse.urlparse(tgt if "://" in tgt else f"http://{tgt}")
            domain = parsed.netloc or parsed.path.split("/")[0]
            if domain.startswith("www."):
                domain = domain[4:]
            if domain:
                return f"navigate:{domain}"
        return "navigate"

    if act == "media_control":
        cmd = ""
        if params and isinstance(params, dict):
            cmd = params.get("command", "")
        if not cmd and tgt:
            cmd = tgt
        return f"media_control:{cmd.lower()}" if cmd else "media_control"

    if act == "click":
        return f"click:{tgt}" if tgt else "click"

    return act


class PatternMiner:
    """Mines user action logs to discover frequent workflows and macro candidates."""

    def __init__(
        self,
        db_path: str = "data/lychee.db",
        min_support: float = MIN_SUPPORT,
        min_confidence: float = MIN_CONFIDENCE,
    ) -> None:
        self.db_path = db_path
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.sessions: list[list[str]] = []
        self.transaction_df: pd.DataFrame = pd.DataFrame()
        self.frequent_itemsets: pd.DataFrame = pd.DataFrame()
        self.rules: pd.DataFrame = pd.DataFrame()

    def load_sessions(self, db_path: str | None = None) -> list[list[str]]:
        """Query action_logs grouped by session_id, ordered by timestamp.

        Returns:
            List of sessions, where each session is a list of action item strings.
        """
        path = db_path or self.db_path
        if not os.path.exists(path):
            logger.warning("Database file not found: %s", path)
            self.sessions = []
            return []

        try:
            conn = sqlite3.connect(path)
            query = """
                SELECT session_id, action, target, parameters_json
                FROM action_logs
                ORDER BY session_id, id ASC
            """
            df = pd.read_sql_query(query, conn)
            conn.close()
        except Exception as exc:
            logger.error("Failed loading action_logs from DB: %s", exc)
            self.sessions = []
            return []

        if df.empty:
            logger.info("No action logs found in database.")
            self.sessions = []
            return []

        import json

        sessions_dict: dict[str, list[str]] = {}
        for _, row in df.iterrows():
            sess_id = str(row["session_id"])
            act = str(row["action"])
            tgt = str(row["target"]) if row["target"] is not None else ""
            params_raw = row["parameters_json"]
            params = {}
            if params_raw:
                try:
                    params = json.loads(params_raw)
                except Exception:
                    params = {}

            item = _format_action_item(act, tgt, params)
            if sess_id not in sessions_dict:
                sessions_dict[sess_id] = []
            sessions_dict[sess_id].append(item)

        self.sessions = list(sessions_dict.values())
        logger.info("Loaded %d sessions from %s", len(self.sessions), path)
        return self.sessions

    def to_transaction_matrix(self, sessions: list[list[str]] | None = None) -> pd.DataFrame:
        """One-hot encode sessions into a boolean transaction matrix.

        Args:
            sessions: List of action item lists. If None, uses loaded sessions.

        Returns:
            pandas DataFrame suitable for mlxtend fpgrowth.
        """
        sess_data = sessions if sessions is not None else self.sessions
        if not sess_data or len(sess_data) == 0:
            self.transaction_df = pd.DataFrame()
            return self.transaction_df

        te = TransactionEncoder()
        te_ary = te.fit(sess_data).transform(sess_data)
        self.transaction_df = pd.DataFrame(te_ary, columns=te.columns_)
        return self.transaction_df

    def mine_frequent_itemsets(
        self,
        df: pd.DataFrame | None = None,
        min_support: float | None = None,
    ) -> pd.DataFrame:
        """Mine frequent itemsets using the FP-Growth algorithm.

        Args:
            df: One-hot encoded transaction DataFrame. If None, computes from sessions.
            min_support: Minimum support threshold (0.0 to 1.0).

        Returns:
            DataFrame containing 'support' and 'itemsets' sorted by support descending.
        """
        supp = min_support if min_support is not None else self.min_support
        trans_df = df if df is not None else (
            self.transaction_df if not self.transaction_df.empty else self.to_transaction_matrix()
        )

        if trans_df.empty or len(trans_df) < 1:
            logger.info("Transaction matrix is empty; cannot mine frequent itemsets.")
            self.frequent_itemsets = pd.DataFrame(columns=["support", "itemsets"])
            return self.frequent_itemsets

        try:
            itemsets = fpgrowth(trans_df, min_support=supp, use_colnames=True)
            if not itemsets.empty:
                itemsets = itemsets.sort_values(by="support", ascending=False).reset_index(drop=True)
            self.frequent_itemsets = itemsets
            return self.frequent_itemsets
        except Exception as exc:
            logger.error("fpgrowth mining failed: %s", exc)
            self.frequent_itemsets = pd.DataFrame(columns=["support", "itemsets"])
            return self.frequent_itemsets

    def mine_association_rules(
        self,
        itemsets: pd.DataFrame | None = None,
        min_confidence: float | None = None,
    ) -> pd.DataFrame:
        """Mine association rules from frequent itemsets.

        Args:
            itemsets: Frequent itemsets DataFrame. If None, uses cached frequent itemsets.
            min_confidence: Minimum confidence threshold.

        Returns:
            DataFrame containing association rules sorted by lift descending.
        """
        conf = min_confidence if min_confidence is not None else self.min_confidence
        itemset_df = itemsets if itemsets is not None else (
            self.frequent_itemsets if not self.frequent_itemsets.empty else self.mine_frequent_itemsets()
        )

        if itemset_df.empty:
            self.rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
            return self.rules

        # Association rules require itemsets with length >= 2
        itemset_df = itemset_df.copy()
        itemset_df["length"] = itemset_df["itemsets"].apply(len)
        if (itemset_df["length"] >= 2).sum() == 0:
            logger.info("No frequent itemsets of length >= 2 found; skipping rule mining.")
            self.rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
            return self.rules

        try:
            rules_df = association_rules(itemset_df, metric="confidence", min_threshold=conf)
            if not rules_df.empty:
                rules_df = rules_df.sort_values(by=["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)
            self.rules = rules_df
            return self.rules
        except Exception as exc:
            logger.error("Association rule mining failed: %s", exc)
            self.rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
            return self.rules

    def suggest_macros(
        self,
        rules: pd.DataFrame | None = None,
        top_n: int = 5,
        min_lift: float = 1.2,
        min_confidence: float | None = None,
    ) -> list[dict[str, Any]]:
        """Filter association rules to surface high-confidence macro candidates.

        Args:
            rules: Association rules DataFrame.
            top_n: Maximum number of suggestions to return.
            min_lift: Minimum lift cutoff (default: 1.2).
            min_confidence: Minimum confidence cutoff.

        Returns:
            List of macro suggestion dicts with human-readable fields.
        """
        conf = min_confidence if min_confidence is not None else self.min_confidence
        rules_df = rules if rules is not None else (
            self.rules if not self.rules.empty else self.mine_association_rules()
        )

        if rules_df.empty:
            return []

        # Filter by lift and confidence
        filtered = rules_df[
            (rules_df["lift"] >= min_lift) & (rules_df["confidence"] >= conf)
        ].copy()

        if filtered.empty:
            # If no rules meet strict lift >= 1.2, return top rules by confidence
            filtered = rules_df[rules_df["confidence"] >= conf].copy()

        if filtered.empty:
            return []

        filtered = filtered.sort_values(by=["lift", "confidence"], ascending=[False, False]).head(top_n)

        suggestions: list[dict[str, Any]] = []
        for _, row in filtered.iterrows():
            antecedents = list(row["antecedents"])
            consequents = list(row["consequents"])

            macro_name = self._generate_macro_name(antecedents, consequents)
            suggestion = {
                "trigger_actions": antecedents,
                "suggested_action": consequents[0] if len(consequents) == 1 else consequents,
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 4),
                "suggested_name": macro_name,
            }
            suggestions.append(suggestion)

        return suggestions

    @staticmethod
    def _generate_macro_name(antecedents: list[str] | frozenset[str], consequents: list[str] | frozenset[str]) -> str:
        """Generate a short, friendly macro title from action items."""
        all_items = list(antecedents) + list(consequents)
        readable_parts: list[str] = []

        for item in all_items:
            if ":" in item:
                _, val = item.split(":", 1)
                # Capitalize nicely
                clean = val.replace(".com", "").replace("_", " ").title()
                if clean and clean not in readable_parts:
                    readable_parts.append(clean)
            elif item == "type_text":
                if "Notes" not in readable_parts:
                    readable_parts.append("Notes")
            elif item == "scroll":
                if "Browse" not in readable_parts:
                    readable_parts.append("Browse")
            elif item == "save":
                if "Save" not in readable_parts:
                    readable_parts.append("Save")

        if len(readable_parts) >= 2:
            return " + ".join(readable_parts[:3]) + " Workflow"
        elif len(readable_parts) == 1:
            return f"{readable_parts[0]} Automation"
        return "Quick Action Macro"


def run_standalone(db_path: str = "data/lychee.db") -> None:
    """CLI runner for PatternMiner."""
    print("\n" + "=" * 60)
    print("  🍒 Lychee Pattern Mining — Candidate Macro Discovery")
    print("=" * 60 + "\n")

    miner = PatternMiner(db_path=db_path)
    sessions = miner.load_sessions()

    if not sessions:
        print(f"⚠️  No sessions found in '{db_path}'. Run some desktop tasks first!")
        return

    print(f"📊 Total Sessions Analyzed: {len(sessions)}")
    all_actions = [a for s in sessions for a in s]
    print(f"📈 Total Action Events:     {len(all_actions)}")
    print(f"⚡ Avg Actions / Session:   {len(all_actions) / max(1, len(sessions)):.2f}\n")

    # Itemsets
    itemsets = miner.mine_frequent_itemsets(min_support=0.2)
    print(f"🔍 Discovered Frequent Itemsets (min_support=0.20): {len(itemsets)}")
    if not itemsets.empty:
        for idx, row in itemsets.head(10).iterrows():
            items_str = " + ".join(list(row["itemsets"]))
            print(f"   [{idx + 1:2d}] support={row['support']:.2f}  |  {items_str}")

    # Rules
    print("\n" + "-" * 60)
    rules = miner.mine_association_rules(min_confidence=0.5)
    print(f"🔗 Association Rules Found (min_confidence=0.50): {len(rules)}")
    if not rules.empty:
        for idx, row in rules.head(8).iterrows():
            ant = " + ".join(list(row["antecedents"]))
            con = " + ".join(list(row["consequents"]))
            print(f"   [{idx + 1:2d}] {ant}  ==>  {con}")
            print(f"        (support={row['support']:.2f}, confidence={row['confidence']:.2f}, lift={row['lift']:.2f})")

    # Macros
    print("\n" + "=" * 60)
    macros = miner.suggest_macros(top_n=5)
    print(f"💡 Candidate Macro Suggestions ({len(macros)} found):")
    print("=" * 60)
    if macros:
        for i, m in enumerate(macros, 1):
            triggers = " + ".join(m["trigger_actions"])
            action = m["suggested_action"]
            print(f"\n  🎯 Macro {i}: {m['suggested_name']}")
            print(f"     Trigger : If you perform [{triggers}]")
            print(f"     Suggest : Lychee suggests [{action}]")
            print(f"     Metrics : Confidence = {m['confidence'] * 100:.1f}%, Lift = {m['lift']:.2f}x, Support = {m['support'] * 100:.1f}%")
    else:
        print("\n  ℹ️  No high-confidence macro candidates found yet.")
        print("     Log more diverse multi-step sessions to reveal stronger patterns.")

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    run_standalone()
