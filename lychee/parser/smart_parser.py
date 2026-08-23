"""Smart Hybrid Parser — orchestrates atomic fast-path rule parsing, ML classification, and LLM workflow planning.

Tiered Parsing Strategy:
1. Fast-Path (0ms): RuleParser with canonical verb dictionaries & fuzzy matching.
   - High Confidence (>= 0.80): Executed immediately (e.g. 'pull up chrome', 'fire up notepad', 'close').
2. ML Intent Classifier: TF-IDF Nearest-Centroid model trained on seed data & verified usage logs.
3. Deep Cognitive Workflow Planning: Routes complex multi-step conversational goals
   ('start video of ... on youtube', 'search ... and write notes') to LLMPlanner.
"""

from __future__ import annotations

import logging
from typing import Any

from lychee.parser.intent import Action, Intent
from lychee.parser.llm_planner import LLMPlanner
from lychee.parser.ml_parser import MLClassifierParser
from lychee.parser.rule_parser import RuleParser

logger = logging.getLogger(__name__)


class SmartParser:
    """Multi-tiered parser combining fast rule parsing, ML classification, and LLM planning."""

    def __init__(self, groq_api_key: str | None = None) -> None:
        self.rule_parser = RuleParser()
        self.ml_parser = MLClassifierParser()
        self.llm_planner = LLMPlanner(api_key=groq_api_key)

    def parse(self, text: str, context: Any | None = None) -> list[Intent]:
        """Parse natural speech or text input into an executable list of Intent objects.

        Args:
            text: Raw spoken utterance or typed text.
            context: Optional SessionContext containing active desktop state.

        Returns:
            List of Intent objects in execution order.
        """
        raw = text.strip()
        if not raw:
            return []

        # ─── Tier 1: Fast-Path RuleParser (Exact + Fuzzy Verb Matching) ─────
        rule_intents = self.rule_parser.parse(raw)

        # If rule parser found high-confidence recognized intents (>= 0.70), return them directly
        if rule_intents and all(intent.action != Action.UNKNOWN and intent.confidence >= 0.70 for intent in rule_intents):
            logger.debug("Fast-path RuleParser matched %d intent(s) with confidence >= 0.70.", len(rule_intents))
            return rule_intents

        # ─── Tier 2: Deep Cognitive Planning (Semantic Engine / Groq LLM) ───
        logger.info("Routing complex prompt %r to LLM Workflow Planner...", raw)
        planned_intents = self.llm_planner.plan(raw, context=context)
        return planned_intents
