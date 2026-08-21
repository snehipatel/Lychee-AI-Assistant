"""Smart Hybrid Parser — orchestrates atomic fast-path rule parsing and LLM workflow planning.

Strategy:
1. Fast-Path (0ms): Runs RuleParser for standard direct commands ('open notepad', 'close chrome', 'save', 'help').
2. Deep Workflow Planning: Routes complex conversational goals ('start video of ...', 'search ... and write notes')
   to LLMPlanner to generate multi-step Intent plans.
"""

from __future__ import annotations

import logging
from typing import Any

from lychee.parser.intent import Action, Intent
from lychee.parser.llm_planner import LLMPlanner
from lychee.parser.rule_parser import RuleParser

logger = logging.getLogger(__name__)


class SmartParser:
    """Hybrid parser combining fast atomic rule parsing with LLM workflow decomposition."""

    def __init__(self, groq_api_key: str | None = None) -> None:
        self.rule_parser = RuleParser()
        self.llm_planner = LLMPlanner(api_key=groq_api_key)

    def parse(self, text: str) -> list[Intent]:
        """Parse natural speech or text input into an executable list of Intent objects.

        Args:
            text: Raw spoken utterance or typed text.

        Returns:
            List of Intent objects in execution order.
        """
        raw = text.strip()
        if not raw:
            return []

        # Step 1: Check fast-path RuleParser
        rule_intents = self.rule_parser.parse(raw)

        # If rule parser found clean, recognized intents (not unknown), use them
        if rule_intents and all(intent.action != Action.UNKNOWN for intent in rule_intents):
            logger.debug("Fast-path RuleParser matched %d intent(s).", len(rule_intents))
            return rule_intents

        # Step 2: Complex or conversational instruction -> invoke LLM Workflow Planner
        logger.info("Routing complex prompt %r to LLM Workflow Planner...", raw)
        planned_intents = self.llm_planner.plan(raw)
        return planned_intents
