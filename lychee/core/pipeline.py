"""Pipeline Orchestrator — executes multi-step intent plans, records analytics, and handles feedback.

Connects the SmartParser (Rule + ML + LLM) with the UIAExecutor, SessionContext,
ActionLogger (SQLite), and FloatingWidget HUD.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from lychee.core.context import SessionContext
from lychee.executor.uia_executor import UIAExecutor
from lychee.logger.action_logger import ActionLogger
from lychee.parser.intent import Action, Intent
from lychee.parser.smart_parser import SmartParser

logger = logging.getLogger(__name__)


class Pipeline:
    """End-to-end execution pipeline for Lychee Assistant with analytics logging."""

    def __init__(
        self,
        parser: SmartParser | None = None,
        executor: UIAExecutor | None = None,
        overlay: Any | None = None,
        context: SessionContext | None = None,
        action_logger: ActionLogger | None = None,
        session_id: str | None = None,
    ) -> None:
        self.parser = parser or SmartParser()
        self.executor = executor or UIAExecutor()
        self.overlay = overlay
        self.context = context or SessionContext()
        self.logger = action_logger or ActionLogger()
        self.session_id = session_id or str(uuid.uuid4())

    def execute_command(self, raw_text: str) -> list[dict[str, Any]]:
        """Parse raw speech or text into action plan, execute all steps, and log analytics.

        Args:
            raw_text: Spoken utterance or typed command.

        Returns:
            List of result dictionaries for each executed intent.
        """
        raw = raw_text.strip()
        if not raw:
            return []

        if self.overlay:
            self.overlay.set_heard(raw)

        # 1. Parse into ordered Intent sequence (Rule, ML, or LLM Planner)
        intents: list[Intent] = self.parser.parse(raw)

        if not intents or (len(intents) == 1 and intents[0].action == Action.UNKNOWN):
            logger.warning("No executable intents generated for: %r", raw)
            self.logger.log_failure(
                session_id=self.session_id,
                raw_text=raw,
                failure_reason="no_match",
                details="Parser returned empty or UNKNOWN intent",
            )
            if self.overlay:
                self.overlay.set_error("Could not understand command")
            return [{"success": False, "message": f"Could not understand: {raw!r}"}]

        results: list[dict[str, Any]] = []

        # 2. Execute each intent sequentially and log outcome
        for i, intent in enumerate(intents):
            logger.info("Executing step %d/%d: %s (confidence=%.2f)", i + 1, len(intents), intent, intent.confidence)

            if self.overlay:
                self.overlay.set_executing(intent.target or intent.action.value)

            result = self.executor.execute(intent)
            results.append(result)

            # Determine parser classification tier for analytics
            if intent.confidence >= 1.0:
                parser_type = "rule_exact"
            elif intent.confidence >= 0.70:
                parser_type = "rule_fuzzy"
            else:
                parser_type = "llm_planner"

            # Log to SQLite action store
            self.logger.log_action(
                session_id=self.session_id,
                raw_text=raw,
                intent=intent,
                execution_result=result,
                parser_type=parser_type,
            )

            # Update session context after execution
            if result.get("success", False):
                self.context.update(intent)
            else:
                logger.error("Step failed: %s", result.get("message"))
                self.logger.log_failure(
                    session_id=self.session_id,
                    raw_text=raw,
                    failure_reason="execution_error",
                    details=result.get("message", "Action execution failed"),
                )
                if self.overlay:
                    self.overlay.set_error(result.get("message", "Action failed"))
                break

            time.sleep(0.25)  # Settle delay between compound actions

        # 3. Final visual status
        all_ok = all(r.get("success", False) for r in results)
        if all_ok and self.overlay:
            self.overlay.set_success(results[-1].get("message", "Done"))

        return results
