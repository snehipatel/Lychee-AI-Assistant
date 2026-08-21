"""Pipeline Orchestrator — executes multi-step intent plans and handles feedback.

Connects the SmartParser (Rule + LLM) with the UIAExecutor, SessionContext, and FloatingWidget HUD.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from lychee.core.context import SessionContext
from lychee.executor.uia_executor import UIAExecutor
from lychee.parser.intent import Action, Intent
from lychee.parser.smart_parser import SmartParser

logger = logging.getLogger(__name__)


class Pipeline:
    """End-to-end execution pipeline for Lychee Assistant."""

    def __init__(
        self,
        parser: SmartParser | None = None,
        executor: UIAExecutor | None = None,
        overlay: Any | None = None,
        context: SessionContext | None = None,
    ) -> None:
        self.parser = parser or SmartParser()
        self.executor = executor or UIAExecutor()
        self.overlay = overlay
        self.context = context or SessionContext()

    def execute_command(self, raw_text: str) -> list[dict[str, Any]]:
        """Parse raw speech or text into action plan and execute all steps sequentially.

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

        # 1. Parse into ordered Intent sequence (Rule or LLM Planner)
        intents: list[Intent] = self.parser.parse(raw)

        if not intents:
            logger.warning("No intents generated for: %r", raw)
            if self.overlay:
                self.overlay.set_error("Could not understand command")
            return [{"success": False, "message": f"Could not understand: {raw!r}"}]

        results: list[dict[str, Any]] = []

        # 2. Execute each intent sequentially
        for i, intent in enumerate(intents):
            logger.info("Executing step %d/%d: %s", i + 1, len(intents), intent)

            if self.overlay:
                self.overlay.set_executing(intent.target or intent.action.value)

            result = self.executor.execute(intent)
            results.append(result)

            # Update session context after execution
            if result.get("success", False):
                self.context.update(intent)
            else:
                logger.error("Step failed: %s", result.get("message"))
                if self.overlay:
                    self.overlay.set_error(result.get("message", "Action failed"))
                break

            time.sleep(0.25)  # Settle delay between compound actions

        # 3. Final status
        all_ok = all(r.get("success", False) for r in results)
        if all_ok and self.overlay:
            self.overlay.set_success(results[-1].get("message", "Done"))

        return results
