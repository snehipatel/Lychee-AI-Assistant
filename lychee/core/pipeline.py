"""Pipeline Orchestrator — Smart routing between conversational Q&A and desktop automation.

The brain of Lychee's intelligence: determines whether the user is asking a QUESTION
(that should be answered by the LLM and spoken aloud) or giving a TASK (that should
be executed as desktop automation).

Routing Logic (in order of priority):
    1. Explicit task keywords → Desktop Automation
       - "open", "close", "launch", "start", "play", "search for", "navigate", "type"
       - "minimize", "maximize", "save", "scroll", "click", "new tab", "close tab"
    2. Question patterns → Conversational Q&A (LLM + TTS)
       - Starts with: who, what, when, where, why, how, which, can you explain, tell me, define
       - Ends with "?"
       - Contains: "explain", "describe", "meaning of", "difference between"
    3. Ambiguous → Try parser first, if it produces good intents → Task; otherwise → Question

Connects SmartParser, UIAExecutor, ConversationEngine, TTSEngine, SessionContext,
ActionLogger, and FloatingWidget HUD.
"""

from __future__ import annotations

import logging
import re
import sys
import time
import uuid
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

from lychee.core.context import SessionContext
from lychee.core.conversation import ConversationEngine
from lychee.executor.uia_executor import UIAExecutor
from lychee.logger.action_logger import ActionLogger
from lychee.output.tts_engine import TTSEngine
from lychee.parser.intent import Action, Intent
from lychee.parser.smart_parser import SmartParser

logger = logging.getLogger(__name__)


# ─── Intent Classification Patterns ──────────────────────────────────────────

# Keywords that STRONGLY indicate a desktop task (not a question)
_TASK_PREFIXES = (
    "open ", "close ", "launch ", "start ", "quit ", "exit ",
    "play ", "pause ", "stop ", "mute ", "unmute ",
    "search for ", "search ", "google ",
    "navigate ", "go to ", "visit ",
    "type ", "write ", "paste ",
    "minimize ", "maximize ", "save",
    "scroll ", "click ", "press ",
    "new tab", "close tab", "switch tab",
    "take notes", "take a note",
)

# Deeper task patterns (regex) — these override question detection
_TASK_PATTERNS = [
    re.compile(r"\b(?:open|close|launch|start|quit|exit)\b.+", re.IGNORECASE),
    re.compile(r"\b(?:play|watch|stream)\b.+(?:on\s+(?:youtube|spotify)|video)", re.IGNORECASE),
    re.compile(r"\b(?:search\s+for|google|look\s+up|find)\b.+(?:on\s+google)?", re.IGNORECASE),
    re.compile(r"\bgo\s+to\b\s+\S+\.\S+", re.IGNORECASE),  # "go to youtube.com"
    re.compile(r"\bopen\s+\S+\.\S+", re.IGNORECASE),  # "open google.com"
]

# Question starters that indicate conversational Q&A
_QUESTION_PREFIXES = (
    "what ", "what's ", "whats ",
    "who ", "who's ", "whos ",
    "when ", "when's ",
    "where ", "where's ",
    "why ", "why's ",
    "how ", "how's ",
    "which ",
    "is ", "are ", "was ", "were ", "will ", "would ", "could ", "should ", "can ", "do ", "does ", "did ",
    "explain ", "describe ", "define ",
    "tell me ", "teach me ",
    "what is ", "what are ", "what was ",
    "who is ", "who are ", "who was ",
    "how do ", "how does ", "how to ", "how can ",
    "why do ", "why does ", "why is ",
    "can you explain ", "can you tell me ",
    "give me ", "show me ",
)

# Question content patterns (regex)
_QUESTION_PATTERNS = [
    re.compile(r".*\?$"),  # Ends with question mark
    re.compile(r"\b(?:meaning|definition|difference\s+between|explain|describe)\b", re.IGNORECASE),
    re.compile(r"\b(?:what|who|how|why|when|where|which)\s+(?:is|are|was|were|do|does|did|can|could|should|would|will)\b", re.IGNORECASE),
]

# Conversational phrases that should go to Q&A
_CONVERSATIONAL_PHRASES = (
    "thank", "thanks", "good morning", "good evening", "good night",
    "how are you", "hello", "hi lychee", "hey lychee",
    "your name", "who are you", "what can you do",
    "nice", "awesome", "great", "cool", "ok", "okay",
    "bye", "goodbye", "see you",
    "i love you", "you're great", "you're awesome",
    "help me", "i need help",
    "remember", "do you remember",
    "joke", "tell me a joke", "fun fact",
)


class Pipeline:
    """End-to-end execution pipeline with smart question-vs-task routing.

    When the user speaks:
        - Questions → ConversationEngine (LLM) → TTSEngine (speaks the answer)
        - Tasks → SmartParser → UIAExecutor → TTSEngine (brief confirmation)
    """

    def __init__(
        self,
        parser: SmartParser | None = None,
        executor: UIAExecutor | None = None,
        conversation: ConversationEngine | None = None,
        tts: TTSEngine | None = None,
        overlay: Any | None = None,
        context: SessionContext | None = None,
        action_logger: ActionLogger | None = None,
        session_id: str | None = None,
    ) -> None:
        self.parser = parser or SmartParser()
        self.executor = executor or UIAExecutor()
        self.conversation = conversation or ConversationEngine()
        self.tts = tts or TTSEngine()
        self.overlay = overlay
        self.context = context or SessionContext()
        self.logger = action_logger or ActionLogger()
        self.session_id = session_id or str(uuid.uuid4())

    def execute_command(self, raw_text: str) -> list[dict[str, Any]]:
        """Smart router: determine if input is a question or task, then handle accordingly.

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

        # ─── Smart Classification ─────────────────────────────────────────
        intent_type = self._classify_intent(raw)

        if intent_type == "question":
            return self._handle_question(raw)
        else:
            return self._handle_task(raw)

    def _classify_intent(self, text: str) -> str:
        """Classify user input as 'question' (Q&A) or 'task' (desktop automation).

        Uses a priority-based classification:
            1. Check for explicit task keywords first (highest priority)
            2. Check for explicit question patterns
            3. Check for conversational phrases
            4. Default: try parser — if it gets good intents, it's a task; otherwise question

        Returns:
            'question' or 'task'
        """
        lower = text.lower().strip()

        # ── Priority 1: Explicit Task Keywords ────────────────────────────
        # These ALWAYS mean desktop automation, even if they look like questions
        # Example: "search for what is AI on google" → TASK (Google search)
        # Example: "play what is love on youtube" → TASK (YouTube play)
        for prefix in _TASK_PREFIXES:
            if lower.startswith(prefix):
                logger.debug("Classified as TASK (prefix: %r): %r", prefix, text[:50])
                return "task"

        # Check deeper task patterns
        for pattern in _TASK_PATTERNS:
            if pattern.match(lower):
                logger.debug("Classified as TASK (pattern match): %r", text[:50])
                return "task"

        # ── Priority 1.5: Desktop State Awareness (Text Editor / Dictation) ──
        if self.context and hasattr(self.context, "is_text_editor_active") and self.context.is_text_editor_active():
            # If user asks an explicit question (e.g. "what is recursion?", "who is...")
            is_explicit_q = any(lower.startswith(q) for q in ("what is ", "what are ", "who is ", "how to ", "how do ", "how does ", "why is ", "why do ", "explain ", "tell me about ", "describe ")) or lower.endswith("?")
            if is_explicit_q:
                return "question"

            # Check if this is an explicit command to open another app
            is_other_app = any(app in lower for app in ("chrome", "calculator", "spotify", "explorer", "paint", "browser")) and any(w in lower for w in ("open", "launch", "start"))
            is_youtube_cmd = "youtube" in lower and any(w in lower for w in ("play", "start", "watch"))
            if not is_other_app and not is_youtube_cmd:
                # User is continuing to type/dictate text into the open text editor!
                logger.debug("Classified as TASK (Dictation into active text editor): %r", text[:50])
                return "task"

        # ── Priority 2: Explicit Question Patterns ────────────────────────
        for prefix in _QUESTION_PREFIXES:
            if lower.startswith(prefix):
                logger.debug("Classified as QUESTION (prefix: %r): %r", prefix, text[:50])
                return "question"

        for pattern in _QUESTION_PATTERNS:
            if pattern.search(lower):
                logger.debug("Classified as QUESTION (pattern match): %r", text[:50])
                return "question"

        # ── Priority 3: Conversational Phrases ────────────────────────────
        for phrase in _CONVERSATIONAL_PHRASES:
            if phrase in lower:
                logger.debug("Classified as QUESTION (conversational): %r", text[:50])
                return "question"

        # ── Priority 4: Ambiguous — Let Parser Decide ─────────────────────
        try:
            test_intents = self.parser.parse(text, context=self.context)
            if test_intents:
                # If parser returned a Navigate intent with a google search URL (fallback),
                # it means the parser didn't really understand it → treat as question
                if (len(test_intents) == 2
                    and test_intents[0].action == Action.OPEN_APP
                    and test_intents[1].action == Action.NAVIGATE
                    and "google.com/search" in (test_intents[1].target or "")):
                    logger.debug("Classified as QUESTION (parser fallback to Google search): %r", text[:50])
                    return "question"

                if all(i.action != Action.UNKNOWN for i in test_intents):
                    logger.debug("Classified as TASK (parser success): %r", text[:50])
                    return "task"
        except Exception:
            pass

        # Ultimate fallback: if nothing matched, treat as a question
        logger.debug("Classified as QUESTION (default fallback): %r", text[:50])
        return "question"

    def _handle_question(self, text: str) -> list[dict[str, Any]]:
        """Handle conversational Q&A: send to LLM, speak the answer.

        Args:
            text: The user's question.

        Returns:
            List with a single result dict containing the answer.
        """
        logger.info("🧠 Routing to Conversational AI: %r", text)

        if self.overlay:
            self.overlay.set_executing("Thinking...")

        # Get answer from ConversationEngine
        answer = self.conversation.ask(text)

        # Speak the answer
        if self.tts and answer:
            self.tts.speak(answer)

        # Log the Q&A interaction
        qa_intent = Intent(
            action=Action.ANSWER_QUESTION,
            target="conversation",
            parameters={"question": text, "answer": answer},
            raw_text=text,
        )
        self.logger.log_action(
            session_id=self.session_id,
            raw_text=text,
            intent=qa_intent,
            execution_result={"success": True, "message": answer},
            parser_type="conversation",
        )

        if self.overlay:
            self.overlay.set_success(f"💬 {answer[:60]}...")

        # Print the answer to console too
        print(f"\n  🧠 Lychee: {answer}")

        return [{"success": True, "action": "answer_question", "message": answer}]

    def _handle_task(self, raw: str) -> list[dict[str, Any]]:
        """Handle desktop automation tasks: parse → execute → speak confirmation.

        Args:
            raw: The user's task command.

        Returns:
            List of result dictionaries for each executed intent.
        """
        # 1. Parse into ordered Intent sequence (Rule, ML, or LLM Planner)
        intents: list[Intent] = self.parser.parse(raw, context=self.context)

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

            # Speak the error
            if self.tts:
                self.tts.speak("Sorry, I didn't understand that command. Could you try again?")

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

                # Speak the error
                if self.tts:
                    self.tts.speak(f"Sorry, that didn't work. {result.get('message', '')}")

                break

            time.sleep(0.25)  # Settle delay between compound actions

        # 3. Final status + voice confirmation
        all_ok = all(r.get("success", False) for r in results)
        if all_ok:
            if self.overlay:
                self.overlay.set_success(results[-1].get("message", "Done"))

            # Speak a brief confirmation
            if self.tts:
                last_msg = results[-1].get("message", "Done")
                self.tts.speak(f"Done! {last_msg}")

        return results
