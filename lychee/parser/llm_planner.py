"""Smart LLM Workflow Planner — converts high-level natural language requests into multi-step action plans.

Capabilities:
- Translates conversational human requests (e.g., 'start video of one shot OOPs using java on youtube')
  into discrete executable Intent sequences.
- Supports Groq API (Llama-3.3-70b / Llama-3.1-8b) with structured JSON function planning.
- Built-in Generalized Semantic Reasoning Engine that handles arbitrary web platforms,
  search topics, media playback, coding, notes, and application workflows with ZERO API key required.

Usage:
    planner = LLMPlanner()
    intents = planner.plan("start video of one shot OOPs using java on youtube")
    # Returns [Intent(Action.OPEN_APP, target="chrome"),
    #          Intent(Action.NAVIGATE, target="https://www.youtube.com/results?search_query=one+shot+OOPs+using+java")]
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.parse
from typing import Any

from lychee.config import GROQ_CHAT_MODEL
from lychee.executor.app_registry import _ALIAS_MAP, resolve, UnknownAppError
from lychee.parser.intent import Action, Intent

logger = logging.getLogger(__name__)

# Available Actions for LLM Plan
VALID_ACTIONS = {
    "open_app": Action.OPEN_APP,
    "close_app": Action.CLOSE_APP,
    "navigate": Action.NAVIGATE,
    "type_text": Action.TYPE_TEXT,
    "click": Action.CLICK,
    "minimize": Action.MINIMIZE,
    "maximize": Action.MAXIMIZE,
    "save": Action.SAVE,
}


SYSTEM_PROMPT = """You are Lychee AI Desktop Automation Planner.
Your job is to convert natural language human user requests into an optimal, ordered list of desktop automation actions.
You are aware of the current desktop state (active application, platform, and recent actions).

Available actions:
- open_app: {"action": "open_app", "target": "<app_name (e.g. chrome, notepad, vscode, calculator, spotify, paint, explorer, edge)>"}
- close_app: {"action": "close_app", "target": "<app_name or empty string to close active window>"}
- navigate: {"action": "navigate", "target": "<full url including https://>"}
- type_text: {"action": "type_text", "parameters": {"text": "<text to type>", "press_enter": true/false}}
- click: {"action": "click", "target": "<button or element name (e.g. send, submit, search, ok, cancel)>"}
- minimize: {"action": "minimize", "target": "<app_name or empty>"}
- maximize: {"action": "maximize", "target": "<app_name or empty>"}
- save: {"action": "save"}

Rules:
1. When user asks to write or take notes and NO text editor is open:
   - step 1: {"action": "open_app", "target": "notepad"}
   - step 2: {"action": "type_text", "parameters": {"text": "Notes on <topic>:\n"}}
2. When a text editor (e.g. notepad, vscode) is ALREADY active or the user was previously writing/typing:
   - If the user speaks sentences to write/dictate (e.g. "my name is snehi", "i am pursuing b.tech", "i live in ahmedabad", "also add my email", "write that I love coding"):
     Output: {"plan": [{"action": "type_text", "parameters": {"text": " <text_spoken>\n", "press_enter": false}}]}
     DO NOT open Chrome or search Google! Continue typing into the active text editor.
3. When user asks to play/watch a video on YouTube (e.g. "start video of one shot OOPs using java on youtube"):
   - open_app: chrome
   - navigate: https://www.youtube.com/results?search_query=<url_encoded_query>
4. When user asks to search on Google or look up anything on the web:
   - open_app: chrome
   - navigate: https://www.google.com/search?q=<url_encoded_query>
5. If the user mentions writing/typing into 'the text box', 'the prompt box', 'the search bar',
   'the input field', 'the input box', or similar, this means TYPE_TEXT into the currently focused
   element — do NOT interpret this as a search query or navigation. Strip the location phrase and
   use the remaining text as the content to type.
   Output: {"plan": [{"action": "type_text", "parameters": {"text": "<content>", "press_enter": false}}]}
6. When the user asks to send, submit, press enter, or click a button (e.g. "press enter", "send", "submit", "send button", "click send", "click submit"):
   Output: {"plan": [{"action": "type_text", "parameters": {"key": "{ENTER}", "key_name": "Enter"}}]}
   DO NOT search Google or open a new browser tab!
7. Output STRICT JSON format only:
   {"plan": [{"action": "...", "target": "...", "parameters": {...}}]}
"""


class LLMPlanner:
    """Intelligent workflow planner decomposing high-level instructions into Action sequences."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._groq_client = None

        if self.api_key:
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=self.api_key)
                logger.info("Groq LLM Planner initialized with Llama-3.3-70B.")
            except Exception as exc:
                logger.debug("Could not initialize Groq client: %s", exc)

    def plan(self, user_prompt: str, context: Any | None = None) -> list[Intent]:
        """Convert any human user request into an ordered sequence of Intent objects.

        Args:
            user_prompt: Natural language user instruction.
            context: Optional SessionContext containing desktop state.

        Returns:
            List of Intent objects ready for execution.
        """
        raw = user_prompt.strip()
        if not raw:
            return []

        # 1. Try Groq Cloud LLM (if configured)
        if self._groq_client:
            try:
                llm_intents = self._call_groq_llm(raw, context=context)
                if llm_intents:
                    return llm_intents
            except Exception as exc:
                logger.warning("LLM API call failed (%s), using Semantic Reasoning Engine.", exc)

        # 2. Universal Semantic Reasoning Engine (Handles ANY query with zero API key)
        return self._semantic_reasoning(raw, context=context)

    def _call_groq_llm(self, text: str, context: Any | None = None) -> list[Intent] | None:
        """Query Groq model with structured JSON response format."""
        system_content = SYSTEM_PROMPT
        if context and hasattr(context, "get_summary"):
            system_content += f"\n\n[Current Desktop State: {context.get_summary()}]"

        completion = self._groq_client.chat.completions.create(
            model=GROQ_CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": text},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=800,
        )
        content = completion.choices[0].message.content
        if not content:
            return None

        data = json.loads(content)
        plan_list = data.get("plan", [])
        if not isinstance(plan_list, list):
            return None

        intents = []
        for step in plan_list:
            action_str = step.get("action", "").lower()
            action_enum = VALID_ACTIONS.get(action_str)
            if not action_enum:
                continue

            target = step.get("target", "")
            params = step.get("parameters", {})
            if not isinstance(params, dict):
                params = {}
            if action_enum == Action.NAVIGATE and "url" not in params and target:
                params["url"] = target
            if action_enum == Action.OPEN_APP and "app" not in params and target:
                params["app"] = target

            intents.append(Intent(action=action_enum, target=target, parameters=params, raw_text=text))

        return intents if intents else None

    def _semantic_reasoning(self, raw: str, context: Any | None = None) -> list[Intent]:
        """Universal Semantic Rule Engine — decomposes any query into workflows."""
        lower = raw.lower().strip()

        # Step 0: Check RuleParser first for direct interactive actions (media, scroll, tabs, select, app controls)
        from lychee.parser.rule_parser import RuleParser
        rp_intent = RuleParser()._parse_single_command(raw)
        if rp_intent and rp_intent.action in (
            Action.MEDIA_CONTROL, Action.SELECT_RESULT, Action.SCROLL,
            Action.NEW_TAB, Action.CLOSE_TAB, Action.SAVE,
            Action.MINIMIZE, Action.MAXIMIZE, Action.CLOSE_APP, Action.TYPE_TEXT,
            Action.CLICK
        ):
            return [rp_intent]

        # Step 0.5: If text editor is active and user is speaking sentences, continue typing!
        if context and hasattr(context, "is_text_editor_active") and context.is_text_editor_active():
            # Check if this is an explicit command to open a different app or web search
            is_explicit_app = any(app in lower for app in ("chrome", "calculator", "spotify", "vscode", "explorer", "paint")) and any(w in lower for w in ("open", "launch", "start"))
            is_youtube_cmd = "youtube" in lower and any(w in lower for w in ("play", "start", "watch"))
            if not is_explicit_app and not is_youtube_cmd:
                # Strip leading filler words like "also", "and", "further"
                clean_dictation = re.sub(r"^(?:also\s+(?:write|type|add)?|and\s+(?:write|type|add)?|write\s+(?:that|further)?|type\s+(?:that|further)?|add\s+(?:that)?)\s*", "", raw, flags=re.IGNORECASE).strip()
                if clean_dictation:
                    return [Intent(action=Action.TYPE_TEXT, target=getattr(context, "active_app", "notepad"), parameters={"text": f" {clean_dictation}\n"}, raw_text=raw)]

        # ─── Pattern 1: Spotify / Music Playback ───────────────────────────
        if "spotify" in lower:
            m = re.search(r"(?:play|listen\s+to|open|search)\s+(.+?)(?:\s+on\s+spotify)?$", lower)
            return [
                Intent(action=Action.OPEN_APP, target="spotify", raw_text=raw),
            ]

        # ─── Pattern 2: Interactive Video / Link Selection ─────────────────
        # e.g., 'play the second video on the screen', 'click 1st link', 'play video 2'
        ordinal_words = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                         "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th")
        if (any(ord_w in lower for ord_w in ordinal_words) or re.search(r"\b(?:number|#)\s*\d+\b", lower)) and any(kw in lower for kw in ("video", "link", "result", "one", "song", "item")):
            from lychee.parser.rule_parser import RuleParser
            rp_intent = RuleParser()._parse_single_command(raw)
            if rp_intent and rp_intent.action == Action.SELECT_RESULT:
                return [rp_intent]

        # Case: Named video on current page (e.g. 'play the video named Java tutorial for beginners')
        if any(k in lower for k in ("named", "titled", "called")) and "video" in lower:
            from lychee.parser.rule_parser import RuleParser
            rp_intent = RuleParser()._parse_single_command(raw)
            if rp_intent:
                return [rp_intent]

        # ─── Pattern 3: YouTube / Video & Media Playback ───────────────────
        # Matches ANY query referencing YouTube, videos, watching, playing, trailers, etc.
        if "youtube" in lower or "video" in lower or "watch" in lower or "trailer" in lower:
            # Strip platform keywords and action prefixes to isolate pure query
            query = re.sub(r"\s+(?:on|in|from)\s+you\s*tube\b.*$", "", raw, flags=re.IGNORECASE)
            query = re.sub(r"\byou\s*tube\b", "", query, flags=re.IGNORECASE)
            query = re.sub(r"^(?:start|play|watch|stream|listen\s+to|search\s+for|search|find|show\s+me|open)\s+", "", query, flags=re.IGNORECASE)
            query = re.sub(r"^(?:short\s+)?video\s+(?:of|about|for|on)\s+", "", query, flags=re.IGNORECASE)
            query = re.sub(r"^video\s+", "", query, flags=re.IGNORECASE)
            query = query.strip()

            if not query:
                query = raw.strip()

            encoded_query = urllib.parse.quote_plus(query)
            yt_url = f"https://www.youtube.com/results?search_query={encoded_query}"
            return [
                Intent(action=Action.OPEN_APP, target="chrome", raw_text=raw),
                Intent(action=Action.NAVIGATE, target=yt_url, parameters={"url": yt_url, "query": query}, raw_text=raw),
            ]

        # ─── Pattern 3: Web Search & Information Retrieval ─────────────────
        # Matches search requests, questions ('who is', 'what is', 'how to', 'search for')
        if any(lower.startswith(k) for k in ("search", "google", "look up", "find", "what is", "who is", "how to", "tell me about", "where is")):
            query = re.sub(r"^(?:search\s+(?:for\s+)?|google\s+|look\s+up\s+|find\s+|what\s+is\s+|who\s+is\s+|how\s+to\s+|tell\s+me\s+about\s+|where\s+is\s+)", "", raw, flags=re.IGNORECASE)
            query = re.sub(r"\s+(?:on|in)\s+google$", "", query, flags=re.IGNORECASE).strip()

            if not query:
                query = raw.strip()

            encoded = urllib.parse.quote_plus(query)
            search_url = f"https://www.google.com/search?q={encoded}"
            return [
                Intent(action=Action.OPEN_APP, target="chrome", raw_text=raw),
                Intent(action=Action.NAVIGATE, target=search_url, parameters={"url": search_url, "query": query}, raw_text=raw),
            ]

        # ─── Pattern 4: Notes / Text Writing Workflow ──────────────────────
        # e.g., 'open notepad and write meeting notes', 'take notes on X'
        notes_match = re.search(
            r"(?:take\s+notes\s+(?:on|about)?|write\s+down|create\s+(?:a\s+)?note\s+(?:on|about)?)\s+(.+)$",
            raw,
            re.IGNORECASE
        )
        if notes_match:
            text_to_write = notes_match.group(1).strip()
            return [
                Intent(action=Action.OPEN_APP, target="notepad", raw_text=raw),
                Intent(action=Action.TYPE_TEXT, target="notepad", parameters={"text": f"Notes on {text_to_write}:\n"}, raw_text=raw),
            ]

        # ─── Pattern 5: Coding / Programming Workflow ──────────────────────
        # e.g., 'open vscode to code', 'start coding in vs code'
        if "vscode" in lower or "vs code" in lower or "visual studio" in lower:
            return [
                Intent(action=Action.OPEN_APP, target="vscode", raw_text=raw),
            ]

        # ─── Pattern 6: Direct App Launch ──────────────────────────────────
        for alias in _ALIAS_MAP.keys():
            if alias in lower and ("open" in lower or "launch" in lower or "start" in lower or lower.strip() == alias):
                return [Intent(action=Action.OPEN_APP, target=alias, raw_text=raw)]

        # ─── Pattern 7: Direct App Close ───────────────────────────────────
        if "close" in lower or "exit" in lower or "quit" in lower or "kill" in lower:
            for alias in _ALIAS_MAP.keys():
                if alias in lower:
                    return [Intent(action=Action.CLOSE_APP, target=alias, raw_text=raw)]
            return [Intent(action=Action.CLOSE_APP, target="", raw_text=raw)]

        # ─── Safety Net: Detect "text box" / "prompt box" / "search bar" mentions ──
        # If the command mentions a UI input target, treat as TYPE_TEXT, not search.
        _UI_INPUT_KEYWORDS = ("text box", "textbox", "prompt box", "search bar", "input field", "input box")
        if any(kw in lower for kw in _UI_INPUT_KEYWORDS):
            # Strip the location phrase and any leading write/type verb
            text_content = lower
            for kw in _UI_INPUT_KEYWORDS:
                text_content = text_content.replace(kw, "")
            text_content = re.sub(
                r"^\s*(?:in(?:to)?|on)\s+(?:the|this|that|a)\s*", "", text_content, flags=re.IGNORECASE
            ).strip()
            text_content = re.sub(
                r"^(?:write|type|enter|input|say|dictate|put)\s+", "", text_content, flags=re.IGNORECASE
            ).strip()
            # Also strip trailing prepositions left over
            text_content = re.sub(r"\s+(?:in(?:to)?|on)\s+(?:the|this|that|a)?\s*$", "", text_content).strip()
            if text_content:
                # Use original casing from raw input where possible
                raw_content = raw
                for kw in _UI_INPUT_KEYWORDS:
                    raw_content = re.sub(re.escape(kw), "", raw_content, flags=re.IGNORECASE)
                raw_content = re.sub(
                    r"^\s*(?:in(?:to)?|on)\s+(?:the|this|that|a)\s*", "", raw_content, flags=re.IGNORECASE
                ).strip()
                raw_content = re.sub(
                    r"^(?:write|type|enter|input|say|dictate|put)\s+", "", raw_content, flags=re.IGNORECASE
                ).strip()
                raw_content = re.sub(r"\s+(?:in(?:to)?|on)\s+(?:the|this|that|a)?\s*$", "", raw_content).strip()
                return [Intent(action=Action.TYPE_TEXT, parameters={"text": raw_content or text_content}, raw_text=raw)]

        # ─── Safety Net: Send, submit, press enter, click button ───────────
        if any(lower == kw or lower.startswith(kw + " ") or lower.endswith(" " + kw) for kw in ("send", "submit", "press enter", "hit enter", "send button", "click send", "send message")):
            return [Intent(action=Action.TYPE_TEXT, parameters={"key": "{ENTER}", "key_name": "Enter"}, raw_text=raw)]

        # ─── Fallback: Google Search whatever the user said ────────────────
        encoded = urllib.parse.quote_plus(raw)
        search_url = f"https://www.google.com/search?q={encoded}"
        return [
            Intent(action=Action.OPEN_APP, target="chrome", raw_text=raw),
            Intent(action=Action.NAVIGATE, target=search_url, parameters={"url": search_url, "query": raw}, raw_text=raw),
        ]
