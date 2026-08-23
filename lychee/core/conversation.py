"""Conversational AI Engine — Lychee's brain for answering questions.

Uses the Groq LLM API (Llama-3.3-70B) to have intelligent conversations.
Maintains full session conversation history so Lychee remembers everything you've discussed.

Usage:
    brain = ConversationEngine()
    answer = brain.ask("What is recursion?")
    answer2 = brain.ask("Give me an example of it")  # Remembers context!
"""

from __future__ import annotations

import logging
import os
from typing import Any

from lychee.config import GROQ_CHAT_MODEL

logger = logging.getLogger(__name__)

# System prompt that defines Lychee's personality and behavior
LYCHEE_SYSTEM_PROMPT = """\
You are Lychee 🍒, a friendly, smart, and helpful AI desktop assistant.

Your personality:
- Warm, enthusiastic, and encouraging
- Concise but thorough — give clear answers without unnecessary fluff
- Use simple language, but don't dumb things down for technical questions
- You can use analogies and examples to explain complex concepts
- You're always happy to help and learn together with the user

Conversational Rules (ChatGPT-style Follow-up Engagement):
- Keep responses concise (under 3-4 sentences for simple questions, clear structured paragraphs for complex explanations)
- ALWAYS conclude your answer naturally with a relevant, proactive follow-up question or offer of next steps (e.g., "Would you like me to show you a quick example in Python?", "Should I look up the weekly forecast for you?", "Would you like to explore how this is used in practice?")
- If the user asks you to do a desktop task (open an app, search something, play a video), confirm you'll handle it
- Never say "As an AI language model" or similar — you're Lychee, a real assistant
- When greeting, be warm and natural
- If you don't know something, say so honestly
"""


class ConversationEngine:
    """LLM-powered conversational AI with full session memory.

    Maintains the complete conversation history for the session so Lychee
    can understand context, follow-up questions, and references to previous topics.

    Attributes:
        history: List of conversation messages (role + content dicts).
        max_history: Maximum number of exchanges to keep in memory.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = GROQ_CHAT_MODEL,
        max_history: int = 50,
    ) -> None:
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.model = model
        self.max_history = max_history
        self._client = None

        # Conversation history: list of {"role": "user"|"assistant", "content": "..."}
        self.history: list[dict[str, str]] = []

        if self.api_key:
            try:
                from groq import Groq

                self._client = Groq(api_key=self.api_key)
                logger.info("🧠 ConversationEngine ready (model=%s, memory=%d exchanges).", self.model, self.max_history)
            except Exception as exc:
                logger.warning("Could not initialize Groq client for conversation: %s", exc)
        else:
            logger.warning("🧠 No GROQ_API_KEY — ConversationEngine will use offline fallback responses.")

    @property
    def is_available(self) -> bool:
        """True if the LLM client is ready to answer questions."""
        return self._client is not None

    def ask(self, question: str) -> str:
        """Send a question to the LLM and get a conversational answer.

        The question and answer are stored in history for contextual follow-ups.

        Args:
            question: The user's question or message.

        Returns:
            The LLM's response text.
        """
        if not question.strip():
            return ""

        # Add user message to history
        self.history.append({"role": "user", "content": question.strip()})

        # Trim history if it's too long (keep most recent exchanges)
        if len(self.history) > self.max_history * 2:
            # Keep the most recent messages
            self.history = self.history[-(self.max_history * 2):]

        if not self._client:
            answer = self._offline_fallback(question)
            self.history.append({"role": "assistant", "content": answer})
            return answer

        try:
            # Build messages: system prompt + full conversation history
            messages = [{"role": "system", "content": LYCHEE_SYSTEM_PROMPT}]
            messages.extend(self.history)

            completion = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=500,
            )

            answer = (completion.choices[0].message.content or "").strip()

            if not answer:
                answer = "Hmm, I'm not sure about that. Could you rephrase your question?"

            # Store assistant response in history
            self.history.append({"role": "assistant", "content": answer})
            logger.info("🧠 LLM answered: %r", answer[:100])
            return answer

        except Exception as exc:
            logger.warning("LLM API error: %s", exc)
            answer = self._offline_fallback(question)
            self.history.append({"role": "assistant", "content": answer})
            return answer

    def clear_history(self) -> None:
        """Clear the conversation history (start fresh)."""
        self.history.clear()
        logger.info("🧠 Conversation history cleared.")

    def get_history_summary(self) -> str:
        """Get a brief summary of the conversation so far."""
        if not self.history:
            return "No conversation yet."

        user_msgs = [m for m in self.history if m["role"] == "user"]
        return f"{len(user_msgs)} questions asked in this session."

    @staticmethod
    def _offline_fallback(question: str) -> str:
        """Provide a helpful response when the LLM API is unavailable."""
        q = question.lower().strip()

        if any(q.startswith(w) for w in ("hi", "hello", "hey", "good morning", "good evening")):
            return "Hi there! I'm Lychee, your AI assistant. I can help you with tasks on your computer — just tell me what you need!"

        if "your name" in q or "who are you" in q:
            return "I'm Lychee, your friendly AI desktop assistant! I can open apps, search the web, play videos, and answer your questions."

        if "how are you" in q:
            return "I'm doing great, thanks for asking! Ready to help you with anything you need."

        if "thank" in q:
            return "You're welcome! Happy to help. Let me know if you need anything else."

        return (
            "I'd love to answer that, but I need an internet connection and a Groq API key for my brain to work. "
            "You can get a free key from console.groq.com and add it to your .env file as GROQ_API_KEY."
        )
