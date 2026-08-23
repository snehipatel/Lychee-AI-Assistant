"""Lychee — AI Desktop Automation Assistant.

Entry point supporting advanced speech recognition, smart LLM workflow planning,
conversational Q&A with voice output, and a standalone floating cute 🍒 Lychee companion.

Usage:
    python main.py              # Voice mode (default) — speak commands
    python main.py --text       # Text mode — type commands
    python main.py --no-overlay # Run without floating companion
    python main.py --no-tts     # Run without voice output
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import uuid

from lychee.config import (
    CONVERSATION_HISTORY_SIZE,
    GROQ_API_KEY,
    GROQ_CHAT_MODEL,
    TTS_RATE,
    TTS_VOICE_GENDER,
    TTS_VOLUME,
)
from lychee.core.conversation import ConversationEngine
from lychee.core.pipeline import Pipeline
from lychee.executor.uia_executor import UIAExecutor
from lychee.input.speech_engine import SpeechEngine
from lychee.output.tts_engine import TTSEngine
from lychee.parser.smart_parser import SmartParser
from lychee.ui.floating_widget import FloatingWidget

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

# ─── Logging Setup ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("lychee")


# ─── Session ──────────────────────────────────────────────────────────────────

SESSION_ID = str(uuid.uuid4())


def main() -> None:
    """Run Lychee in the selected input mode."""
    arg_parser = argparse.ArgumentParser(description="Lychee — AI Desktop Automation Assistant")
    arg_parser.add_argument(
        "--mode", "-m",
        choices=["voice", "text"],
        default="voice",
        help="Input mode: 'voice' (default) or 'text'",
    )
    arg_parser.add_argument(
        "--text", "-t",
        action="store_true",
        help="Shorthand for --mode text",
    )
    arg_parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the floating desktop mascot",
    )
    arg_parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable voice output (text-to-speech)",
    )
    arg_parser.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Always listen to all speech without requiring 'Hey Lychee' in standby",
    )
    args = arg_parser.parse_args()

    mode = "text" if args.text else args.mode
    require_wake = not args.no_wake_word

    _print_banner(mode, require_wake_word=require_wake)

    # ─── Initialize Components ────────────────────────────────────────
    executor = UIAExecutor()
    parser = SmartParser()

    # Text-to-Speech engine (Lychee's voice)
    tts = None
    if not args.no_tts:
        try:
            tts = TTSEngine(
                rate=TTS_RATE,
                volume=TTS_VOLUME,
                voice_gender=TTS_VOICE_GENDER,
            )
        except Exception as e:
            logger.warning("Could not initialize TTS engine: %s", e)

    # Conversational AI brain
    conversation = ConversationEngine(
        api_key=GROQ_API_KEY,
        model=GROQ_CHAT_MODEL,
        max_history=CONVERSATION_HISTORY_SIZE,
    )

    # Launch pure floating desktop mascot (cute single lychee on transparent canvas)
    overlay = None
    if not args.no_overlay:
        try:
            overlay = FloatingWidget()
            overlay.start()
        except Exception as e:
            logger.warning("Could not launch floating widget: %s", e)

    pipeline = Pipeline(
        parser=parser,
        executor=executor,
        conversation=conversation,
        tts=tts,
        overlay=overlay,
        session_id=SESSION_ID,
    )

    # ─── Startup Greeting ─────────────────────────────────────────────
    if tts:
        tts.speak("Hi! I'm Lychee, your AI assistant. How can I help you?")

    try:
        if mode == "voice":
            _run_voice_mode(pipeline, overlay, tts, require_wake_word=require_wake)
        else:
            _run_text_mode(pipeline)
    finally:
        if overlay:
            overlay.stop()
        if tts:
            tts.shutdown()


def _print_banner(mode: str, require_wake_word: bool = True) -> None:
    """Print the startup banner."""
    mode_icon = "🎤" if mode == "voice" else "⌨️"
    wake_status = "'Hey Lychee' in Standby (5s Direct Response Window for follow-ups)" if require_wake_word else "Always Listening"
    print()
    print("  🍒 Lychee — Smart AI Desktop Assistant")
    print(f"  Session: {SESSION_ID[:8]}...")
    print(f"  Mode: {mode_icon} {mode.capitalize()}")
    print("  🧠 Conversational AI: Active (ChatGPT-style follow-up engagement)")
    print("  🔊 Voice Output: Active (Female SAPI5 Voice)")
    print(f"  🔔 Wake Word: {wake_status}")
    print("  Companion: 🍒 Cute Single Lychee Active on Bottom-Right (Click mascot to Mute/Unmute Mic)")
    print()


# ─── Voice Mode ──────────────────────────────────────────────────────────────

# Words that should terminate the program when spoken
_QUIT_WORDS = frozenset({
    "quit", "exit", "bye", "goodbye", "bye bye", "bye-bye",
    "stop listening", "shutdown", "shut down", "terminate",
    "close lychee", "quit lychee", "exit lychee",
})


def _run_voice_mode(
    pipeline: Pipeline,
    overlay: FloatingWidget | None = None,
    tts: TTSEngine | None = None,
    require_wake_word: bool = True,
) -> None:
    """Run with Groq Whisper, ChatGPT-style follow-up questions, and 5-second response window."""
    engine = SpeechEngine(require_wake_word=require_wake_word)
    exec_lock = threading.Lock()
    stop_event = threading.Event()

    def on_followup_opened(duration: float) -> None:
        if overlay:
            overlay.set_listening()  # 🟢 GREEN: Listening for reply
        print(f"\n  💬 Listening for your reply ({duration:.0f}s window — speak directly)...", flush=True)

    def on_followup_closed() -> None:
        if overlay:
            overlay.set_not_listening()  # 🟡 YELLOW: Standby (not actively listening)
        print("\n  🎤 Standby: say 'Hey Lychee' to continue...", flush=True)

    engine.on_followup_opened = on_followup_opened
    engine.on_followup_closed = on_followup_closed

    # When TTS speaks, show BLUE working state; when finished, open 5s GREEN listening window!
    if tts:
        def on_tts_started() -> None:
            if overlay:
                overlay.set_working("Speaking...")  # 🔵 BLUE: Working / Speaking

        def on_tts_finished() -> None:
            if not stop_event.is_set() and not engine.is_muted:
                engine.open_followup_window(duration_seconds=5.0)

        tts.on_speech_started = on_tts_started
        tts.on_speech_finished = on_tts_finished

    def on_command(text: str) -> None:
        """Called when user speaks a command, question, or follow-up response."""
        if not text:
            return

        # Check for quit words BEFORE sending through pipeline
        if text.strip().lower() in _QUIT_WORDS:
            print(f"\n  🎤 Heard: {text!r}")
            print("\n  👋 Goodbye!")
            if tts:
                tts.speak("Goodbye! See you later!")
            stop_event.set()
            return

        with exec_lock:
            print(f"\n  🎤 Heard: {text!r}")
            if overlay:
                overlay.set_working("Working on command...")  # 🔵 BLUE: Working on command
            engine.close_followup_window()
            results = pipeline.execute_command(text)
            for r in results:
                if r.get("action") == "answer_question":
                    # Q&A answers are already printed by pipeline
                    pass
                else:
                    status = "✓" if r.get("success", False) else "✗"
                    print(f"  {status} {r.get('message', '')} ({r.get('duration_ms', 0):.0f}ms)")

                # Check if the pipeline returned a quit intent result
                if r.get("action") == "close_app" and r.get("target") == "lychee":
                    stop_event.set()
                    return

            # If TTS is disabled, open follow-up window directly
            if not tts:
                engine.open_followup_window(duration_seconds=5.0)

    def on_wake() -> None:
        """Called when wake word is detected (before command is processed)."""
        if overlay:
            overlay.set_listening()  # 🟢 GREEN: Awake and actively listening

    def on_toggle_mute() -> None:
        """Triggered when the user clicks the floating Lychee mascot to mute/unmute the mic."""
        new_muted = engine.toggle_mute()
        if overlay:
            overlay.set_muted(new_muted)
        if new_muted:
            print("\n  🔇 Microphone is OFF (Muted). Click the Lychee to turn it back ON.", flush=True)
            if tts:
                tts.speak("Microphone muted.")
        else:
            print("\n  🎤 Microphone is ON (Listening...). Click the Lychee to turn it OFF.", flush=True)
            if tts:
                tts.speak("I'm listening.")

    engine.on_command = on_command
    engine.on_wake = on_wake
    if overlay:
        overlay.on_toggle_mute = on_toggle_mute
        engine.on_audio_level = overlay.update_audio_level

    try:
        engine.start()
        print("  🎤 Listening for 'Hey Lychee' in Standby...")
        print("  🍒 Click the Lychee mascot anytime to MUTE / UNMUTE the microphone!")
        print("  💬 ChatGPT Follow-up Mode: 5-second response window opens after Lychee speaks.")
        print("  💡 Ask a Question: 'Hey Lychee, what is recursion?'")
        print("  💡 Give a Task:    'Hey Lychee, open notepad and write notes'")
        print()

        # Wait for stop signal from voice command OR keyboard interrupt
        while engine.is_running and not stop_event.is_set():
            try:
                # Check for typed quit commands too (non-blocking wait)
                if stop_event.wait(timeout=0.5):
                    break
            except (EOFError, KeyboardInterrupt):
                break

    except Exception as e:
        print(f"\n  ⚠ Voice error: {e}")
        print("  Falling back to text mode...\n")
        _run_text_mode(pipeline)
        return
    finally:
        engine.stop()
        if not stop_event.is_set():
            print("\n  Goodbye!")


# ─── Text Mode ───────────────────────────────────────────────────────────────

def _run_text_mode(pipeline: Pipeline) -> None:
    """Run with text input (no wake word needed)."""
    print("  Type any command or question, 'help' for examples, 'quit' to exit.\n")

    while True:
        try:
            raw = input("  lychee> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            if pipeline.tts:
                pipeline.tts.speak("Goodbye! See you later!")
            print("  Goodbye!")
            break

        if raw.lower() == "help":
            _print_help()
            continue

        results = pipeline.execute_command(raw)
        for r in results:
            if r.get("action") == "answer_question":
                # Q&A answers are already printed by pipeline
                pass
            else:
                status = "✓" if r.get("success", False) else "✗"
                print(f"  {status} {r.get('message', '')} ({r.get('duration_ms', 0):.0f}ms)")


def _print_help() -> None:
    """Print available commands and capabilities."""
    print("""
  🍒 Lychee Smart AI Assistant Capabilities:

    💬 Ask Questions (Lychee speaks the answer!):
        'What is recursion?'
        'Explain the difference between Java and Python'
        'Who invented the internet?'
        'Tell me about machine learning'
        'How does a neural network work?'

    ▶️  YouTube & Media:      'start video of one shot OOPs using java on youtube'
                            'play Bohemian Rhapsody on youtube'
                            'play lofi beats on spotify'
    🔍 Web Search:           'search for weather in mumbai on google'
    💻 Desktop Automation:   'open notepad and type hello world'
                            'open vs code'
                            'open calculator'
                            'close notepad' / 'close'
    🪟 Window Management:    'minimize chrome', 'maximize', 'save'
    ⚙️  System:               'help', 'quit' / 'exit'

  🎤 Voice Mode: Say 'Hey Lychee' to activate, then speak your command or question!
""")


if __name__ == "__main__":
    main()
