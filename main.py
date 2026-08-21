"""Lychee — AI Desktop Automation Assistant.

Entry point supporting advanced speech recognition, smart LLM workflow planning,
and a standalone floating cute 🍒 Lychee companion.

Usage:
    python main.py              # Voice mode (default) — speak commands
    python main.py --text       # Text mode — type commands
    python main.py --no-overlay # Run without floating companion
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import uuid

from lychee.core.pipeline import Pipeline
from lychee.executor.uia_executor import UIAExecutor
from lychee.input.speech_engine import SpeechEngine
from lychee.parser.smart_parser import SmartParser
from lychee.ui.floating_widget import FloatingWidget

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
    args = arg_parser.parse_args()

    mode = "text" if args.text else args.mode

    _print_banner(mode)

    executor = UIAExecutor()
    parser = SmartParser()

    # Launch pure floating desktop mascot (cute single lychee on transparent canvas)
    overlay = None
    if not args.no_overlay:
        try:
            overlay = FloatingWidget()
            overlay.start()
        except Exception as e:
            logger.warning("Could not launch floating widget: %s", e)

    pipeline = Pipeline(parser=parser, executor=executor, overlay=overlay, session_id=SESSION_ID)

    try:
        if mode == "voice":
            _run_voice_mode(pipeline, overlay)
        else:
            _run_text_mode(pipeline)
    finally:
        if overlay:
            overlay.stop()


def _print_banner(mode: str) -> None:
    """Print the startup banner."""
    mode_icon = "🎤" if mode == "voice" else "⌨️"
    print()
    print("  🍒 Lychee — Smart AI Desktop Assistant")
    print(f"  Session: {SESSION_ID[:8]}...")
    print(f"  Mode: {mode_icon} {mode.capitalize()}")
    print("  Companion: 🍒 Cute Single Lychee Active on Bottom-Right")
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
) -> None:
    """Run with high-accuracy Natural Language SpeechEngine."""
    engine = SpeechEngine()
    exec_lock = threading.Lock()
    stop_event = threading.Event()

    def on_command(text: str) -> None:
        """Called when user finishes speaking a sentence."""
        if not text:
            return

        # Check for quit words BEFORE sending through pipeline
        if text.strip().lower() in _QUIT_WORDS:
            print(f"\n  🎤 Heard: {text!r}")
            print("\n  👋 Goodbye!")
            stop_event.set()
            return

        with exec_lock:
            print(f"\n  🎤 Heard: {text!r}")
            results = pipeline.execute_command(text)
            for r in results:
                status = "✓" if r.get("success", False) else "✗"
                print(f"  {status} {r.get('message', '')} ({r.get('duration_ms', 0):.0f}ms)")

                # Check if the pipeline returned a quit intent result
                if r.get("action") == "close_app" and r.get("target") == "lychee":
                    stop_event.set()
                    return

            print("\n  🎤 Listening...", flush=True)

    engine.on_command = on_command

    try:
        engine.start()
        print("  🎤 Listening... (say 'quit', 'exit', or 'bye' to stop)")
        print("  💡 Try: 'start video of one shot OOPs using java on youtube'")
        print("  💡 Try: 'search for latest AI news on google and open notepad'")
        print("  💡 Try: 'open notepad', 'close notepad', 'open calculator'")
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
    """Run with text input."""
    print("  Type any command or query, 'help' for examples, 'quit' to exit.\n")

    while True:
        try:
            raw = input("  lychee> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            print("  Goodbye!")
            break

        if raw.lower() == "help":
            _print_help()
            continue

        results = pipeline.execute_command(raw)
        for r in results:
            status = "✓" if r.get("success", False) else "✗"
            print(f"  {status} {r.get('message', '')} ({r.get('duration_ms', 0):.0f}ms)")


def _print_help() -> None:
    """Print available commands and capabilities."""
    print("""
  🍒 Lychee Smart Assistant Capabilities:
    • YouTube & Media:      'start video of one shot OOPs using java on youtube'
                            'play Bohemian Rhapsody on youtube'
                            'play lofi beats on spotify'
    • Web Search:           'search for weather in mumbai on google'
                            'who is Alan Turing'
                            'find best restaurants near me'
    • Desktop Automation:   'open notepad and type hello world'
                            'open vs code'
                            'open calculator'
                            'close notepad' / 'notepad close' / 'close'
    • Window Management:    'minimize chrome', 'maximize', 'save'
    • System:               'help', 'quit' / 'exit'
""")


if __name__ == "__main__":
    main()
