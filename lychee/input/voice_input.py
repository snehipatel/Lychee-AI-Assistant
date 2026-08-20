"""Voice input handler using Vosk with Computer Vocabulary Grammar and real-time streaming.

Features:
- Restricted Computer & OS Vocabulary Grammar injected directly into Vosk KaldiRecognizer
  for maximum recognition accuracy on commands, applications, and web domains.
- Zero-latency continuous streaming into Kaldi acoustic engine (never cuts off initial words like 'close' or 'open').
- Acoustic post-processing & normalizer for common misheard computer terms.
- Repetition / hallucination loop filter.

Usage:
    voice = VoiceInput()
    voice.on_command = lambda text: print(f"Heard: {text}")
    voice.start()
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# Model paths — prefer medium model, fallback to small
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_MODEL_PATHS = [
    _PROJECT_ROOT / "data" / "vosk-model-en-us-0.22-lgraph",   # ~128MB, high accuracy
    _PROJECT_ROOT / "data" / "vosk-model-small-en-us-0.15",     # ~40MB, low accuracy
]

# Audio settings
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000  # ~0.25s chunks


# ─── Computer & Desktop Command Grammar ───────────────────────────────────────
# Vosk uses this grammar to strongly bias acoustic decoding towards computer
# actions, famous desktop apps, terminology, and websites.

COMPUTER_VOCABULARY = [
    # Action verbs & Command keywords
    "open", "launch", "start", "run", "close", "quit", "exit", "kill", "terminate",
    "go", "to", "goto", "navigate", "search", "for", "find", "google",
    "type", "write", "enter", "input", "press", "click", "select",
    "minimize", "maximize", "restore", "save", "help", "stop", "listening", "goodbye",
    "and", "then", "up", "the", "a", "an", "on", "in", "with", "please", "my",

    # Famous Windows & Desktop Applications
    "notepad", "note pad", "chrome", "google chrome", "edge", "microsoft edge", "browser",
    "vscode", "vs code", "visual studio code", "visual studio", "code",
    "calculator", "calc", "explorer", "file explorer", "files", "my computer",
    "terminal", "command prompt", "cmd", "powershell", "power shell",
    "paint", "ms paint", "task manager", "control panel", "settings",
    "vlc", "vlc player", "media player", "spotify", "music", "discord",
    "word", "ms word", "microsoft word", "excel", "ms excel", "microsoft excel",
    "powerpoint", "power point", "ppt", "microsoft powerpoint",
    "slack", "zoom", "teams", "microsoft teams", "telegram", "whatsapp", "steam",

    # Popular Websites & Web Domains
    "youtube", "youtube dot com", "youtube com", "google", "google dot com", "google com",
    "github", "github dot com", "github com", "chat gpt", "openai",
    "reddit", "reddit dot com", "wikipedia", "wikipedia org",
    "twitter", "x dot com", "linkedin", "instagram", "facebook", "amazon", "netflix",
    "gmail", "gmail com", "outlook", "yahoo", "stackoverflow", "weather",

    # Computer Terminology & UI Concepts
    "file", "folder", "directory", "document", "documents", "download", "downloads",
    "desktop", "window", "tab", "page", "screen", "url", "link", "web", "website", "internet",
    "computer", "system", "app", "application", "program", "software",
    "text", "audio", "video", "image", "picture", "pictures", "media", "script", "python",
    "dot", "slash", "dash", "underscore", "com", "org", "net", "edu", "io",

    # Numbers & Letters
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",

    # Unknown token fallback
    "[unk]"
]


class VoiceInputError(Exception):
    """Raised when voice input encounters an error."""


class VoiceInput:
    """Captures microphone audio and streams it directly to Vosk for real-time speech recognition."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.sample_rate = sample_rate
        self.on_command: Callable[[str], None] | None = None
        self.on_partial: Callable[[str], None] | None = None

        self._model_path = self._resolve_model_path(model_path)
        self._audio_queue: queue.Queue = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stream = None

        self._model = None
        self._recognizer = None

    def _resolve_model_path(self, explicit_path: str | Path | None) -> Path:
        """Find the best available Vosk model."""
        if explicit_path:
            p = Path(explicit_path)
            if p.exists():
                return p
            raise VoiceInputError(f"Specified model not found: {p}")

        for path in _MODEL_PATHS:
            if path.exists():
                return path

        raise VoiceInputError(
            "No Vosk model found. Download a model with:\n"
            "  python -c \"from lychee.input.voice_input import download_model; download_model()\""
        )

    def _init_vosk(self) -> None:
        """Initialize Vosk model and KaldiRecognizer with computer vocabulary grammar."""
        try:
            from vosk import Model, KaldiRecognizer, SetLogLevel
            SetLogLevel(-1)  # Suppress verbose Kaldi C++ engine logs
        except ImportError as exc:
            raise VoiceInputError("Vosk is not installed. Run: pip install vosk") from exc

        logger.info("Loading Vosk model from %s...", self._model_path)
        self._model = Model(str(self._model_path))

        # Inject comprehensive computer grammar to constrain decoding to computer words
        grammar_json = json.dumps(COMPUTER_VOCABULARY)
        self._recognizer = KaldiRecognizer(self._model, self.sample_rate, grammar_json)
        logger.info("Vosk initialized with %d computer vocabulary tokens.", len(COMPUTER_VOCABULARY))

    def start(self) -> None:
        """Start listening for voice commands."""
        if self._running:
            logger.warning("Voice input is already running.")
            return

        if self._model is None:
            self._init_vosk()

        try:
            import sounddevice as sd

            self._running = True
            self._thread = threading.Thread(target=self._recognition_loop, daemon=True)
            self._thread.start()

            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            )
            self._stream.start()
            logger.info("🎤 Voice input active and listening...")
        except Exception as exc:
            self._running = False
            raise VoiceInputError(f"Failed to start audio stream: {exc}") from exc

    def stop(self) -> None:
        """Stop listening for voice commands."""
        self._running = False

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

        logger.info("🎤 Voice input stopped.")

    @property
    def is_running(self) -> bool:
        return self._running

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("Audio status: %s", status)
        self._audio_queue.put(bytes(indata))

    def _recognition_loop(self) -> None:
        """Continuous streaming loop: feeds raw audio chunks directly to KaldiRecognizer."""
        while self._running:
            try:
                data = self._audio_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if self._recognizer.AcceptWaveform(data):
                # Complete utterance detected by Kaldi's acoustic endpoint detector
                result = json.loads(self._recognizer.Result())
                text = result.get("text", "").strip()
                self._handle_recognized_text(text)
            else:
                # Live partial result during speech
                partial = json.loads(self._recognizer.PartialResult())
                partial_text = partial.get("partial", "").strip()
                if partial_text and self.on_partial:
                    self.on_partial(self._normalize_computer_terms(partial_text))

    def _handle_recognized_text(self, text: str) -> None:
        """Post-process and dispatch recognized speech text."""
        if not text:
            return

        normalized = self._normalize_computer_terms(text)

        if self._is_valid_command(normalized):
            logger.info("Recognized command: %r", normalized)
            if self.on_command:
                self.on_command(normalized)

    @staticmethod
    def _normalize_computer_terms(text: str) -> str:
        """Acoustic normalizer for common misheard computer terminology."""
        s = text.lower().strip()

        # Remove [unk] artifacts
        s = s.replace("[unk]", "").strip()

        # Common phonetic misrecognitions for famous computer applications
        replacements = [
            # Notepad variations
            (r"\b(note\s*bag|notebag|not\s*bad|know\s*pad|know\s*bad|note\s*pad)\b", "notepad"),
            # Chrome variations
            (r"\b(crome|chrom|open\s*grown|google\s*chrom|google\s*crome)\b", "chrome"),
            # VS Code variations
            (r"\b(v\s*s\s*code|visual\s*studio)\b", "vs code"),
            # YouTube variations
            (r"\b(you\s*tube)\b", "youtube"),
            # ChatGPT
            (r"\b(chat\s*gpt)\b", "chatgpt"),
            # URL dots
            (r"\s*\bdot\s*com\b", ".com"),
            (r"\s*\bdot\s*org\b", ".org"),
            (r"\s*\bdot\s*net\b", ".net"),
            (r"\s*\bdot\s*io\b", ".io"),
        ]

        for pattern, repl in replacements:
            s = re.sub(pattern, repl, s)

        # Remove spaces before periods (e.g. 'youtube .com' -> 'youtube.com')
        s = re.sub(r"\s+\.", ".", s)

        # Normalize multiple spaces
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def _is_valid_command(text: str) -> bool:
        """Filter out background noise, single tokens, and repetition loops."""
        if len(text) < 2:
            return False

        # Filter repetition loops (e.g. 'not bad not bad not bad')
        words = text.split()
        if len(words) >= 4:
            unique_words = set(words)
            if len(unique_words) <= 2:
                return False

        noise_tokens = {
            "a", "ah", "uh", "um", "hmm", "huh", "oh", "eh",
            "the", "an", "and", "but", "or", "so", "it", "is",
            "i", "he", "she", "we", "they", "you", "me",
            "yes", "no", "yeah", "yep", "nope", "okay",
            "not bad", "hey", "hi", "hello", "unk"
        }
        if text.lower() in noise_tokens:
            return False

        return True


def download_model(model_name: str = "vosk-model-en-us-0.22-lgraph") -> Path:
    """Download a Vosk model if not already present."""
    import urllib.request
    import zipfile

    data_dir = _PROJECT_ROOT / "data"
    model_dir = data_dir / model_name
    zip_path = data_dir / f"{model_name}.zip"

    if model_dir.exists():
        return model_dir

    url = f"https://alphacephei.com/vosk/models/{model_name}.zip"
    print(f"Downloading {model_name}...")
    urllib.request.urlretrieve(url, str(zip_path))

    print("Extracting...")
    with zipfile.ZipFile(str(zip_path), "r") as z:
        z.extractall(str(data_dir))
    zip_path.unlink()

    return model_dir
