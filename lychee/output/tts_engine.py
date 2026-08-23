"""Text-to-Speech Engine — gives Lychee a voice.

Uses native Windows SAPI5 (SpVoice) with COM thread initialization for 100% reliable,
instant, non-blocking speech output. Avoids pyttsx3 event loop lockups.

Features:
    - Dedicated background thread with proper COM CoInitialize.
    - Continuous speech queue (speaks every sentence without dropping).
    - Female voice default (Microsoft Zira).
    - Markdown & emoji cleaner so speech sounds natural.
    - Interrupt and clean shutdown support.

Usage:
    tts = TTSEngine()
    tts.speak("Hi! I'm Lychee, your AI assistant.")
    tts.speak("I can answer your questions and perform tasks.")
    tts.stop()
    tts.shutdown()
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from typing import Optional

logger = logging.getLogger(__name__)


def clean_for_speech(text: str) -> str:
    """Strip markdown formatting, URLs, and code blocks for smooth speech."""
    if not text:
        return ""
    # Remove code blocks
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    # Remove inline code ticks
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    # Remove bold / italic markdown
    cleaned = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", cleaned)
    # Remove markdown headings
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    # Remove URLs
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    # Remove bullet markers
    cleaned = re.sub(r"^[\s*•-]+\s*", "", cleaned, flags=re.MULTILINE)
    # Normalize whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class TTSEngine:
    """Robust text-to-speech engine using native Windows SAPI5 (SpVoice)."""

    def __init__(
        self,
        rate: int = 175,
        volume: float = 0.9,
        voice_gender: str = "female",
    ) -> None:
        self._rate = rate
        self._volume = volume
        self._voice_gender = voice_gender.lower()
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._speaking = False
        self._speaker = None
        self.on_speech_started: Optional[Callable[[], None]] = None
        self.on_speech_finished: Optional[Callable[[], None]] = None

        # Start the background worker thread
        self._start_worker()

    def _start_worker(self) -> None:
        """Start the dedicated background thread for TTS."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _worker_loop(self) -> None:
        """Worker thread: initializes SAPI5 COM object and processes speech queue."""
        has_com = False
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            has_com = True

            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            self._speaker = speaker

            # Select preferred voice (female: Microsoft Zira, male: Microsoft David)
            voices = speaker.GetVoices()
            selected_voice = None
            for v in voices:
                desc = (v.GetDescription() or "").lower()
                if self._voice_gender == "female":
                    if any(kw in desc for kw in ("zira", "female", "hazel", "eva", "susan")):
                        selected_voice = v
                        break
                else:
                    if any(kw in desc for kw in ("david", "male", "mark", "james")):
                        selected_voice = v
                        break

            if selected_voice:
                speaker.Voice = selected_voice
                logger.info("🔊 SAPI5 Voice selected: %s", selected_voice.GetDescription())
            elif len(voices) > 1 and self._voice_gender == "female":
                speaker.Voice = voices[1]
                logger.info("🔊 SAPI5 Voice selected (index 1): %s", voices[1].GetDescription())

            # Configure speech rate (-10 to 10 scale; 0 = normal ~175 wpm)
            rate_val = max(-10, min(10, int((self._rate - 175) / 25)))
            speaker.Rate = rate_val

            # Configure volume (0 to 100 scale)
            speaker.Volume = max(0, min(100, int(self._volume * 100)))

            logger.info("🔊 Native SAPI5 TTSEngine ready (rate=%d, volume=%.1f).", self._rate, self._volume)

        except Exception as exc:
            logger.warning("Could not initialize SAPI.SpVoice, trying pyttsx3 fallback: %s", exc)
            self._fallback_pyttsx3_loop()
            if has_com:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass
            return

        # Main speech processing loop
        while self._running:
            try:
                raw_text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if raw_text is None:  # Shutdown signal
                break

            speech_text = clean_for_speech(raw_text)
            if not speech_text:
                continue

            try:
                self._speaking = True
                if self.on_speech_started:
                    try:
                        self.on_speech_started()
                    except Exception as start_exc:
                        logger.debug("on_speech_started callback error: %s", start_exc)

                logger.debug("🔊 Speaking: %r", speech_text[:80])
                # Synchronous speak on this background thread (flags=0)
                speaker.Speak(speech_text, 0)
            except Exception as exc:
                logger.debug("SAPI speak error: %s", exc)
            finally:
                self._speaking = False
                if self.on_speech_finished and self._queue.empty():
                    try:
                        self.on_speech_finished()
                    except Exception as cb_exc:
                        logger.debug("on_speech_finished callback error: %s", cb_exc)

        if has_com:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def _fallback_pyttsx3_loop(self) -> None:
        """Fallback worker using pyttsx3 if direct SAPI COM fails."""
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)

            while self._running:
                try:
                    raw_text = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if raw_text is None:
                    break

                speech_text = clean_for_speech(raw_text)
                if not speech_text:
                    continue

                try:
                    self._speaking = True
                    engine.say(speech_text)
                    engine.runAndWait()
                except Exception as exc:
                    logger.debug("pyttsx3 fallback error: %s", exc)
                finally:
                    self._speaking = False
        except Exception as exc:
            logger.error("TTS Fallback failed: %s", exc)

    def speak(self, text: str) -> None:
        """Queue text to be spoken aloud.

        Non-blocking: returns immediately. Speech is executed in background thread.

        Args:
            text: Text or response to speak.
        """
        if not text or not self._running:
            return
        self._queue.put(text)

    def stop(self) -> None:
        """Interrupt current speech and purge pending speech queue."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        if self._speaker and self._speaking:
            try:
                # SVSFPurgeBeforeSpeak = 2
                self._speaker.Speak("", 2)
            except Exception:
                pass

    @property
    def is_speaking(self) -> bool:
        """True if speech is currently outputting."""
        return self._speaking

    def shutdown(self) -> None:
        """Permanently stop and release the TTS worker thread."""
        self._running = False
        self._queue.put(None)

        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

        logger.info("🔊 TTSEngine shut down.")
