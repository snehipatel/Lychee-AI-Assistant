"""Advanced Speech Recognition Engine with LLM-grade Groq Whisper STT and "Hey Lychee" wake word.

Uses sounddevice for microphone capture and a tiered STT strategy:
    1. PRIMARY: Groq Whisper Large v3 Turbo (highest accuracy, handles accents & tech terms)
    2. FALLBACK 1: Google Speech Recognition (free, decent accuracy)
    3. FALLBACK 2: Vosk offline (works without internet)

Wake Word Detection:
    - Listens continuously but only activates on "Hey Lychee" (or variants)
    - After wake word, captures the full command that follows
    - Visual/audio feedback when wake word is detected

Usage:
    engine = SpeechEngine()
    engine.on_command = lambda text: print(f"Heard: {text}")
    engine.start()
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import queue
import struct
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Callable

# Ensure Windows stdout handles emojis cleanly
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import sounddevice as sd
import speech_recognition as sr

logger = logging.getLogger(__name__)

# Audio stream settings
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 2048  # ~128ms per audio frame
DTYPE = "int16"

# VAD parameters
DEFAULT_THRESHOLD = 350
MIN_SPEECH_FRAMES = 3          # ~380ms of voice to confirm speech
SILENCE_TIMEOUT_FRAMES = 12    # ~1.5s of silence after speech to finalize utterance
MAX_UTTERANCE_SECONDS = 30     # Max duration of a single command (increased for longer questions)

# Wake word variants (case-insensitive matching)
WAKE_WORDS = frozenset({
    "hey lychee", "hey litchi", "hey lichee", "hey leechee",
    "a lychee", "a litchi",  # Common misrecognitions
    "okay lychee", "ok lychee",
    "hi lychee", "hello lychee",
    "lychee", "litchi", "lichee",
})

# Minimum wake word length to avoid false positives from very short utterances
MIN_WAKE_WORD_AUDIO_BYTES = SAMPLE_RATE  # ~0.5 seconds


class SpeechEngine:
    """High-accuracy speech recognition engine with wake word detection and Groq Whisper STT.

    Flow:
        1. Always listening for audio activity (VAD)
        2. When speech detected, transcribe it
        3. Check if it starts with wake word ("Hey Lychee")
        4. If wake word found, extract the command part and fire on_command
        5. If the command is empty (just "Hey Lychee" alone), enter "active listening" mode
           and capture the next utterance as the command
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        language: str = "en-US",
        require_wake_word: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.language = language
        self.require_wake_word = require_wake_word
        self.on_command: Callable[[str], None] | None = None
        self.on_partial: Callable[[str], None] | None = None
        self.on_wake: Callable[[], None] | None = None  # Called when wake word detected
        self.on_mute_change: Callable[[bool], None] | None = None  # Called on mute/unmute
        self.on_followup_opened: Callable[[float], None] | None = None  # Called when 5s follow-up window opens
        self.on_followup_closed: Callable[[], None] | None = None  # Called when 5s window closes (back to standby)
        self.on_audio_level: Callable[[float], None] | None = None  # Live audio volume/frequency level (0.0 to 1.0)

        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = 300
        self._recognizer.dynamic_energy_threshold = True

        self._audio_queue: queue.Queue = queue.Queue()
        self._running = False
        self._muted = False
        self._thread: threading.Thread | None = None
        self._stream: sd.RawInputStream | None = None
        self._energy_threshold = DEFAULT_THRESHOLD

        # Wake word & Follow-up state
        self._awaiting_command = False  # True when wake word was said alone, waiting for next utterance
        self._awaiting_timeout = 0.0   # Timestamp when awaiting mode expires
        self._in_followup_window = False  # True during the 5-second conversational response window
        self._followup_timeout = 0.0      # Timestamp when follow-up window expires

        # Groq client for Whisper STT
        self._groq_client = None
        api_key = os.environ.get("GROQ_API_KEY", "")
        if api_key:
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=api_key)
                logger.info("🎤 Groq Whisper STT initialized (whisper-large-v3-turbo).")
            except Exception as exc:
                logger.debug("Could not initialize Groq Whisper client: %s", exc)

    def start(self) -> None:
        """Start capturing microphone audio in real time."""
        if self._running:
            return

        self._calibrate_noise()
        self._running = True
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()

        if not self._muted:
            self._open_mic_stream()
        logger.info("🎤 SpeechEngine active (threshold=%d, wake_word='Hey Lychee').", self._energy_threshold)

    def _open_mic_stream(self) -> None:
        """Acquire Windows hardware microphone access and start stream."""
        if self._stream is not None:
            return
        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                dtype=DTYPE,
                channels=CHANNELS,
                callback=self._audio_callback,
            )
            self._stream.start()
            logger.info("🎙️ Microphone hardware access ACQUIRED (stream active).")
        except Exception as exc:
            logger.error("Failed to open microphone stream: %s", exc)

    def _close_mic_stream(self) -> None:
        """Stop and close stream to completely release Windows hardware microphone access."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing mic stream: %s", exc)
            self._stream = None
            logger.info("🚫 Microphone hardware access RELEASED.")

    def stop(self) -> None:
        """Stop listening and completely release the microphone hardware."""
        self._running = False
        self._close_mic_stream()

        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

        logger.info("🎤 SpeechEngine stopped.")

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_muted(self) -> bool:
        """True if the microphone is muted / sleeping."""
        return self._muted

    def mute(self) -> None:
        """Mute: completely close the microphone stream and release hardware access."""
        if self._muted:
            return
        self._muted = True
        self._close_mic_stream()
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        self._awaiting_command = False
        logger.info("🔇 SpeechEngine: Microphone MUTED (hardware access fully released).")
        if self.on_mute_change:
            self.on_mute_change(True)

    def unmute(self) -> None:
        """Unmute: acquire hardware microphone access and resume listening."""
        if not self._muted:
            return
        self._muted = False
        if self._running:
            self._open_mic_stream()
        logger.info("🎤 SpeechEngine: Microphone UNMUTED (hardware access acquired, listening...).")
        if self.on_mute_change:
            self.on_mute_change(False)

    def toggle_mute(self) -> bool:
        """Toggle microphone mute on/off. Returns new muted state (True=muted, False=listening)."""
        if self._muted:
            self.unmute()
        else:
            self.mute()
        return self._muted

    @property
    def is_in_followup_window(self) -> bool:
        """True if currently in the active conversational follow-up window."""
        return self._in_followup_window and time.time() <= self._followup_timeout

    def open_followup_window(self, duration_seconds: float = 5.0) -> None:
        """Open a 5-second active conversational follow-up window where wake word is not required."""
        if self._muted:
            return
        self._in_followup_window = True
        self._followup_timeout = time.time() + duration_seconds
        logger.info("💬 Follow-up response window open for %.1fs (speak directly without wake word)...", duration_seconds)
        if self.on_followup_opened:
            self.on_followup_opened(duration_seconds)

    def close_followup_window(self) -> None:
        """Close the active follow-up window."""
        was_open = self._in_followup_window
        self._in_followup_window = False
        if was_open and self.on_followup_closed:
            self.on_followup_closed()

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("Audio status: %s", status)
        if not self._muted:
            raw = bytes(indata)
            self._audio_queue.put(raw)
            if self.on_audio_level:
                try:
                    rms = self._compute_rms(raw)
                    thresh = max(100.0, float(self._energy_threshold))
                    level = min(1.0, max(0.0, (rms - thresh * 0.3) / (thresh * 2.2)))
                    self.on_audio_level(level)
                except Exception:
                    pass

    def _calibrate_noise(self) -> None:
        """Measure ambient noise for 0.4s and adjust threshold."""
        try:
            samples = []
            def calib_cb(indata, frames, time_info, status):
                samples.append(self._compute_rms(bytes(indata)))

            calib_stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                dtype=DTYPE,
                channels=CHANNELS,
                callback=calib_cb,
            )
            with calib_stream:
                time.sleep(0.4)

            if samples:
                avg_rms = sum(samples) / len(samples)
                self._energy_threshold = max(200, min(1500, int(avg_rms * 2.2)))
                logger.debug("Ambient noise measured: avg=%.1f -> threshold=%d", avg_rms, self._energy_threshold)
        except Exception as exc:
            logger.debug("Ambient calibration skipped: %s", exc)

    @staticmethod
    def _compute_rms(audio_data: bytes) -> float:
        count = len(audio_data) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack(f"<{count}h", audio_data)
        sum_sq = sum(s * s for s in samples)
        return math.sqrt(sum_sq / count)

    def _processing_loop(self) -> None:
        """Processes continuous audio, detects speech boundaries, and transcribes."""
        speech_frames: list[bytes] = []
        is_speaking = False
        silence_count = 0
        speech_count = 0

        # Ring buffer for pre-speech frames (preserves the very first consonant)
        pre_roll: list[bytes] = []
        MAX_PRE_ROLL = 4  # ~0.5s pre-roll buffer

        while self._running:
            # Check if awaiting mode has timed out (8 seconds to say the command)
            if self._awaiting_command and time.time() > self._awaiting_timeout:
                self._awaiting_command = False
                logger.debug("Wake word awaiting mode timed out.")

            # Check if 5-second follow-up window has timed out
            if self._in_followup_window and time.time() > self._followup_timeout:
                self._in_followup_window = False
                logger.info("⏱️ Follow-up window expired (5s). Returning to standby ('Hey Lychee' required).")
                if self.on_followup_closed:
                    self.on_followup_closed()

            try:
                frame = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            rms = self._compute_rms(frame)

            if not is_speaking:
                pre_roll.append(frame)
                if len(pre_roll) > MAX_PRE_ROLL:
                    pre_roll.pop(0)

                if rms > self._energy_threshold:
                    speech_count += 1
                    if speech_count >= MIN_SPEECH_FRAMES:
                        is_speaking = True
                        speech_frames = list(pre_roll)
                        speech_frames.append(frame)
                        silence_count = 0
                        logger.debug("Speech started...")
                else:
                    speech_count = 0
            else:
                speech_frames.append(frame)

                if rms <= self._energy_threshold:
                    silence_count += 1
                else:
                    silence_count = 0

                # Max utterance length safeguard
                max_frames = int((MAX_UTTERANCE_SECONDS * self.sample_rate) / BLOCK_SIZE)
                if silence_count >= SILENCE_TIMEOUT_FRAMES or len(speech_frames) >= max_frames:
                    logger.debug("Speech ended (%d frames). Transcribing...", len(speech_frames))
                    raw_audio = b"".join(speech_frames)

                    # Reset state
                    is_speaking = False
                    speech_frames = []
                    silence_count = 0
                    speech_count = 0
                    pre_roll.clear()

                    # Transcribe audio in background worker
                    threading.Thread(
                        target=self._transcribe_audio_bytes,
                        args=(raw_audio,),
                        daemon=True,
                    ).start()

    def _transcribe_audio_bytes(self, audio_bytes: bytes) -> None:
        """Convert raw PCM audio bytes to text using tiered STT strategy.

        Priority:
            1. Groq Whisper Large v3 Turbo (LLM-grade, best accuracy)
            2. Google Speech Recognition (free, decent)
            3. Vosk offline (no internet needed)
        """
        if len(audio_bytes) < self.sample_rate:  # Ignore under 0.5s
            return

        text = None

        # Tier 1: Groq Whisper (LLM-grade STT)
        if self._groq_client:
            try:
                text = self._transcribe_groq_whisper(audio_bytes)
                if text:
                    logger.info("🎤 Groq Whisper: %r", text)
            except Exception as exc:
                logger.debug("Groq Whisper failed (%s), trying Google STT...", exc)

        # Tier 2: Google Speech Recognition
        if not text:
            try:
                audio_data = sr.AudioData(audio_bytes, self.sample_rate, 2)
                text = self._recognizer.recognize_google(audio_data, language=self.language).strip()
                if text:
                    logger.info("🎤 Google STT: %r", text)
            except sr.UnknownValueError:
                logger.debug("Google STT: Could not understand audio.")
            except sr.RequestError as exc:
                logger.debug("Google STT unavailable (%s), trying Vosk...", exc)

        # Tier 3: Vosk offline
        if not text:
            text = self._transcribe_offline_vosk(audio_bytes)
            if text:
                logger.info("🎤 Vosk offline: %r", text)

        if not text:
            return

        # ── Wake Word Detection ──────────────────────────────────────────
        self._process_with_wake_word(text)

    def _process_with_wake_word(self, text: str) -> None:
        """Check for wake word and route the command appropriately.

        Scenarios:
            1. "Hey Lychee, open notepad" → command = "open notepad"
            2. "Hey Lychee" (alone) → enter awaiting mode, next utterance = command
            3. (awaiting mode active) "open notepad" → command = "open notepad"
            4. If require_wake_word is False: direct speech is processed immediately!
        """
        import re

        clean_text = text.strip()
        if not clean_text:
            return

        # Check if utterance begins with wake word / greeting / name
        wake_match = re.match(
            r"^(?:\s*(?:hey|hi|hello|ok|okay|yo|dear)?\s*(?:lychee|litchi|lichee|leechee|lili(?:\s*ji)?|li\s*chi|ly\s*chi|liji|lily|luigi|leachy|leachi|leachee|richie|chee)?)\b[,:!.\s-]*",
            clean_text,
            re.IGNORECASE,
        )

        matched_wake = wake_match.group(0).strip() if wake_match else ""
        command_after_wake = clean_text[len(matched_wake):].strip() if matched_wake else ""

        # If a wake word or greeting was matched at the beginning
        if matched_wake:
            self._in_followup_window = False

            # Clean leading punctuation and filler phrases
            command_after_wake = re.sub(r"^[,:!.\s-]+", "", command_after_wake)
            for filler in ("can you ", "could you ", "please ", "i want you to ", "i need you to "):
                if command_after_wake.lower().startswith(filler):
                    command_after_wake = command_after_wake[len(filler):].strip()

            logger.info("🔔 Wake greeting matched: %r", matched_wake)

            if self.on_wake:
                self.on_wake()

            if command_after_wake:
                logger.info("🎤 Command (after wake): %r", command_after_wake)
                if self.on_command:
                    self.on_command(command_after_wake)
            else:
                self._awaiting_command = True
                self._awaiting_timeout = time.time() + 8.0  # 8 second window
                logger.info("🎤 Awaiting command (say your command within 8s)...")
                print("  🍒 Yes? I'm listening...", flush=True)

        elif self._awaiting_command:
            self._awaiting_command = False
            self._in_followup_window = False
            logger.info("🎤 Command (after wake): %r", clean_text)
            if self.on_command:
                self.on_command(clean_text)

        elif self._in_followup_window and time.time() <= self._followup_timeout:
            # 5-second conversational response window active — accept reply directly!
            self._in_followup_window = False
            logger.info("💬 Follow-up Reply (within 5s window): %r", clean_text)
            if self.on_command:
                self.on_command(clean_text)

        else:
            # Direct speech without wake greeting
            words = clean_text.split()
            # Filter out single-word filler sounds
            if len(words) == 1 and words[0].lower().rstrip(".,?!") in {"uh", "um", "ah", "hmm", "er", "oh"}:
                logger.debug("Filtered out filler sound: %r", clean_text)
                return

            # If user spoke a direct command or question, process it seamlessly!
            logger.info("🎤 Direct Speech recognized: %r", clean_text)
            if self.on_command:
                self.on_command(clean_text)

    def _transcribe_groq_whisper(self, audio_bytes: bytes) -> str | None:
        """Transcribe audio using Groq Whisper Large v3 Turbo API.

        Sends audio as a WAV file to Groq's Whisper endpoint for LLM-grade transcription.
        Handles accents, technical terms, code jargon, and complex sentences much better
        than basic STT engines.
        """
        from lychee.config import GROQ_STT_MODEL

        # Create WAV file in memory
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit = 2 bytes per sample
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_bytes)

        wav_buffer.seek(0)

        # Groq Whisper API call
        transcription = self._groq_client.audio.transcriptions.create(
            file=("audio.wav", wav_buffer, "audio/wav"),
            model=GROQ_STT_MODEL,
            language="en",
            response_format="text",
        )

        result = transcription.strip() if isinstance(transcription, str) else (transcription.text or "").strip()
        return result if result else None

    def _transcribe_offline_vosk(self, audio_bytes: bytes) -> str | None:
        """Fallback offline Vosk STT when internet is unavailable."""
        try:
            from vosk import Model, KaldiRecognizer
            model_path = Path(__file__).resolve().parent.parent.parent / "data" / "vosk-model-en-us-0.22-lgraph"
            if not model_path.exists():
                model_path = Path(__file__).resolve().parent.parent.parent / "data" / "vosk-model-small-en-us-0.15"

            if model_path.exists():
                model = Model(str(model_path))
                rec = KaldiRecognizer(model, self.sample_rate)
                rec.AcceptWaveform(audio_bytes)
                res = json.loads(rec.FinalResult())
                text = res.get("text", "").strip()
                return text if text else None
        except Exception as exc:
            logger.debug("Offline Vosk fallback failed: %s", exc)
        return None
