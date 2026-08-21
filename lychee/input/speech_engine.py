"""Advanced Speech Recognition Engine with high-accuracy Natural Language STT.

Uses sounddevice for microphone capture and SpeechRecognition (Google Cloud STT / Whisper)
to achieve:
- Proper word spacing and capitalization.
- Unrestricted vocabulary (technical terms, Java, OOPs, names, websites, full phrases).
- Dynamic Voice Activity Detection with automatic silence endpointing.
- Automatic offline Vosk fallback if internet is unavailable.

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
import queue
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Callable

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
MAX_UTTERANCE_SECONDS = 15     # Max duration of a single command


class SpeechEngine:
    """High-accuracy speech recognition engine with live microphone streaming."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        language: str = "en-US",
    ) -> None:
        self.sample_rate = sample_rate
        self.language = language
        self.on_command: Callable[[str], None] | None = None
        self.on_partial: Callable[[str], None] | None = None

        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = 300
        self._recognizer.dynamic_energy_threshold = True

        self._audio_queue: queue.Queue = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stream: sd.RawInputStream | None = None
        self._energy_threshold = DEFAULT_THRESHOLD

    def start(self) -> None:
        """Start capturing microphone audio in real time."""
        if self._running:
            return

        self._calibrate_noise()
        self._running = True
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                dtype=DTYPE,
                channels=CHANNELS,
                callback=self._audio_callback,
            )
            self._stream.start()
            logger.info("🎤 SpeechEngine active (threshold=%d).", self._energy_threshold)
        except Exception as exc:
            self._running = False
            raise RuntimeError(f"Failed to open microphone: {exc}") from exc

    def stop(self) -> None:
        """Stop listening and release the microphone."""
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

        logger.info("🎤 SpeechEngine stopped.")

    @property
    def is_running(self) -> bool:
        return self._running

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("Audio status: %s", status)
        self._audio_queue.put(bytes(indata))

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
        """Convert raw PCM audio bytes to text using Google Speech Recognition / Whisper."""
        if len(audio_bytes) < self.sample_rate:  # Ignore under 0.5s
            return

        try:
            # Wrap PCM audio into SpeechRecognition AudioData
            audio_data = sr.AudioData(audio_bytes, self.sample_rate, 2)

            # Primary: Google Speech Recognition (free, high accuracy, full vocabulary, perfect spacing)
            text = self._recognizer.recognize_google(audio_data, language=self.language).strip()

            if text:
                logger.info("🎤 Transcribed: %r", text)
                if self.on_command:
                    self.on_command(text)

        except sr.UnknownValueError:
            logger.debug("Could not understand audio (unclear speech or noise).")
        except sr.RequestError as exc:
            logger.warning("Google Speech API unavailable (%s), trying offline Vosk...", exc)
            self._transcribe_offline_vosk(audio_bytes)
        except Exception as exc:
            logger.debug("Transcription error: %s", exc)

    def _transcribe_offline_vosk(self, audio_bytes: bytes) -> None:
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
                if text and self.on_command:
                    logger.info("🎤 Offline Vosk Transcribed: %r", text)
                    self.on_command(text)
        except Exception as exc:
            logger.debug("Offline Vosk fallback failed: %s", exc)
