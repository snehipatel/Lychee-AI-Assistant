"""Pure Standalone Floating Lychee Mascot Widget with Radial Speech Equalizer Ring.

Displays the cute single Lychee mascot character with a 100% transparent background,
floating seamlessly in the bottom-right of the screen, surrounded by dynamic,
radial frequency-spectrum equalizer bars (exact match to reference image).

Color-Coded Status Equalizer Ring:
- 🟢 GREEN  (#00E676): LISTENING — Radial spectrum bars fluctuate and dance in real-time as the user speaks!
- 🟡 YELLOW (#FFD600): NOT LISTENING — Calm, resting low-height bars with sleeping dull mascot (standby / muted).
- 🔵 BLUE   (#00B0FF): WORKING ON THE COMMAND — Dynamic sweeping wave rotating through the equalizer bars.
- 🔴 RED    (#FF1744): ERROR — Spiky alert spectrum bars (failed / unrecognized command).

Features:
- 72 radial frequency equalizer bars around the mascot perimeter.
- Real-time speech amplitude & frequency reactive bar heights.
- Click the Lychee to MUTE / UNMUTE the microphone at any time.
- Pure transparent background (uses Windows transparentcolor keying).
- Draggable anywhere on the screen with left mouse button (drag vs click detection).
- Right-click menu with mic toggle & exit.
- Thread-safe public API.
"""

from __future__ import annotations

import logging
import math
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# Asset paths
_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_ICON_PATH = _ASSETS_DIR / "lychee_icon.png"

# Color constants
TRANSPARENT_KEY = "#000001"       # Windows transparent color key

# ── Color Constants for Radial Equalizer Ring ─────────────────────────────────
COLOR_LISTENING = "#00E676"       # 🟢 Green: Listening
COLOR_NOT_LISTENING = "#FFD600"   # 🟡 Yellow: Not listening (standby / muted)
COLOR_WORKING = "#00B0FF"         # 🔵 Blue: Working on the command (thinking / executing / speaking)
COLOR_ERROR = "#FF1744"           # 🔴 Red: Error

BAR_COLORS = {
    "listening": "#00E676",
    "not_listening": "#FFD600",
    "working": "#00B0FF",
    "error": "#FF1744",
}


class FloatingWidget:
    """Always-on-top pure floating Lychee companion with radial speech equalizer ring."""

    def __init__(
        self,
        on_exit: Callable[[], None] | None = None,
        on_toggle_mute: Callable[[], None] | None = None,
    ) -> None:
        self.on_exit = on_exit
        self.on_toggle_mute = on_toggle_mute
        self._command_queue: queue.Queue = queue.Queue()
        self._running = False
        self._is_muted = False
        self._thread: threading.Thread | None = None
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None

        # Images
        self._lychee_photo_normal = None
        self._lychee_photo_dull = None
        self._lychee_photo = None

        # State: "listening" (🟢), "not_listening" (🟡), "working" (🔵), "error" (🔴)
        self._current_state = "listening"
        self._pulse_angle = 0.0
        self._pulse_id = None

        # Real-time audio fluctuation level (0.0 = silence, 1.0 = loud speech)
        self._target_audio_level = 0.0
        self._current_audio_level = 0.0

        # Drag vs Click detection
        self._click_start_x = 0
        self._click_start_y = 0
        self._drag_start_x = 0
        self._drag_start_y = 0
        self._has_dragged = False

    # ─── Public Thread-Safe API ───────────────────────────────────────────────

    def start(self) -> None:
        """Launch the floating mascot in a background GUI thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_tk_thread, daemon=True)
        self._thread.start()
        logger.info("🍒 Floating Lychee mascot launched with radial speech equalizer ring.")

    def stop(self) -> None:
        """Close and destroy the floating widget."""
        self._running = False
        self._post_to_gui(self._destroy_gui)

    def update_audio_level(self, level: float) -> None:
        """Stream live audio speech volume/frequency amplitude (0.0 to 1.0)."""
        self._target_audio_level = max(0.0, min(1.0, float(level)))

    def set_listening(self) -> None:
        """🟢 GREEN: Set status to active listening (audio-reactive radial equalizer)."""
        self._is_muted = False
        self._post_to_gui(lambda: self._set_state("listening"))

    def set_not_listening(self) -> None:
        """🟡 YELLOW: Set status to not listening (resting equalizer bars)."""
        self._post_to_gui(lambda: self._set_state("not_listening"))

    def set_working(self, detail: str = "") -> None:
        """🔵 BLUE: Set status to working on the command (sweeping wave equalizer)."""
        self._post_to_gui(lambda: self._set_state("working"))

    def set_executing(self, action_name: str = "") -> None:
        """🔵 BLUE: Executing action / working on command."""
        self.set_working(action_name)

    def set_heard(self, command_text: str = "") -> None:
        """🔵 BLUE: Command recognized, working on it."""
        self.set_working(command_text)

    def set_partial(self, partial_text: str) -> None:
        """🟢 GREEN: User currently speaking."""
        self.set_listening()

    def set_success(self, message: str = "") -> None:
        """🟢 GREEN: Action completed successfully."""
        self._post_to_gui(lambda: self._set_state("listening"))

    def set_error(self, message: str = "") -> None:
        """🔴 RED: Action error / unrecognized."""
        self._post_to_gui(lambda: self._set_error_gui())

    def set_muted(self, muted: bool) -> None:
        """Update widget muted visual state (🟡 Yellow when muted, 🟢 Green when unmuted)."""
        self._is_muted = muted
        new_state = "not_listening" if muted else "listening"
        self._post_to_gui(lambda: self._set_muted_gui(muted, new_state))

    def toggle_muted(self) -> None:
        """Toggle widget muted visual state."""
        self.set_muted(not self._is_muted)

    @property
    def is_muted(self) -> bool:
        """True if currently in muted state."""
        return self._is_muted

    # ─── Internal GUI Thread ──────────────────────────────────────────────────

    def _post_to_gui(self, fn: Callable[[], None]) -> None:
        """Queue a function to run safely on the Tkinter main loop."""
        self._command_queue.put(fn)

    def _set_state(self, state: str) -> None:
        self._current_state = state
        self._redraw()

    def _set_muted_gui(self, muted: bool, state: str) -> None:
        self._is_muted = muted
        self._current_state = state
        self._redraw()

    def _set_error_gui(self) -> None:
        self._current_state = "error"
        self._redraw()
        if self._root:
            self._root.after(2500, self._auto_recover_from_error)

    def _auto_recover_from_error(self) -> None:
        if self._current_state == "error":
            self._current_state = "not_listening" if self._is_muted else "listening"
            self._redraw()

    def _load_icon(self) -> None:
        """Load the cute single lychee icon asset and prepare normal & dull (muted) versions."""
        try:
            from PIL import Image, ImageTk, ImageEnhance
            if _ICON_PATH.exists():
                img = Image.open(_ICON_PATH).convert("RGBA")
                # 50x50 px size for cute mascot fruit
                img_resized = img.resize((50, 50), Image.Resampling.LANCZOS)
                self._lychee_photo_normal = ImageTk.PhotoImage(img_resized)

                # Generate dull/sleeping grayscale version
                r, g, b, a = img_resized.split()
                rgb_img = Image.merge("RGB", (r, g, b))
                dull_rgb = ImageEnhance.Color(rgb_img).enhance(0.0)
                dull_rgb = ImageEnhance.Brightness(dull_rgb).enhance(0.65)
                dull_a = ImageEnhance.Brightness(a).enhance(0.80)
                dull_img = Image.merge("RGBA", (*dull_rgb.split(), dull_a))

                self._lychee_photo_dull = ImageTk.PhotoImage(dull_img)
                self._lychee_photo = self._lychee_photo_normal
                logger.debug("Cute Lychee mascot icons loaded.")
        except Exception as exc:
            logger.debug("Could not load icon: %s", exc)

    def _run_tk_thread(self) -> None:
        """Main Tkinter loop with 100% transparent background."""
        root = tk.Tk()
        self._root = root

        # Configure 100% transparent borderless window
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.config(bg=TRANSPARENT_KEY)
        root.attributes("-transparentcolor", TRANSPARENT_KEY)

        # Load mascot icon
        self._load_icon()

        # Canvas size: 96x96 px (allows room for dancing radial bars)
        widget_size = 96
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        init_x = screen_w - widget_size - 20
        init_y = screen_h - widget_size - 48

        root.geometry(f"{widget_size}x{widget_size}+{init_x}+{init_y}")

        # Transparent Canvas
        canvas = tk.Canvas(
            root,
            width=widget_size,
            height=widget_size,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            cursor="hand2",
        )
        canvas.pack(fill="both", expand=True)
        self._canvas = canvas

        # Mouse bindings: Click to toggle mute, Drag to move, Right-click for menu
        canvas.bind("<Button-1>", self._on_drag_start)
        canvas.bind("<B1-Motion>", self._on_drag_motion)
        canvas.bind("<ButtonRelease-1>", self._on_drag_release)
        canvas.bind("<Button-3>", self._show_context_menu)

        # Periodic queue processor & pulse animation
        self._process_queue()
        self._animate_pulse()

        self._redraw()

        try:
            root.mainloop()
        except Exception as exc:
            logger.debug("Tkinter loop closed: %s", exc)

    def _destroy_gui(self) -> None:
        if self._root:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None

    def _process_queue(self) -> None:
        """Drain cross-thread GUI update queue."""
        if not self._root:
            return

        while not self._command_queue.empty():
            try:
                fn = self._command_queue.get_nowait()
                fn()
            except queue.Empty:
                break
            except Exception as exc:
                logger.debug("GUI update error: %s", exc)

        if self._running and self._root:
            self._root.after(35, self._process_queue)

    # ─── Click & Drag ─────────────────────────────────────────────────────────

    def _on_drag_start(self, event: tk.Event) -> None:
        self._click_start_x = event.x_root
        self._click_start_y = event.y_root
        self._drag_start_x = event.x
        self._drag_start_y = event.y
        self._has_dragged = False

    def _on_drag_motion(self, event: tk.Event) -> None:
        if not self._root:
            return
        dx = event.x_root - self._click_start_x
        dy = event.y_root - self._click_start_y
        if math.hypot(dx, dy) > 5:
            self._has_dragged = True
            deltax = event.x - self._drag_start_x
            deltay = event.y - self._drag_start_y
            new_x = self._root.winfo_x() + deltax
            new_y = self._root.winfo_y() + deltay
            self._root.geometry(f"+{new_x}+{new_y}")

    def _on_drag_release(self, event: tk.Event) -> None:
        """If mouse released without dragging, trigger Click Toggle (Mute/Unmute Mic)."""
        if not self._has_dragged:
            self._handle_click_toggle()

    def _handle_click_toggle(self) -> None:
        """Trigger mic toggle callback or local state toggle."""
        logger.info("🍒 Lychee clicked: toggling microphone on/off.")
        if self.on_toggle_mute:
            self.on_toggle_mute()
        else:
            new_muted = not self._is_muted
            self.set_muted(new_muted)

    def _show_context_menu(self, event: tk.Event) -> None:
        """Right-click menu with mic toggle & exit."""
        if not self._root:
            return
        menu = tk.Menu(self._root, tearoff=0, bg="#1A1B29", fg="#FFFFFF", activebackground="#FF2D55")
        menu.add_command(label="🍒 Lychee Assistant", state="disabled")
        menu.add_separator()

        status_label = {
            "listening": "🟢 Listening (Green)",
            "not_listening": "🟡 Not Listening (Yellow)",
            "working": "🔵 Working on Command (Blue)",
            "error": "🔴 Error (Red)",
        }.get(self._current_state, "🟢 Listening")

        menu.add_command(label=f"Status: {status_label}", state="disabled")
        menu.add_separator()

        if self._is_muted or self._current_state == "not_listening":
            menu.add_command(label="🎤 Turn ON Microphone", command=self._handle_click_toggle)
        else:
            menu.add_command(label="🔇 Turn OFF Microphone", command=self._handle_click_toggle)

        menu.add_separator()
        menu.add_command(label="❌ Exit Lychee", command=self._handle_exit)
        menu.tk_popup(event.x_root, event.y_root)

    def _handle_exit(self) -> None:
        if self.on_exit:
            self.on_exit()
        self.stop()
        sys.exit(0)

    # ─── Radial Speech Equalizer Drawing ─────────────────────────────────────

    def _animate_pulse(self) -> None:
        """Smooth animation loop updating equalizer phase & audio reactivity."""
        if not self._running or not self._root:
            return

        # 1. Smoothly lerp audio amplitude
        self._current_audio_level = self._current_audio_level * 0.60 + self._target_audio_level * 0.40
        self._target_audio_level *= 0.80  # Fast natural decay

        # 2. Advance rotation / wave phase based on state & speech
        if self._current_state == "not_listening" or self._is_muted:
            self._pulse_angle += 0.02  # Very slow calm resting drift
        elif self._current_state == "working":
            self._pulse_angle += 0.15  # Fast sweeping wave while processing
        elif self._current_state == "error":
            self._pulse_angle += 0.25  # Rapid jitter
        else:
            # Listening: Speed reacts dynamically when speaking
            self._pulse_angle += 0.06 + self._current_audio_level * 0.15

        if self._pulse_angle > 2 * math.pi:
            self._pulse_angle -= 2 * math.pi

        self._redraw()
        self._pulse_id = self._root.after(35, self._animate_pulse)

    def _redraw(self) -> None:
        """Render 72 radial frequency equalizer bars around the mascot matching reference design."""
        canvas = self._canvas
        if not canvas:
            return

        canvas.delete("all")

        cx = 48
        cy = 48
        r_inner = 28.0   # Base inner circle radius (just outside the mascot)

        # Determine state color and icon appearance
        state_key = self._current_state
        if self._is_muted:
            state_key = "not_listening"

        ring_color = BAR_COLORS.get(state_key, COLOR_LISTENING)
        use_dull_icon = (state_key == "not_listening")

        # ── 1. Draw Thin Circular Inner Guide Line ────────────────────────
        canvas.create_oval(
            cx - r_inner, cy - r_inner,
            cx + r_inner, cy + r_inner,
            outline=ring_color,
            width=1.0,
        )

        # ── 2. Draw 72 Radial Frequency Equalizer Bars ─────────────────────
        num_bars = 72

        for i in range(num_bars):
            theta = i * 2 * math.pi / num_bars

            # Harmonic frequency modulation equations for organic spectrum fluctuation
            m1 = math.sin(3 * theta + self._pulse_angle) * 0.50
            m2 = math.cos(5 * theta - self._pulse_angle * 1.4) * 0.32
            m3 = math.sin(8 * theta + self._pulse_angle * 0.7) * 0.18
            harmonic = abs(m1 + m2 + m3)

            # Per-bar organic texture variation
            v = 0.65 + 0.35 * abs(math.sin(11 * theta + 0.5))

            if state_key == "listening":
                # Speech-reactive: expands from 2.0px (silence) up to 16.0px (loud speech)
                bar_h = 2.0 + (self._current_audio_level * 14.5 + 1.2) * (harmonic * v)
            elif state_key == "working":
                # Sweeping computational wave around the perimeter
                sweep = abs(math.sin(2 * theta - self._pulse_angle * 2.0))
                bar_h = 2.5 + 7.5 * sweep * (0.8 + 0.2 * v)
            elif state_key == "error":
                # Spiky alert bars
                bar_h = 3.0 + 8.0 * abs(math.sin(6 * theta + self._pulse_angle * 4.0))
            else:
                # Standby / Not Listening: calm, uniform short resting tick bars
                bar_h = 1.8 + 1.0 * abs(math.sin(2 * theta + self._pulse_angle))

            x1 = cx + r_inner * math.cos(theta)
            y1 = cy + r_inner * math.sin(theta)
            x2 = cx + (r_inner + bar_h) * math.cos(theta)
            y2 = cy + (r_inner + bar_h) * math.sin(theta)

            # Draw radial line with rounded ends
            canvas.create_line(
                x1, y1, x2, y2,
                fill=ring_color,
                width=1.4,
                capstyle="round",
            )

        # ── 3. Render Cute Lychee Mascot in Center ─────────────────────────
        if use_dull_icon and self._lychee_photo_dull:
            canvas.create_image(cx, cy, image=self._lychee_photo_dull)
        elif self._lychee_photo_normal:
            canvas.create_image(cx, cy, image=self._lychee_photo_normal)
        elif self._lychee_photo:
            canvas.create_image(cx, cy, image=self._lychee_photo)
        else:
            canvas.create_text(
                cx, cy,
                text="🍒",
                font=("Segoe UI Emoji", 26, "bold"),
            )

        # ── 4. Micro Status LED Dot & Standby Badge ────────────────────────
        canvas.create_oval(
            cx + 14, cy + 14,
            cx + 24, cy + 24,
            fill=ring_color,
            outline="#12131C",
            width=1.5,
        )

        if use_dull_icon:
            canvas.create_text(
                cx + 20, cy - 20,
                text="zzz",
                fill="#FFD600",
                font=("Segoe UI", 9, "italic bold"),
            )
