"""Pure Standalone Floating Lychee Mascot Widget with Color-Coded Status Ring.

Displays the cute single Lychee mascot character with a 100% transparent background,
floating seamlessly in the bottom-right of the screen.

Color-Coded Status Ring:
- 🟢 GREEN  (#00E676): LISTENING (active microphone / ready for speech)
- 🟡 YELLOW (#FFD600): NOT LISTENING (muted / standby / sleeping)
- 🔵 BLUE   (#00B0FF): WORKING ON THE COMMAND (planning / executing / generating response)
- 🔴 RED    (#FF1744): ERROR (action failed / unrecognized command)

Features:
- Click the Lychee to MUTE / UNMUTE the microphone at any time.
- Pure transparent background (uses Windows transparentcolor keying).
- Draggable anywhere on the screen with left mouse button (drag vs click detection).
- Animated pulsing glow ring with color coded states.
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

# ── User Requested Color-Coded Ring Palette ──────────────────────────────────
COLOR_LISTENING = "#00E676"      # 🟢 Green: Listening (active microphone)
COLOR_NOT_LISTENING = "#FFD600"  # 🟡 Yellow: Not listening (standby / muted)
COLOR_WORKING = "#00B0FF"        # 🔵 Blue: Working on the command (executing / thinking)
COLOR_ERROR = "#FF1744"          # 🔴 Red: Error (failed / error state)


class FloatingWidget:
    """Always-on-top pure floating Lychee mascot companion with color-coded status ring."""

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
        logger.info("🍒 Floating Lychee mascot launched.")

    def stop(self) -> None:
        """Close and destroy the floating widget."""
        self._running = False
        self._post_to_gui(self._destroy_gui)

    def set_listening(self) -> None:
        """🟢 GREEN: Set status to active listening."""
        self._is_muted = False
        self._post_to_gui(lambda: self._set_state("listening"))

    def set_not_listening(self) -> None:
        """🟡 YELLOW: Set status to not listening (muted / standby)."""
        self._post_to_gui(lambda: self._set_state("not_listening"))

    def set_working(self, detail: str = "") -> None:
        """🔵 BLUE: Set status to working on the command (executing / thinking)."""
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
        """Update widget muted visual state (🟡 Yellow + dull when muted, 🟢 Green when unmuted)."""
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
        # Automatically revert from red error state back to green listening after 2.5s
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
                # 52x52 px size for the cute standalone fruit
                img_resized = img.resize((52, 52), Image.Resampling.LANCZOS)
                self._lychee_photo_normal = ImageTk.PhotoImage(img_resized)

                # Generate dull/sleeping grayscale version
                r, g, b, a = img_resized.split()
                rgb_img = Image.merge("RGB", (r, g, b))
                # Desaturate to 0% saturation (grayscale)
                dull_rgb = ImageEnhance.Color(rgb_img).enhance(0.0)
                # Dim brightness to 65% for sleepy/dull aesthetic
                dull_rgb = ImageEnhance.Brightness(dull_rgb).enhance(0.65)
                # Soft alpha transparency
                dull_a = ImageEnhance.Brightness(a).enhance(0.80)
                dull_img = Image.merge("RGBA", (*dull_rgb.split(), dull_a))

                self._lychee_photo_dull = ImageTk.PhotoImage(dull_img)
                self._lychee_photo = self._lychee_photo_normal
                logger.debug("Cute Lychee mascot icons (normal vibrant + dull muted) loaded.")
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

        # Place bottom-right
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        widget_size = 76
        init_x = screen_w - widget_size - 24
        init_y = screen_h - widget_size - 60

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
            self._root.after(40, self._process_queue)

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

    # ─── Drawing Color-Coded Ring ─────────────────────────────────────────────

    def _animate_pulse(self) -> None:
        """Breathing glow halo around the cute fruit."""
        if not self._running or not self._root:
            return

        if self._current_state == "not_listening" or self._is_muted:
            # Slow calm breathing for not listening / standby
            self._pulse_angle += 0.05
        elif self._current_state == "working":
            # Fast energetic pulse while working on command
            self._pulse_angle += 0.18
        else:
            # Standard smooth breathing pulse for listening
            self._pulse_angle += 0.12

        if self._pulse_angle > 2 * math.pi:
            self._pulse_angle -= 2 * math.pi

        self._redraw()
        self._pulse_id = self._root.after(45, self._animate_pulse)

    def _redraw(self) -> None:
        """Render standalone single lychee fruit with color-coded status ring."""
        canvas = self._canvas
        if not canvas:
            return

        canvas.delete("all")

        cx = 38
        cy = 38

        # ── Color Selection ──────────────────────────────────────────────
        if self._current_state == "error":
            # 🔴 RED: Error
            ring_color = COLOR_ERROR
            dot_color = COLOR_ERROR
            use_dull_icon = False
        elif self._current_state == "working":
            # 🔵 BLUE: Working on the command
            ring_color = COLOR_WORKING
            dot_color = COLOR_WORKING
            use_dull_icon = False
        elif self._current_state == "not_listening" or self._is_muted:
            # 🟡 YELLOW: Not listening (Muted / Standby)
            ring_color = COLOR_NOT_LISTENING
            dot_color = COLOR_NOT_LISTENING
            use_dull_icon = True
        else:
            # 🟢 GREEN: Listening (Active)
            ring_color = COLOR_LISTENING
            dot_color = COLOR_LISTENING
            use_dull_icon = False

        # ── 1. Animated Glowing Ring ───────────────────────────────────────
        pulse_scale = (math.sin(self._pulse_angle) + 1.0) / 2.0
        glow_r = 29 + int(pulse_scale * 4)

        # Draw outer pulse halo ring
        canvas.create_oval(
            cx - glow_r, cy - glow_r,
            cx + glow_r, cy + glow_r,
            outline=ring_color,
            width=2.5,
        )

        # ── 2. Render Lychee Mascot Image ──────────────────────────────────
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

        # ── 3. Status LED Dot & Badges ─────────────────────────────────────
        # Micro Status LED Dot on bottom-right of fruit matching ring color
        canvas.create_oval(
            cx + 13, cy + 13,
            cx + 23, cy + 23,
            fill=dot_color,
            outline="#12131C",
            width=1.5,
        )

        # If not listening (Yellow), show subtle sleeping "zzz" badge
        if use_dull_icon:
            canvas.create_text(
                cx + 18, cy - 18,
                text="zzz",
                fill="#FFD600",
                font=("Segoe UI", 9, "italic bold"),
            )
