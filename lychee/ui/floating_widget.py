"""Pure Standalone Floating Lychee Mascot Widget.

Displays ONLY the cute single Lychee mascot character with a 100% transparent background,
floating seamlessly in the bottom-right of the screen (no cards, no background boxes, no side text).

Features:
- Pure transparent background (uses Windows transparentcolor keying).
- Only the standalone cute single Lychee icon floats over desktop & applications.
- Animated breathing glow halo around the fruit when active.
- Small status LED indicator (Green = Listening, Amber = Executing, Cyan = Done).
- Draggable anywhere with left mouse button.
- Right-click menu (Mute, Exit).
- Thread-safe update methods.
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
TRANSPARENT_KEY = "#000001"   # Windows transparent color key
ACCENT_RED = "#FF2D55"
ACCENT_GLOW = "#FF6B8B"
COLOR_LISTENING = "#00E676"   # Emerald green
COLOR_EXECUTING = "#FFD600"   # Amber yellow
COLOR_SUCCESS = "#00E5FF"     # Cyan
COLOR_ERROR = "#FF1744"       # Red


class FloatingWidget:
    """Always-on-top pure floating Lychee mascot companion."""

    def __init__(self, on_exit: Callable[[], None] | None = None) -> None:
        self.on_exit = on_exit
        self._command_queue: queue.Queue = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._lychee_photo = None

        # State
        self._current_state = "listening"  # "listening", "executing", "success", "error", "idle"
        self._pulse_angle = 0.0
        self._pulse_id = None

        # Drag & drop
        self._drag_start_x = 0
        self._drag_start_y = 0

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
        """Set widget status to active listening."""
        self._post_to_gui(lambda: self._set_state("listening"))

    def set_partial(self, partial_text: str) -> None:
        """User is currently speaking."""
        self._post_to_gui(lambda: self._set_state("listening"))

    def set_heard(self, command_text: str) -> None:
        """Command recognized, transitioning to execution."""
        self._post_to_gui(lambda: self._set_state("executing"))

    def set_executing(self, action_name: str) -> None:
        """Executing action."""
        self._post_to_gui(lambda: self._set_state("executing"))

    def set_success(self, message: str) -> None:
        """Action completed successfully."""
        self._post_to_gui(lambda: self._set_state("success"))

    def set_error(self, message: str) -> None:
        """Action error."""
        self._post_to_gui(lambda: self._set_state("error"))

    # ─── Internal GUI Thread ──────────────────────────────────────────────────

    def _post_to_gui(self, fn: Callable[[], None]) -> None:
        """Queue a function to run safely on the Tkinter main loop."""
        self._command_queue.put(fn)

    def _set_state(self, state: str) -> None:
        self._current_state = state
        self._redraw()

    def _load_icon(self) -> None:
        """Load the cute single lychee icon asset."""
        try:
            from PIL import Image, ImageTk
            if _ICON_PATH.exists():
                img = Image.open(_ICON_PATH).convert("RGBA")
                # 52x52 px size for the cute standalone fruit
                img_resized = img.resize((52, 52), Image.Resampling.LANCZOS)
                self._lychee_photo = ImageTk.PhotoImage(img_resized)
                logger.debug("Cute Lychee mascot icon loaded.")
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

        # Mouse bindings for drag & drop and menu
        canvas.bind("<Button-1>", self._on_drag_start)
        canvas.bind("<B1-Motion>", self._on_drag_motion)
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

    # ─── Drag & Drop ──────────────────────────────────────────────────────────

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_start_x = event.x
        self._drag_start_y = event.y

    def _on_drag_motion(self, event: tk.Event) -> None:
        if not self._root:
            return
        deltax = event.x - self._drag_start_x
        deltay = event.y - self._drag_start_y
        new_x = self._root.winfo_x() + deltax
        new_y = self._root.winfo_y() + deltay
        self._root.geometry(f"+{new_x}+{new_y}")

    def _show_context_menu(self, event: tk.Event) -> None:
        """Right-click menu."""
        if not self._root:
            return
        menu = tk.Menu(self._root, tearoff=0, bg="#1A1B29", fg="#FFFFFF", activebackground=ACCENT_RED)
        menu.add_command(label="🍒 Lychee Assistant", state="disabled")
        menu.add_separator()
        menu.add_command(label="🎤 Status: " + self._current_state.capitalize(), state="disabled")
        menu.add_separator()
        menu.add_command(label="❌ Exit Lychee", command=self._handle_exit)
        menu.tk_popup(event.x_root, event.y_root)

    def _handle_exit(self) -> None:
        if self.on_exit:
            self.on_exit()
        self.stop()
        sys.exit(0)

    # ─── Drawing ──────────────────────────────────────────────────────────────

    def _animate_pulse(self) -> None:
        """Breathing glow halo around the cute fruit."""
        if not self._running or not self._root:
            return
        self._pulse_angle += 0.12
        if self._pulse_angle > 2 * math.pi:
            self._pulse_angle -= 2 * math.pi

        self._redraw()
        self._pulse_id = self._root.after(50, self._animate_pulse)

    def _redraw(self) -> None:
        """Render standalone single lychee fruit with glow halo."""
        canvas = self._canvas
        if not canvas:
            return

        canvas.delete("all")

        cx = 38
        cy = 38

        # 1. Animated Glow Halo around fruit
        pulse_scale = (math.sin(self._pulse_angle) + 1.0) / 2.0
        glow_r = 29 + int(pulse_scale * 4)

        glow_color = ACCENT_GLOW
        dot_color = COLOR_LISTENING

        if self._current_state == "executing":
            glow_color = COLOR_EXECUTING
            dot_color = COLOR_EXECUTING
        elif self._current_state == "success":
            glow_color = COLOR_SUCCESS
            dot_color = COLOR_SUCCESS
        elif self._current_state == "error":
            glow_color = COLOR_ERROR
            dot_color = COLOR_ERROR

        # Draw outer pulse ring
        canvas.create_oval(
            cx - glow_r, cy - glow_r,
            cx + glow_r, cy + glow_r,
            outline=glow_color,
            width=2.0,
        )

        # 2. Render cute single Lychee mascot image
        if self._lychee_photo:
            canvas.create_image(cx, cy, image=self._lychee_photo)
        else:
            canvas.create_text(
                cx, cy,
                text="🍒",
                font=("Segoe UI Emoji", 26, "bold"),
            )

        # 3. Micro Status LED Dot on bottom-right of fruit
        canvas.create_oval(
            cx + 14, cy + 14,
            cx + 22, cy + 22,
            fill=dot_color,
            outline="#12131C",
            width=1.5,
        )
