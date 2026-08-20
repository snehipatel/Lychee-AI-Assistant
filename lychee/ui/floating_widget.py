"""Floating Desktop Overlay Widget for Lychee.

Provides an always-on-top, draggable floating 🍒 Lychee widget in the bottom-right
of the screen that displays live voice status, recognized commands, and execution results.

Features:
- Cute single lychee character icon with glossy chic aesthetic.
- Always-on-top, borderless floating widget with glassmorphism aesthetic.
- Animated glowing pulse ring when listening / processing.
- Live speech bubble toast showing recognized text and command execution output.
- Draggable anywhere on the desktop (drag with left mouse button).
- Thread-safe status update API (can be called from voice thread or UIA executor).
- Right-click menu for quick actions (Mute, Clear, Exit).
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

# ─── Color Palette ────────────────────────────────────────────────────────────

BG_DARK = "#12131C"          # Main dark container
CARD_BG = "#1A1B29"          # Toast card background
BORDER_COLOR = "#2F3146"     # Card border
ACCENT_RED = "#FF2D55"       # Lychee ruby red
ACCENT_GLOW = "#FF6B8B"      # Glow halo
COLOR_LISTENING = "#00E676"  # Emerald green (active listening)
COLOR_EXECUTING = "#FFD600"  # Amber yellow (running action)
COLOR_SUCCESS = "#00E5FF"    # Cyan (action complete)
COLOR_ERROR = "#FF1744"      # Red (action failed)
TEXT_WHITE = "#FFFFFF"
TEXT_MUTED = "#8E92B2"


class FloatingWidget:
    """Always-on-top floating desktop icon and status HUD for Lychee."""

    def __init__(self, on_exit: Callable[[], None] | None = None) -> None:
        self.on_exit = on_exit
        self._command_queue: queue.Queue = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._lychee_photo = None  # Holds persistent reference to ImageTk.PhotoImage

        # Toast state
        self._toast_visible = False
        self._toast_hide_timer = None
        self._pulse_angle = 0.0
        self._pulse_id = None
        self._current_state = "listening"  # "listening", "executing", "success", "error", "idle"
        self._current_text = "Listening..."
        self._current_subtext = ""

        # Drag & drop state
        self._drag_start_x = 0
        self._drag_start_y = 0

    # ─── Public Thread-Safe API ───────────────────────────────────────────────

    def start(self) -> None:
        """Launch the floating widget in a background GUI thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_tk_thread, daemon=True)
        self._thread.start()
        logger.info("🍒 Floating desktop widget launched.")

    def stop(self) -> None:
        """Close and destroy the floating widget."""
        self._running = False
        self._post_to_gui(self._destroy_gui)

    def set_listening(self) -> None:
        """Set widget status to active listening."""
        self._post_to_gui(lambda: self._apply_state("listening", "Listening...", "Say a command"))

    def set_partial(self, partial_text: str) -> None:
        """Update widget with live speech-in-progress text."""
        self._post_to_gui(lambda: self._apply_state("listening", f"... {partial_text}", "Hearing speech"))

    def set_heard(self, command_text: str) -> None:
        """Update widget with finalized recognized command."""
        self._post_to_gui(lambda: self._apply_state("executing", f"🎤 {command_text}", "Executing..."))

    def set_executing(self, action_name: str) -> None:
        """Update widget with currently running action."""
        self._post_to_gui(lambda: self._apply_state("executing", f"⚡ {action_name}", "Running action"))

    def set_success(self, message: str) -> None:
        """Show successful action completion on the toast."""
        self._post_to_gui(lambda: self._apply_state("success", f"✓ {message}", "Success"))

    def set_error(self, message: str) -> None:
        """Show error message on the toast."""
        self._post_to_gui(lambda: self._apply_state("error", f"✗ {message}", "Action failed"))

    # ─── Internal GUI Thread ──────────────────────────────────────────────────

    def _post_to_gui(self, fn: Callable[[], None]) -> None:
        """Queue a function to run safely on the Tkinter main loop."""
        self._command_queue.put(fn)

    def _load_icon(self) -> None:
        """Load the cute lychee icon asset."""
        try:
            from PIL import Image, ImageTk
            if _ICON_PATH.exists():
                img = Image.open(_ICON_PATH).convert("RGBA")
                # Resize to 42x42 to fit badge
                img_resized = img.resize((42, 42), Image.Resampling.LANCZOS)
                self._lychee_photo = ImageTk.PhotoImage(img_resized)
                logger.debug("Cute Lychee icon loaded successfully.")
        except Exception as exc:
            logger.debug("Could not load custom icon, using emoji fallback: %s", exc)

    def _run_tk_thread(self) -> None:
        """Main thread loop for Tkinter GUI."""
        root = tk.Tk()
        self._root = root

        # Configure borderless, always-on-top window
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.96)
        root.config(bg=BG_DARK)

        # Load icon asset
        self._load_icon()

        # Calculate initial position: bottom-right corner above taskbar
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        widget_w = 264
        widget_h = 70
        init_x = screen_w - widget_w - 24
        init_y = screen_h - widget_h - 60

        root.geometry(f"{widget_w}x{widget_h}+{init_x}+{init_y}")

        # Make transparent background canvas
        canvas = tk.Canvas(
            root,
            width=widget_w,
            height=widget_h,
            bg=BG_DARK,
            highlightthickness=0,
            cursor="hand2",
        )
        canvas.pack(fill="both", expand=True)
        self._canvas = canvas

        # Mouse Drag & Drop bindings
        canvas.bind("<Button-1>", self._on_drag_start)
        canvas.bind("<B1-Motion>", self._on_drag_motion)
        canvas.bind("<Button-3>", self._show_context_menu)

        # Periodic queue processor & pulse animation
        self._process_queue()
        self._animate_pulse()

        # Initial render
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
        """Drain incoming cross-thread GUI update commands."""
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
        menu = tk.Menu(self._root, tearoff=0, bg=CARD_BG, fg=TEXT_WHITE, activebackground=ACCENT_RED)
        menu.add_command(label="🍒 Lychee AI Assistant", state="disabled")
        menu.add_separator()
        menu.add_command(label="🎤 Status: " + self._current_state.capitalize(), state="disabled")
        menu.add_command(label="🧹 Clear Toast", command=self._hide_toast)
        menu.add_separator()
        menu.add_command(label="❌ Exit Lychee", command=self._handle_exit)
        menu.tk_popup(event.x_root, event.y_root)

    def _handle_exit(self) -> None:
        if self.on_exit:
            self.on_exit()
        self.stop()
        sys.exit(0)

    # ─── State & Drawing ──────────────────────────────────────────────────────

    def _apply_state(self, state: str, text: str, subtext: str) -> None:
        self._current_state = state
        self._current_text = text
        self._current_subtext = subtext
        self._toast_visible = True
        self._redraw()

        # Schedule toast auto-hide after 5 seconds if idle/success
        if self._toast_hide_timer and self._root:
            self._root.after_cancel(self._toast_hide_timer)
            self._toast_hide_timer = None

        if state in ("success", "error") and self._root:
            self._toast_hide_timer = self._root.after(4500, self._hide_toast)

    def _hide_toast(self) -> None:
        self._current_text = "Listening..."
        self._current_subtext = "Say a command"
        self._current_state = "listening"
        self._redraw()

    def _animate_pulse(self) -> None:
        """Smooth breathing glow animation around the Lychee circle."""
        if not self._running or not self._root:
            return
        self._pulse_angle += 0.12
        if self._pulse_angle > 2 * math.pi:
            self._pulse_angle -= 2 * math.pi

        self._redraw()
        self._pulse_id = self._root.after(50, self._animate_pulse)

    def _redraw(self) -> None:
        """Redraw all visual elements on the canvas."""
        canvas = self._canvas
        if not canvas:
            return

        canvas.delete("all")

        # Dimensions
        w = 264
        h = 70
        icon_cx = 36
        icon_cy = 35

        # 1. Main Background Card (Glassmorphic Container)
        self._draw_round_rect(canvas, 2, 2, w - 2, h - 2, radius=18, fill=CARD_BG, outline=BORDER_COLOR, width=1.5)

        # 2. Glowing pulse halo around Lychee icon
        pulse_scale = (math.sin(self._pulse_angle) + 1.0) / 2.0  # 0.0 -> 1.0
        glow_r = 25 + int(pulse_scale * 4)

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
            icon_cx - glow_r, icon_cy - glow_r,
            icon_cx + glow_r, icon_cy + glow_r,
            outline=glow_color,
            width=1.8,
        )

        # 3. Inner Icon Background Circle
        canvas.create_oval(
            icon_cx - 23, icon_cy - 23,
            icon_cx + 23, icon_cy + 23,
            fill="#231F2E",
            outline=ACCENT_RED,
            width=1.5,
        )

        # 4. Cute Single Lychee Icon / Emoji
        if self._lychee_photo:
            canvas.create_image(icon_cx, icon_cy, image=self._lychee_photo)
        else:
            canvas.create_text(
                icon_cx, icon_cy - 1,
                text="🍒",
                font=("Segoe UI Emoji", 16, "bold"),
            )

        # 5. Status Dot (bottom-right of icon circle)
        canvas.create_oval(
            icon_cx + 12, icon_cy + 11,
            icon_cx + 21, icon_cy + 20,
            fill=dot_color,
            outline=BG_DARK,
            width=1.5,
        )

        # 6. Text Header / Primary Command
        primary_text = self._current_text
        if len(primary_text) > 24:
            primary_text = primary_text[:22] + "..."

        canvas.create_text(
            74, 24,
            text=primary_text,
            anchor="w",
            fill=TEXT_WHITE,
            font=("Segoe UI", 10, "bold"),
        )

        # 7. Text Subtitle / State message
        sub_text = self._current_subtext or ("🎤 Voice Active" if self._current_state == "listening" else "Lychee Assistant")
        if len(sub_text) > 28:
            sub_text = sub_text[:26] + "..."

        canvas.create_text(
            74, 46,
            text=sub_text,
            anchor="w",
            fill=TEXT_MUTED,
            font=("Segoe UI", 8),
        )

    def _draw_round_rect(
        self, canvas: tk.Canvas,
        x1: float, y1: float, x2: float, y2: float,
        radius: float = 25,
        **kwargs
    ) -> None:
        """Draw a smooth rounded rectangle on Tkinter canvas."""
        points = [
            x1 + radius, y1,
            x2 - radius, y1,
            x2, y1,
            x2, y1 + radius,
            x2, y2 - radius,
            x2, y2,
            x2 - radius, y2,
            x1 + radius, y2,
            x1, y2,
            x1, y2 - radius,
            x1, y1 + radius,
            x1, y1,
        ]
        canvas.create_polygon(points, smooth=True, **kwargs)
