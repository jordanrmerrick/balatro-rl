"""The agent's icon in the Windows notification area (``pystray``).

Its menu writes the local control file, like ``rig agent pause|resume|...``:

* **Accept new jobs**: take new jobs from the queue when idle.
* **Pause training** / **Resume training**: save and stop the running job, and
  start nothing, until resumed.
* **Freeze now** / **Unfreeze**: suspend the job at once without saving; it keeps
  its memory, including GPU memory.
* **Open job folder**, **Open log**, **Quit** (the running job saves and stops).

The icon is green while a job runs, grey when idle, amber when paused and blue
when frozen; hovering shows what the agent is doing.
"""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path

from .agent import Agent
from .control import read_control, update_control

COLORS = {
    "running": (46, 160, 67),
    "idle": (140, 140, 140),
    "paused": (214, 158, 46),
    "frozen": (56, 132, 214),
    "setup": (130, 80, 200),
}


def _icon_image(color: tuple[int, int, int]):
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((6, 6, 58, 58), radius=12, fill=color)
    d.text((22, 18), "B", fill=(255, 255, 255))
    return img


def _kind(mode: str) -> str:
    if mode.startswith("frozen"):
        return "frozen"
    if mode.startswith("running"):
        return "running"
    if mode.startswith("setting up"):
        return "setup"
    if "paus" in mode:
        return "paused"
    return "idle"


def run_tray(agent: Agent, stop: threading.Event, tick_seconds: float = 2.0) -> None:
    import pystray

    home: Path = agent.home
    loop = threading.Thread(target=agent.run_forever, args=(stop, tick_seconds), daemon=True)
    loop.start()

    def toggle(field: str):
        def act(icon, item):
            c = read_control(home)
            update_control(home, "tray", **{field: not getattr(c, field)})
            refresh(icon)

        return act

    def open_jobs(icon, item):
        (home / "jobs").mkdir(parents=True, exist_ok=True)
        os.startfile(str(home / "jobs"))

    def open_log(icon, item):
        log = agent.current.log_path if agent.current else home / "agent.log"
        if log.exists():
            os.startfile(str(log))

    def quit_agent(icon, item):
        icon.title = "Balatro rig: saving the job and quitting..."
        stop.set()
        loop.join()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem(lambda item: agent.mode[:100], None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(
            "Accept new jobs",
            toggle("accepting"),
            checked=lambda item: read_control(home).accepting,
        ),
        pystray.MenuItem(
            lambda item: "Resume training" if read_control(home).paused else "Pause training",
            toggle("paused"),
        ),
        pystray.MenuItem(
            lambda item: "Unfreeze" if read_control(home).frozen else "Freeze now (keeps memory)",
            toggle("frozen"),
        ),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Open job folder", open_jobs),
        pystray.MenuItem("Open log", open_log),
        pystray.MenuItem("Quit", quit_agent),
    )
    icon = pystray.Icon("balatro-rig", _icon_image(COLORS["idle"]), "Balatro rig", menu)

    def refresh(icon) -> None:
        icon.icon = _icon_image(COLORS[_kind(agent.mode)])
        icon.title = ("Balatro rig: " + agent.mode)[:127]
        icon.update_menu()

    def refresher(icon) -> None:
        icon.visible = True
        while not stop.wait(3):
            if not loop.is_alive():  # ``rig agent stop``: the loop saved the job and ended
                icon.stop()
                return
            with contextlib.suppress(Exception):  # cosmetic only
                refresh(icon)

    icon.run(setup=refresher)
