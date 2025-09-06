import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import requests
from flask import Flask, render_template, request, redirect, url_for, jsonify


OCTO_HOST = os.environ.get("OCTO_HOST", "http://rpi.local:5000")
OCTO_API_KEY = os.environ.get("OCTO_API_KEY", "kMOTNLbeGJt3fF9b8_x1heTYe9BFL52Ri1RJnkfRwbY")
CAPTURE_URL = os.environ.get("CAPTURE_URL", "http://rpi.local:8000/api/0/capture")
# MJPEG stream URL for live preview (used in template)
STREAM_URL = os.environ.get("STREAM_URL", "http://rpi.local:8000/stream/0.mjpg")


app = Flask(__name__)


@dataclass
class GridParams:
    scan_name: str = "scan"
    step_mm: float = 1.0
    n_rows: int = 3
    n_cols: int = 3
    serpentine: bool = True
    invert_x: bool = False
    invert_y: bool = False
    # Z offsets relative to center (mm)
    z_tl: float = 0.0
    z_tr: float = 0.0
    z_bl: float = 0.0
    z_br: float = 0.0


@dataclass
class JogConfig:
    x_inc: float = 1.0  # 0-10mm
    y_inc: float = 1.0  # 0-10mm
    z_inc: float = 0.1  # 0-1mm


@dataclass
class AppState:
    jog: JogConfig = field(default_factory=JogConfig)
    grid: GridParams = field(default_factory=GridParams)
    reference_mode: str = "center"  # or "top_left"
    scanning: bool = False
    status: str = "Idle"
    log: List[str] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    scan_thread: Optional[threading.Thread] = None
    # Current desired Z relative to center during scanning (for relative adjustments)
    current_desired_z: float = 0.0
    # Track cumulative XY relative to center to return at end
    curr_x_from_center: float = 0.0
    curr_y_from_center: float = 0.0
    # Motion/feed + settle
    feed_xy: int = 3000  # mm/min
    feed_z: int = 300    # mm/min
    settle_s: float = 1.0
    # Live position relative to current reference (center or top-left)
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    # Absolute coordinates in a center-based frame (center = 0,0,0)
    abs_x: float = 0.0
    abs_y: float = 0.0
    abs_z: float = 0.0


STATE = AppState()


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    STATE.log.append(f"[{ts}] {msg}")
    # Limit log size
    if len(STATE.log) > 500:
        STATE.log = STATE.log[-500:]


def octo_headers():
    return {"X-Api-Key": OCTO_API_KEY, "Content-Type": "application/json"}


def send_gcode(commands: List[str]):
    try:
        r = requests.post(
            f"{OCTO_HOST}/api/printer/command",
            headers=octo_headers(),
            json={"commands": commands},
            timeout=10,
        )
        if r.status_code >= 400:
            log(f"OctoPrint error {r.status_code}: {r.text}")
            return False
        return True
    except Exception as e:
        log(f"OctoPrint request failed: {e}")
        return False


def jog(dx=0.0, dy=0.0, dz=0.0):
    cmds: List[str] = ["G91"]  # relative mode always
    # Move XY (if needed)
    if abs(dx) > 1e-9 or abs(dy) > 1e-9:
        line = ["G0", f"F{int(STATE.feed_xy)}"]
        if abs(dx) > 1e-9:
            line.append(f"X{dx:.4f}")
        if abs(dy) > 1e-9:
            line.append(f"Y{dy:.4f}")
        cmds.append(" ".join(line))
    # Move Z (if needed)
    if abs(dz) > 1e-9:
        cmds.append(f"G0 F{int(STATE.feed_z)} Z{dz:.4f}")
    if len(cmds) == 1:
        return True
    ok = send_gcode(cmds)
    if ok:
        # Update live coordinates relative to current reference
        STATE.pos_x += dx
        STATE.pos_y += dy
        STATE.pos_z += dz
        # Update absolute coordinates in center frame
        STATE.abs_x += dx
        STATE.abs_y += dy
        STATE.abs_z += dz
    return ok


def capture_to(path: str) -> bool:
    try:
        with requests.get(CAPTURE_URL, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:
        log(f"Capture failed: {e}")
        return False


def sanitize_name(name: str) -> str:
    safe = "".join(ch for ch in name if ch.isalnum() or ch in ("-", "_", "."))
    return safe[:64] or "scan"


def corner_offsets(grid: GridParams):
    return {
        "tl": grid.z_tl,
        "tr": grid.z_tr,
        "bl": grid.z_bl,
        "br": grid.z_br,
    }


def desired_z_for(grid: GridParams, r: int, c: int) -> float:
    # Bilinear interpolation of corner Z offsets across the grid
    if grid.n_rows <= 1:
        v = 0.0
    else:
        v = r / (grid.n_rows - 1)
    if grid.n_cols <= 1:
        u = 0.0
    else:
        u = c / (grid.n_cols - 1)
    ztl = grid.z_tl
    ztr = grid.z_tr
    zbl = grid.z_bl
    zbr = grid.z_br
    z_top = ztl * (1 - u) + ztr * u
    z_bot = zbl * (1 - u) + zbr * u
    return z_top * (1 - v) + z_bot * v


def compute_top_left_offset(grid: GridParams):
    half_cols = (grid.n_cols - 1) / 2.0
    half_rows = (grid.n_rows - 1) / 2.0
    dx = -grid.step_mm * half_cols
    dy = grid.step_mm * half_rows
    if grid.invert_x:
        dx = -dx
    if grid.invert_y:
        dy = -dy
    return dx, dy


def scan_worker(grid: GridParams):
    STATE.scanning = True
    STATE.stop_event.clear()
    STATE.status = "Starting scan"
    STATE.current_desired_z = 0.0
    STATE.curr_x_from_center = 0.0
    STATE.curr_y_from_center = 0.0

    scan_dir = os.path.join("scans", sanitize_name(grid.scan_name))
    os.makedirs(scan_dir, exist_ok=True)

    dx_tl, dy_tl = compute_top_left_offset(grid)
    # Move from center to top-left
    if not jog(dx_tl, dy_tl, 0.0):
        STATE.status = "Failed to move to top-left"
        STATE.scanning = False
        return
    STATE.curr_x_from_center += dx_tl
    STATE.curr_y_from_center += dy_tl

    # Move Z to top-left desired offset relative to center
    desired_z = desired_z_for(grid, 0, 0)
    dz = desired_z - STATE.current_desired_z
    if abs(dz) > 1e-9:
        if not jog(0.0, 0.0, dz):
            STATE.status = "Failed to move Z"
            STATE.scanning = False
            return
        STATE.current_desired_z = desired_z

    # serpentine direction: True = left->right, False = right->left
    dir_right = True
    for r in range(grid.n_rows):
        if STATE.stop_event.is_set():
            STATE.status = "Scan stopped"
            break
        cols = range(grid.n_cols) if dir_right else range(grid.n_cols - 1, -1, -1)
        for idx, c in enumerate(cols):
            if STATE.stop_event.is_set():
                break
            STATE.status = f"Capturing r{r} c{c}"
            filename = os.path.join(scan_dir, f"r{r:04d}_c{c:04d}.jpeg")

            # Adjust Z for this point based on bilinear surface
            desired_z = desired_z_for(grid, r, c)
            dz = desired_z - STATE.current_desired_z
            if abs(dz) > 1e-9:
                if not jog(0.0, 0.0, dz):
                    STATE.status = "Failed to move Z"
                    STATE.scanning = False
                    return
                STATE.current_desired_z = desired_z

            # Optional settle time before capture
            time.sleep(max(0.0, STATE.settle_s))
            if not capture_to(filename):
                STATE.status = f"Capture failed at r{r} c{c}"
                STATE.scanning = False
                return
            log(f"Saved {filename}")

            # Move to next column (except after last col in this row)
            if idx != grid.n_cols - 1:
                step_x = grid.step_mm if dir_right else -grid.step_mm
                if grid.invert_x:
                    step_x = -step_x
                if not jog(step_x, 0.0, 0.0):
                    STATE.status = "XY move failed"
                    STATE.scanning = False
                    return
                STATE.curr_x_from_center += step_x

        # End of row: move down one row, and optionally return to left edge
        if r != grid.n_rows - 1:
            if not grid.serpentine:
                # Return to left edge before stepping Y
                back = -(grid.step_mm * (grid.n_cols - 1))
                if grid.invert_x:
                    back = -back
                if not jog(back, 0.0, 0.0):
                    STATE.status = "Return-to-left failed"
                    STATE.scanning = False
                    return
                STATE.curr_x_from_center += back
                dir_right = True
            else:
                dir_right = not dir_right

            step_y = -grid.step_mm
            if grid.invert_y:
                step_y = -step_y
            if not jog(0.0, step_y, 0.0):
                STATE.status = "Row step failed"
                STATE.scanning = False
                return
            STATE.curr_y_from_center += step_y

    # Return to center: undo XY and Z offsets
    if STATE.scanning and not STATE.stop_event.is_set():
        STATE.status = "Returning to center"
        if abs(STATE.current_desired_z) > 1e-9:
            jog(0.0, 0.0, -STATE.current_desired_z)
        if abs(STATE.curr_x_from_center) > 1e-9 or abs(STATE.curr_y_from_center) > 1e-9:
            jog(-STATE.curr_x_from_center, -STATE.curr_y_from_center, 0.0)
        STATE.current_desired_z = 0.0
        STATE.curr_x_from_center = 0.0
        STATE.curr_y_from_center = 0.0

    STATE.scanning = False
    if STATE.stop_event.is_set():
        STATE.status = "Stopped"
    else:
        STATE.status = "Done"


@app.route("/")
def index():
    return render_template("index.html", state=STATE, stream_url=STREAM_URL)


@app.post("/update_params")
def update_params():
    g = STATE.grid
    g.scan_name = sanitize_name(request.form.get("scan_name", g.scan_name))
    g.step_mm = max(0.0, float(request.form.get("step_mm", g.step_mm) or g.step_mm))
    g.n_rows = max(1, int(request.form.get("n_rows", g.n_rows) or g.n_rows))
    g.n_cols = max(1, int(request.form.get("n_cols", g.n_cols) or g.n_cols))
    g.serpentine = bool(request.form.get("serpentine"))
    g.invert_x = bool(request.form.get("invert_x"))
    g.invert_y = bool(request.form.get("invert_y"))
    g.z_tl = float(request.form.get("z_tl", g.z_tl) or g.z_tl)
    g.z_tr = float(request.form.get("z_tr", g.z_tr) or g.z_tr)
    g.z_bl = float(request.form.get("z_bl", g.z_bl) or g.z_bl)
    g.z_br = float(request.form.get("z_br", g.z_br) or g.z_br)

    j = STATE.jog
    j.x_inc = min(10.0, max(0.0, float(request.form.get("x_inc", j.x_inc) or j.x_inc)))
    j.y_inc = min(10.0, max(0.0, float(request.form.get("y_inc", j.y_inc) or j.y_inc)))
    j.z_inc = min(1.0, max(0.0, float(request.form.get("z_inc", j.z_inc) or j.z_inc)))

    # Feedrates and settle time
    fx = request.form.get("feed_xy")
    fz = request.form.get("feed_z")
    st = request.form.get("settle_s")
    if fx is not None and fx != "":
        try:
            STATE.feed_xy = max(1, min(60000, int(float(fx))))
        except Exception:
            pass
    if fz is not None and fz != "":
        try:
            STATE.feed_z = max(1, min(60000, int(float(fz))))
        except Exception:
            pass
    if st is not None and st != "":
        try:
            STATE.settle_s = max(0.0, min(10.0, float(st)))
        except Exception:
            pass

    ref = request.form.get("reference_mode")
    if ref in ("center", "top_left"):
        STATE.reference_mode = ref

    return redirect(url_for("index"))


@app.post("/jog")
def do_jog():
    axis = request.form.get("axis")
    direction = request.form.get("dir")
    inc = {
        "x": STATE.jog.x_inc,
        "y": STATE.jog.y_inc,
        "z": STATE.jog.z_inc,
    }.get(axis, 0.0)
    val = inc if direction == "+" else -inc
    dx = dy = dz = 0.0
    if axis == "x":
        dx = val if not STATE.grid.invert_x else -val
    elif axis == "y":
        dy = val if not STATE.grid.invert_y else -val
    elif axis == "z":
        dz = val
    ok = jog(dx, dy, dz)
    return jsonify({"ok": ok})


@app.post("/set_ref")
def set_ref():
    kind = request.form.get("kind")
    if kind in ("center", "top_left"):
        STATE.reference_mode = kind
        log(f"Reference set to: {kind} (assumes current position)")
        # Reset live position to (0,0,0) at new reference
        STATE.pos_x = 0.0
        STATE.pos_y = 0.0
        STATE.pos_z = 0.0
        # Set absolute coordinates in the center-based frame
        if kind == "center":
            STATE.abs_x = 0.0
            STATE.abs_y = 0.0
            STATE.abs_z = 0.0
        else:  # top_left
            dx_tl, dy_tl = compute_top_left_offset(STATE.grid)
            STATE.abs_x = dx_tl
            STATE.abs_y = dy_tl
    return redirect(url_for("index"))


@app.post("/goto")
def go_to():
    target = request.form.get("target")
    g = STATE.grid
    # Compute targets in a center-based frame
    dx_tl, dy_tl = compute_top_left_offset(g)
    dx_tr = dx_tl + (g.step_mm * (g.n_cols - 1) * (-1 if g.invert_x else 1))
    dy_tr = dy_tl
    dx_bl = dx_tl
    dy_bl = dy_tl + (g.step_mm * (g.n_rows - 1) * (1 if g.invert_y else -1))
    dx_br = dx_tr
    dy_br = dy_bl

    targets = {
        "center": (0.0, 0.0),
        "top_left": (dx_tl, dy_tl),
        "top_right": (dx_tr, dy_tr),
        "bottom_left": (dx_bl, dy_bl),
        "bottom_right": (dx_br, dy_br),
    }
    if target in targets:
        tx, ty = targets[target]
        # Delta from current absolute center-based coordinates
        dx = tx - STATE.abs_x
        dy = ty - STATE.abs_y
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            jog(dx, dy, 0.0)
    return redirect(url_for("index"))


@app.post("/start_scan")
def start_scan():
    if STATE.scanning:
        return redirect(url_for("index"))
    grid = STATE.grid
    STATE.status = "Queued"
    t = threading.Thread(target=scan_worker, args=(grid,), daemon=True)
    STATE.scan_thread = t
    t.start()
    return redirect(url_for("index"))


@app.post("/stop_scan")
def stop_scan():
    if STATE.scanning:
        STATE.stop_event.set()
    return redirect(url_for("index"))


@app.get("/status")
def status():
    return jsonify({
        "scanning": STATE.scanning,
        "status": STATE.status,
        "log": STATE.log[-50:],
        "pos": {
            "x": STATE.pos_x,
            "y": STATE.pos_y,
            "z": STATE.pos_z,
        },
        "feed_xy": STATE.feed_xy,
        "feed_z": STATE.feed_z,
        "settle_s": STATE.settle_s,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=True)
