import pygame
import pygame.gfxdraw
import sys
import math
import random
import cv2
import dlib
import imutils
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import threading
import requests
import time
import os
import json
import hashlib
import secrets
import subprocess
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime
import pandas as pd
import openpyxl
from openpyxl import Workbook, load_workbook

# Initialize Pygame
pygame.init()
mixer = pygame.mixer
mixer.init()

# Screen dimensions
WIDTH, HEIGHT = 1200, 700
screen = pygame.Surface((WIDTH, HEIGHT))
_info = pygame.display.Info()
_fit = min(1.0, (_info.current_w * 0.92) / WIDTH, (_info.current_h * 0.85) / HEIGHT)
windowed_size = (int(WIDTH * _fit), int(HEIGHT * _fit))
window = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
pygame.display.set_caption("Drowsiness Detection & Corporate Fatigue Management")
try:
    pygame.scrap.init()          # clipboard support
except Exception:
    pass
pygame.key.set_repeat(400, 35)   # hold a key (e.g. Backspace) to repeat
is_fullscreen = False
view_scale = 1.0
view_off = (0, 0)
view_size = (WIDTH, HEIGHT)

def update_view():
    global view_scale, view_off, view_size
    ww, wh = pygame.display.get_surface().get_size()
    view_scale = max(0.1, min(ww / WIDTH, wh / HEIGHT))
    view_size = (max(1, int(WIDTH * view_scale)), max(1, int(HEIGHT * view_scale)))
    view_off = ((ww - view_size[0]) // 2, (wh - view_size[1]) // 2)

def to_virtual(pos):
    return (int((pos[0] - view_off[0]) / view_scale), int((pos[1] - view_off[1]) / view_scale))

def get_mouse():
    return to_virtual(pygame.mouse.get_pos())

def toggle_fullscreen():
    global is_fullscreen
    is_fullscreen = not is_fullscreen
    if is_fullscreen:
        pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        pygame.display.set_mode(windowed_size, pygame.RESIZABLE)

# ==================== THEME ====================
BACKGROUND = (20, 18, 40)
PRIMARY = (106, 13, 173)
PRIMARY_LIGHT = (150, 70, 220)
SECONDARY = (58, 227, 116)
ACCENT = (255, 105, 97)
WARNING = (255, 165, 0)
WHITE = (240, 240, 255)
MUTED = (150, 150, 185)
LIGHT_BG = (40, 40, 60)
DARK_BG = (15, 15, 25)
CARD_BG = (34, 32, 64)

# Fonts
title_font = pygame.font.SysFont("arial", 48, bold=True)
heading_font = pygame.font.SysFont("arial", 34, bold=True)
subtitle_font = pygame.font.SysFont("arial", 28)
button_font = pygame.font.SysFont("arial", 24)
input_font = pygame.font.SysFont("arial", 22)
small_font = pygame.font.SysFont("arial", 18)
tiny_font = pygame.font.SysFont("arial", 14)
big_num_font = pygame.font.SysFont("arial", 40, bold=True)

current_mar_value = 0.0   # highest MAR among visible faces (used by settings preview)
current_ear_value = 0.0   # lowest EAR among visible faces (used by settings preview)

# ==================== SETTINGS STORE ====================
SETTINGS_FILE = "settings.json"
settings_lock = threading.Lock()

DEFAULT_SETTINGS = {
    "telegram": {
        "bot_token": "",
        "chat_id": "",
        "enabled": True,
        "eye_alerts": True,
        "yawn_alerts": True,
    },
    "email": {
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "username": "",
        "password": "",
        "recipient": "",
        "enabled": False,
        "use_tls": True,
    },
    "thresholds": {
        "eye_thresh": 0.25,
        "mouth_thresh": 0.38,
        "frame_check": 20,
        "alert_cooldown": 300,
    },
}

def _deep_merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def load_settings():
    with settings_lock:
        if not os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_SETTINGS, f, indent=2)
            return json.loads(json.dumps(DEFAULT_SETTINGS))
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return _deep_merge(DEFAULT_SETTINGS, data)
        except Exception:
            return json.loads(json.dumps(DEFAULT_SETTINGS))

def save_settings(data):
    with settings_lock:
        merged = _deep_merge(DEFAULT_SETTINGS, data)
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
        os.replace(tmp, SETTINGS_FILE)
        return merged

SETTINGS = load_settings()

# Detection variables (populated from SETTINGS via apply_settings_to_runtime)
EYE_THRESH = 0.25
MOUTH_THRESH = 0.38
frame_check = 20
alert_cooldown = 300

TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""
TELEGRAM_API_URL = ""

def apply_settings_to_runtime():
    global EYE_THRESH, MOUTH_THRESH, frame_check, alert_cooldown
    global TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_API_URL
    EYE_THRESH = float(SETTINGS["thresholds"]["eye_thresh"])
    MOUTH_THRESH = float(SETTINGS["thresholds"]["mouth_thresh"])
    frame_check = int(SETTINGS["thresholds"]["frame_check"])
    alert_cooldown = int(SETTINGS["thresholds"]["alert_cooldown"])
    TELEGRAM_BOT_TOKEN = SETTINGS["telegram"]["bot_token"] or os.environ.get("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID = SETTINGS["telegram"]["chat_id"] or os.environ.get("TELEGRAM_CHAT_ID", "")
    TELEGRAM_API_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

# Drowsiness detection runtime
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]

cap = None
drowsiness_thread = None
is_detecting = False
detect_gen = 0     # bumped on every start/stop so an old detection thread can never touch a new session
camera_frame = None

# Session totals (all faces combined)
alert_count = 0
yawn_count = 0
drowsy_count = 0

last_print_time = 0
print_interval = 2

EXCEL_FILE = "drowsiness_log.xlsx"
excel_lock = threading.Lock()
SNAPSHOT_DIR = "snapshots"

session_start = None
events_feed = []   # (time_str, event_type, face_no)

# ==================== MULTI-FACE TRACKING ====================
# Each tracked face gets a stable number (1, 2, 3 ...) that is reused when a face leaves.
faces = {}                 # face_id -> state dict
faces_lock = threading.Lock()
MAX_FACE_DIST = 90         # px (in the 450px-wide detection frame) to match a face to a track
FACE_TIMEOUT = 5.0         # seconds before a lost face number is released
MAR_WINDOW = 5
YAWN_FRAMES = 10

def new_face_state(center, now):
    return {
        "center": center,
        "last_seen": now,
        "visible": True,
        "ear": 0.0,
        "mar": 0.0,
        "mar_values": [],
        "eye_status": "Open",
        "mouth_status": "Closed",
        "flag": 0,
        "yawn_flag": 0,
        "eye_alerted": False,
        "alerts": 0,
        "yawns": 0,
        "last_eye_alert": 0.0,
        "last_yawn_alert": 0.0,
    }

def assign_ids(centers, now):
    """Match detected face centers to existing tracks (nearest first); create new tracks for the rest."""
    ids = [None] * len(centers)
    used = set()
    pairs = sorted(
        (math.hypot(c[0] - f["center"][0], c[1] - f["center"][1]), i, fid)
        for i, c in enumerate(centers) for fid, f in faces.items()
    )
    for d, i, fid in pairs:
        if d > MAX_FACE_DIST:
            break
        if ids[i] is None and fid not in used:
            ids[i] = fid
            used.add(fid)
    for i, c in enumerate(centers):
        if ids[i] is None:
            fid = 1
            while fid in faces:
                fid += 1
            faces[fid] = new_face_state(c, now)
            ids[i] = fid
    return ids

def _cooldown_ok(st, key, now):
    if now - st[key] < alert_cooldown:
        return False
    st[key] = now
    return True

def update_faces(meas):
    """Update all face states for one frame. Returns a list of notifications to send: [(type, face_id)]."""
    global alert_count, yawn_count, drowsy_count, current_ear_value, current_mar_value
    now = time.time()
    pending = []

    for fid in [k for k, f in faces.items() if now - f["last_seen"] > FACE_TIMEOUT]:
        del faces[fid]

    ids = assign_ids([m["center"] for m in meas], now)
    seen = set()

    for m, fid in zip(meas, ids):
        m["id"] = fid
        seen.add(fid)
        st = faces[fid]
        st["center"] = m["center"]
        st["last_seen"] = now
        st["visible"] = True
        st["ear"] = m["ear"]

        st["mar_values"].append(m["mar"])
        if len(st["mar_values"]) > MAR_WINDOW:
            st["mar_values"].pop(0)
        st["mar"] = sum(st["mar_values"]) / len(st["mar_values"])

        # --- eyes ---
        if m["ear"] < EYE_THRESH:
            st["flag"] += 1
            st["eye_status"] = "Closed"
            if st["flag"] >= frame_check:
                if not st["eye_alerted"]:
                    st["eye_alerted"] = True
                    st["alerts"] += 1
                    alert_count += 1
                    drowsy_count += 1
                if st["flag"] % frame_check == 0:
                    try:
                        mixer.music.play()
                    except Exception:
                        pass
                    if _cooldown_ok(st, "last_eye_alert", now):
                        pending.append(("eye", fid))
        else:
            st["flag"] = 0
            st["eye_alerted"] = False
            st["eye_status"] = "Open"

        # --- mouth / yawn ---
        if st["mar"] > MOUTH_THRESH:
            st["mouth_status"] = "Open"
            st["yawn_flag"] += 1
            if st["yawn_flag"] >= YAWN_FRAMES:
                st["yawns"] += 1
                yawn_count += 1
                st["yawn_flag"] = 0
                if _cooldown_ok(st, "last_yawn_alert", now):
                    pending.append(("yawn", fid))
        else:
            st["mouth_status"] = "Closed"
            st["yawn_flag"] = max(0, st["yawn_flag"] - 2)

        m["eye_status"] = st["eye_status"]
        m["mouth_status"] = st["mouth_status"]
        m["smoothed_mar"] = st["mar"]

    for fid, st in faces.items():
        if fid not in seen:
            st["visible"] = False
            st["flag"] = 0
            st["yawn_flag"] = 0
            st["eye_status"] = "N/A"
            st["mouth_status"] = "N/A"

    if meas:
        current_ear_value = min(m["ear"] for m in meas)
        current_mar_value = max(m["smoothed_mar"] for m in meas)
    else:
        current_ear_value = 0.0
        current_mar_value = 0.0

    return pending

def get_faces_snapshot():
    with faces_lock:
        return {fid: {k: v for k, v in st.items() if k != "mar_values"} for fid, st in faces.items()}

def face_fatigue(st):
    closed = 20 if (st.get("visible") and st.get("eye_status") == "Closed") else 0
    return min(100, st["alerts"] * 25 + st["yawns"] * 10 + closed)

# ==================== USERS ====================
USERS_FILE = "users.json"
users_lock = threading.Lock()

def _ensure_user_file():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump({"users": {}}, f, indent=2)

def load_users():
    _ensure_user_file()
    with users_lock:
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("users", {})
        except Exception:
            with open(USERS_FILE, "w", encoding="utf-8") as f:
                json.dump({"users": {}}, f, indent=2)
            return {}

def save_users(users_dict):
    with users_lock:
        data = {"users": users_dict}
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

def hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    return hashlib.sha256(salt + password.encode("utf-8")).hexdigest()

def create_user(username: str, password: str, is_admin: bool = False) -> bool:
    username = username.strip()
    if not username or not password:
        return False
    users = load_users()
    if username in users:
        return False
    salt_hex = secrets.token_hex(16)
    pwd_hash = hash_password(password, salt_hex)
    users[username] = {
        "salt": salt_hex,
        "password_hash": pwd_hash,
        "is_admin": is_admin,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    save_users(users)
    return True

def verify_user(username: str, password: str) -> bool:
    users = load_users()
    user = users.get(username)
    if not user:
        return False
    calc_hash = hash_password(password, user["salt"])
    return secrets.compare_digest(calc_hash, user["password_hash"])

def is_admin(username):
    if not username:
        return False
    return bool(load_users().get(username, {}).get("is_admin", False))

def bootstrap_admin():
    users = load_users()
    if not any(u.get("is_admin") for u in users.values()):
        create_user("admin", "admin123", is_admin=True)
        print("Created default admin account: admin / admin123 (CHANGE THIS)")

# ==================== EXCEL LOGGING ====================
def initialize_excel():
    if not os.path.exists(EXCEL_FILE):
        df = pd.DataFrame(columns=["Timestamp", "Username", "Face", "Event_Type", "Details", "Snapshot"])
        df.to_excel(EXCEL_FILE, index=False)
        print("Excel log file created")

def log_to_excel(event_type, details, face_no="", snapshot_path=""):
    try:
        with excel_lock:
            df = pd.read_excel(EXCEL_FILE)
            new_row = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Username": current_user,
                "Face": face_no,
                "Event_Type": event_type,
                "Details": details,
                "Snapshot": snapshot_path,
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_excel(EXCEL_FILE, index=False)
        print(f"Logged to Excel: Face {face_no} {event_type} - {details}")
        events_feed.insert(0, (datetime.now().strftime("%H:%M:%S"), event_type, face_no))
        del events_feed[6:]
    except Exception as e:
        print(f"Error logging to Excel: {e}")

def view_logs():
    try:
        if os.path.exists(EXCEL_FILE):
            if hasattr(os, "startfile"):
                os.startfile(EXCEL_FILE)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", EXCEL_FILE])
        else:
            print("No log file found")
            show_toast("No log file found yet", "warn")
    except Exception as e:
        print(f"Error opening log file: {e}")

current_user = None

# UI states
LOGIN_STATE = 0
SIGNUP_STATE = 1
DASHBOARD_STATE = 2
SETTINGS_STATE = 3
current_state = LOGIN_STATE
fade_alpha = 255

settings_tab = "telegram"

try:
    mixer.music.load("music.wav")
except:
    print("Alert sound file not found. Alerts will be silent.")

# ==================== UI HELPERS ====================
def lerp(a, b, t):
    return a + (b - a) * t

def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))

def draw_alpha_rect(surface, color, rect, radius=12, alpha=180, border=None, border_w=2):
    rect = pygame.Rect(rect)
    s = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=radius)
    if border:
        pygame.draw.rect(s, (*border, min(255, alpha + 60)), s.get_rect(), border_w, border_radius=radius)
    surface.blit(s, rect.topleft)

def draw_card(surface, rect, title=None):
    rect = pygame.Rect(rect)
    shadow = rect.move(0, 6)
    draw_alpha_rect(surface, (0, 0, 0), shadow, 18, 70)
    draw_alpha_rect(surface, CARD_BG, rect, 18, 210, border=(90, 80, 150), border_w=1)
    if title:
        t = small_font.render(title.upper(), True, MUTED)
        surface.blit(t, (rect.x + 20, rect.y + 14))

def draw_bar(surface, x, y, w, h, frac, color, marker=None):
    frac = max(0.0, min(1.0, frac))
    pygame.draw.rect(surface, (20, 20, 40), (x, y, w, h), border_radius=h // 2)
    if frac > 0:
        pygame.draw.rect(surface, color, (x, y, max(h, int(w * frac)), h), border_radius=h // 2)
    if marker is not None:
        mx = x + int(w * max(0.0, min(1.0, marker)))
        pygame.draw.line(surface, WHITE, (mx, y - 4), (mx, y + h + 4), 2)

def make_gradient():
    surf = pygame.Surface((WIDTH, HEIGHT))
    top, bot = (16, 14, 36), (44, 18, 78)
    for yy in range(HEIGHT):
        pygame.draw.line(surf, lerp_color(top, bot, yy / HEIGHT), (0, yy), (WIDTH, yy))
    return surf

GRADIENT_BG = make_gradient()

class Particle:
    def __init__(self):
        self.x = random.uniform(0, WIDTH)
        self.y = random.uniform(0, HEIGHT)
        self.vx = random.uniform(-0.4, 0.4)
        self.vy = random.uniform(-0.4, 0.4)
        self.r = random.randint(1, 3)

    def move(self):
        self.x += self.vx
        self.y += self.vy
        if self.x < 0 or self.x > WIDTH:
            self.vx *= -1
        if self.y < 0 or self.y > HEIGHT:
            self.vy *= -1

particles = [Particle() for _ in range(55)]

def draw_background(surface):
    surface.blit(GRADIENT_BG, (0, 0))
    mx, my = get_mouse()
    for p in particles:
        p.move()
    for i, p in enumerate(particles):
        for q in particles[i + 1:]:
            d = math.hypot(p.x - q.x, p.y - q.y)
            if d < 110:
                c = lerp_color((30, 24, 60), (110, 80, 190), 1 - d / 110)
                pygame.draw.line(surface, c, (p.x, p.y), (q.x, q.y), 1)
        dm = math.hypot(p.x - mx, p.y - my)
        if dm < 150:
            c = lerp_color((60, 50, 110), SECONDARY, 1 - dm / 150)
            pygame.draw.line(surface, c, (p.x, p.y), (mx, my), 1)
        pygame.draw.circle(surface, (130, 100, 210), (int(p.x), int(p.y)), p.r)

toasts = []

def show_toast(text, kind="info"):
    toasts.append({"text": text, "kind": kind, "born": time.time()})
    del toasts[:-3]

def draw_toasts(surface):
    now = time.time()
    colors = {"info": PRIMARY_LIGHT, "ok": SECONDARY, "warn": WARNING, "err": ACCENT}
    y = 20
    for t in toasts[:]:
        age = now - t["born"]
        if age > 3.2:
            toasts.remove(t)
            continue
        slide = min(1.0, age / 0.25)
        fade = min(1.0, (3.2 - age) / 0.4)
        txt = input_font.render(t["text"], True, WHITE)
        w, h = txt.get_width() + 50, 46
        x = WIDTH // 2 - w // 2
        yy = y - (1 - slide) * 60
        draw_alpha_rect(surface, (20, 18, 40), (x, yy, w, h), 12, int(235 * fade), border=colors[t["kind"]], border_w=2)
        pygame.draw.circle(surface, colors[t["kind"]], (x + 20, int(yy + h / 2)), 6)
        surface.blit(txt, (x + 36, yy + (h - txt.get_height()) // 2))
        y += h + 8

class Button:
    def __init__(self, x, y, width, height, text, color, hover_color, action=None, ghost=False, font=None):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.color = color
        self.hover_color = hover_color
        self.action = action
        self.is_hovered = False
        self.ghost = ghost
        self.font = font
        self.anim = 0.0
        self.press = 0.0

    def draw(self, surface):
        grow = int(self.anim * 6 - self.press * 4)
        r = self.rect.inflate(grow, grow // 2)
        draw_alpha_rect(surface, (0, 0, 0), r.move(0, 4), 14, int(60 + 40 * self.anim))
        if self.ghost:
            draw_alpha_rect(surface, self.hover_color, r, 14, int(self.anim * 200), border=self.hover_color, border_w=2)
        else:
            col = lerp_color(self.color, self.hover_color, self.anim)
            pygame.draw.rect(surface, col, r, border_radius=14)
            pygame.draw.rect(surface, WHITE, r, 2, border_radius=14)
        text_surf = (self.font or button_font).render(self.text, True, WHITE)
        surface.blit(text_surf, text_surf.get_rect(center=r.center))

    def update(self, mouse_pos):
        self.is_hovered = self.rect.collidepoint(mouse_pos)
        self.anim = lerp(self.anim, 1.0 if self.is_hovered else 0.0, 0.25)
        self.press = max(0.0, self.press - 0.1)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.is_hovered:
            self.press = 1.0
            if self.action:
                self.action()
            return True
        return False

def get_clipboard():
    """Read text from the system clipboard (pygame.scrap first, tkinter as fallback)."""
    try:
        data = pygame.scrap.get(pygame.SCRAP_TEXT)
        if data:
            if isinstance(data, bytes):
                data = data.decode("utf-8", errors="ignore")
            return data.replace("\x00", "")
    except Exception:
        pass
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        try:
            return r.clipboard_get()
        finally:
            r.destroy()
    except Exception:
        return ""

def set_clipboard(text):
    try:
        pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
        return
    except Exception:
        pass
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        r.clipboard_clear()
        r.clipboard_append(text)
        r.update()
        r.destroy()
    except Exception:
        pass

class InputBox:
    def __init__(self, x, y, width, height, text='', is_password=False, label='', placeholder='', on_submit=None):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.is_password = is_password
        self.active = False
        self.blink = True
        self.blink_timer = 0
        self.label = label
        self.placeholder = placeholder
        self.on_submit = on_submit
        self.show = False
        self.selected = False
        self.focus_anim = 0.0
        self.eye_rect = pygame.Rect(x + width - 56, y + 8, 48, height - 16)

    def paste(self):
        txt = get_clipboard()
        if not txt:
            return
        txt = txt.replace("\r", "").replace("\n", "").replace("\t", " ")
        txt = "".join(ch for ch in txt if ch.isprintable()).strip()
        if self.selected:
            self.text = ""
            self.selected = False
        self.text = (self.text + txt)[:256]

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.is_password and self.eye_rect.collidepoint(event.pos):
                self.show = not self.show
                return True
            self.selected = False
            if event.button == 3 and self.rect.collidepoint(event.pos):
                self.active = True          # right-click = paste
                self.paste()
                return True
            self.active = self.rect.collidepoint(event.pos)
            return self.active

        if event.type == pygame.KEYDOWN and self.active:
            ctrl = event.mod & (pygame.KMOD_CTRL | pygame.KMOD_META)
            can_copy = (not self.is_password) or self.show
            if (ctrl and event.key == pygame.K_v) or (event.mod & pygame.KMOD_SHIFT and event.key == pygame.K_INSERT):
                self.paste()
                return True
            if ctrl and event.key == pygame.K_c:
                if can_copy and self.text:
                    set_clipboard(self.text)
                return True
            if ctrl and event.key == pygame.K_x:
                if can_copy and self.text:
                    set_clipboard(self.text)
                    self.text = ""
                    self.selected = False
                return True
            if ctrl and event.key == pygame.K_a:
                self.selected = bool(self.text)
                return True
            if ctrl:
                return True

            if event.key == pygame.K_BACKSPACE:
                if self.selected:
                    self.text = ""
                    self.selected = False
                else:
                    self.text = self.text[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.on_submit:
                    self.on_submit()
            elif event.key == pygame.K_TAB:
                pass
            else:
                if event.unicode and event.unicode.isprintable():
                    if self.selected:
                        self.text = ""
                        self.selected = False
                    if len(self.text) < 256:
                        self.text += event.unicode
            return True
        return False

    def update(self):
        self.focus_anim = lerp(self.focus_anim, 1.0 if self.active else 0.0, 0.2)
        if self.active:
            self.blink_timer += 1
            if self.blink_timer > 30:
                self.blink = not self.blink
                self.blink_timer = 0

    def draw(self, surface):
        lab = small_font.render(self.label, True, lerp_color(MUTED, SECONDARY, self.focus_anim))
        surface.blit(lab, (self.rect.x + 4, self.rect.y - 24))

        if self.focus_anim > 0.05:
            draw_alpha_rect(surface, SECONDARY, self.rect.inflate(10, 10), 14, int(50 * self.focus_anim))
        draw_alpha_rect(surface, (26, 24, 58), self.rect, 10, 255)
        border = lerp_color((90, 80, 150), SECONDARY, self.focus_anim)
        pygame.draw.rect(surface, border, self.rect, 2, border_radius=10)

        if self.text:
            shown = self.text if (not self.is_password or self.show) else '*' * len(self.text)
            col = WHITE
        else:
            shown = self.placeholder
            col = (130, 130, 170)
        text_surf = input_font.render(shown, True, col)
        avail = self.rect.width - 28 - (56 if self.is_password else 0)
        tx = self.rect.x + 14
        ty = self.rect.y + (self.rect.height - text_surf.get_height()) // 2
        tw, th = text_surf.get_size()
        area_w = max(1, min(tw, avail))
        area = pygame.Rect(tw - area_w if self.text else 0, 0, area_w, th)
        if self.selected and self.text:
            draw_alpha_rect(surface, SECONDARY, (tx - 2, ty - 2, area_w + 4, th + 4), 4, 90)
        surface.blit(text_surf, (tx, ty), area)
        if self.active and self.blink:
            cx = tx + (area_w + 2 if self.text else 0)
            pygame.draw.line(surface, SECONDARY, (cx, self.rect.y + 10), (cx, self.rect.bottom - 10), 2)

        if self.is_password:
            hov = self.eye_rect.collidepoint(get_mouse())
            t = tiny_font.render("HIDE" if self.show else "SHOW", True, SECONDARY if hov else MUTED)
            surface.blit(t, t.get_rect(center=self.eye_rect.center))

# ==================== AUTH UI ====================
def _submit_login():
    perform_login()

def _submit_signup():
    perform_signup()

login_username_box = InputBox(720, 215, 360, 46, label="Username", placeholder="Enter your username", on_submit=_submit_login)
login_password_box = InputBox(720, 305, 360, 46, is_password=True, label="Password", placeholder="Enter your password", on_submit=_submit_login)
signup_username_box = InputBox(720, 170, 360, 46, label="Username", placeholder="Choose a username", on_submit=_submit_signup)
signup_password_box = InputBox(720, 255, 360, 46, is_password=True, label="Password", placeholder="Create a password", on_submit=_submit_signup)
signup_confirm_box = InputBox(720, 340, 360, 46, is_password=True, label="Confirm Password", placeholder="Repeat your password", on_submit=_submit_signup)

LOGIN_BOXES = [login_username_box, login_password_box]
SIGNUP_BOXES = [signup_username_box, signup_password_box, signup_confirm_box]

# ==================== SETTINGS UI ====================
tg_token_box = InputBox(120, 230, 700, 44, label="Bot Token", placeholder="123456:ABC-DEF...")
tg_chat_box = InputBox(120, 320, 700, 44, label="Chat ID", placeholder="-1001234567890")
tg_enabled_box = InputBox(120, 410, 140, 44, text="true", label="Enabled")
tg_eye_box = InputBox(300, 410, 140, 44, text="true", label="Eye Alerts")
tg_yawn_box = InputBox(480, 410, 140, 44, text="true", label="Yawn Alerts")

em_host_box = InputBox(120, 230, 340, 44, label="SMTP Host", placeholder="smtp.gmail.com")
em_port_box = InputBox(480, 230, 140, 44, label="Port", placeholder="587")
em_user_box = InputBox(120, 320, 340, 44, label="Username", placeholder="you@company.com")
em_pass_box = InputBox(480, 320, 340, 44, is_password=True, label="Password / App Password")
em_rcpt_box = InputBox(120, 410, 340, 44, label="Recipient", placeholder="supervisor@company.com")
em_enabled_box = InputBox(480, 410, 140, 44, label="Enabled")
em_tls_box = InputBox(640, 410, 140, 44, label="Use TLS")

th_eye_box = InputBox(120, 260, 200, 44, label="Eye Threshold (EAR)", placeholder="0.25")
th_mouth_box = InputBox(340, 260, 200, 44, label="Mouth Threshold (MAR)", placeholder="0.38")
th_frames_box = InputBox(120, 350, 200, 44, label="Frame Check", placeholder="20")
th_cooldown_box = InputBox(340, 350, 200, 44, label="Alert Cooldown (sec)", placeholder="300")

TG_BOXES = [tg_token_box, tg_chat_box, tg_enabled_box, tg_eye_box, tg_yawn_box]
EM_BOXES = [em_host_box, em_port_box, em_user_box, em_pass_box, em_rcpt_box, em_enabled_box, em_tls_box]
TH_BOXES = [th_eye_box, th_mouth_box, th_frames_box, th_cooldown_box]
SETTINGS_BOXES = TG_BOXES + EM_BOXES + TH_BOXES

def _b(v):
    return "true" if v else "false"

def _parse_bool(s, default=False):
    s = (s or "").strip().lower()
    if s in ("true", "1", "yes", "on", "y"):
        return True
    if s in ("false", "0", "no", "off", "n"):
        return False
    return default

def load_settings_into_boxes():
    tg = SETTINGS["telegram"]
    em = SETTINGS["email"]
    th = SETTINGS["thresholds"]
    tg_token_box.text = tg.get("bot_token", "")
    tg_chat_box.text = tg.get("chat_id", "")
    tg_enabled_box.text = _b(tg.get("enabled", True))
    tg_eye_box.text = _b(tg.get("eye_alerts", True))
    tg_yawn_box.text = _b(tg.get("yawn_alerts", True))

    em_host_box.text = em.get("smtp_host", "")
    em_port_box.text = str(em.get("smtp_port", 587))
    em_user_box.text = em.get("username", "")
    em_pass_box.text = em.get("password", "")
    em_rcpt_box.text = em.get("recipient", "")
    em_enabled_box.text = _b(em.get("enabled", False))
    em_tls_box.text = _b(em.get("use_tls", True))

    th_eye_box.text = str(th.get("eye_thresh", 0.25))
    th_mouth_box.text = str(th.get("mouth_thresh", 0.38))
    th_frames_box.text = str(th.get("frame_check", 20))
    th_cooldown_box.text = str(th.get("alert_cooldown", 300))

def collect_settings_from_boxes():
    def f(s, d):
        try:
            return float(s)
        except Exception:
            return d

    return {
        "telegram": {
            "bot_token": tg_token_box.text.strip(),
            "chat_id": tg_chat_box.text.strip(),
            "enabled": _parse_bool(tg_enabled_box.text, True),
            "eye_alerts": _parse_bool(tg_eye_box.text, True),
            "yawn_alerts": _parse_bool(tg_yawn_box.text, True),
        },
        "email": {
            "smtp_host": em_host_box.text.strip(),
            "smtp_port": int(f(em_port_box.text, 587)),
            "username": em_user_box.text.strip(),
            "password": em_pass_box.text,
            "recipient": em_rcpt_box.text.strip(),
            "enabled": _parse_bool(em_enabled_box.text, False),
            "use_tls": _parse_bool(em_tls_box.text, True),
        },
        "thresholds": {
            "eye_thresh": f(th_eye_box.text, 0.25),
            "mouth_thresh": f(th_mouth_box.text, 0.38),
            "frame_check": int(f(th_frames_box.text, 20)),
            "alert_cooldown": int(f(th_cooldown_box.text, 300)),
        },
    }

def save_settings_from_boxes():
    global SETTINGS
    SETTINGS = save_settings(collect_settings_from_boxes())
    apply_settings_to_runtime()
    show_toast("Settings saved", "ok")

def test_telegram():
    token = tg_token_box.text.strip()
    chat = tg_chat_box.text.strip()
    if not token or not chat:
        show_toast("Enter bot token and chat ID first", "warn")
        return
    def _send():
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat, "text": "✅ Test message from Fatigue Monitor settings"},
                timeout=10,
            )
            ok = r.status_code == 200 and r.json().get("ok")
            show_toast("Telegram test sent" if ok else f"Telegram error: {r.text[:60]}", "ok" if ok else "err")
        except Exception as e:
            show_toast(f"Telegram test failed: {e}", "err")
    threading.Thread(target=_send, daemon=True).start()

def test_email():
    def _send():
        original = dict(SETTINGS["email"])
        try:
            SETTINGS["email"] = collect_settings_from_boxes()["email"]
            ok = send_email_alert("✅ Test message from Fatigue Monitor settings", subject="[Fatigue Monitor] Test")
            show_toast("Email test sent" if ok else "Email test failed (see console)", "ok" if ok else "err")
        finally:
            SETTINGS["email"] = original
    threading.Thread(target=_send, daemon=True).start()

def set_settings_tab(tab):
    global settings_tab
    settings_tab = tab
    for b in SETTINGS_BOXES:
        b.active = False
    if tab == "telegram" and TG_BOXES:
        TG_BOXES[0].active = True
    elif tab == "email" and EM_BOXES:
        EM_BOXES[0].active = True
    elif tab == "thresholds" and TH_BOXES:
        TH_BOXES[0].active = True

def open_settings():
    if not is_admin(current_user):
        show_toast("Admin access required", "err")
        return
    load_settings_into_boxes()
    set_state(SETTINGS_STATE)

def back_from_settings():
    set_state(DASHBOARD_STATE)

# ==================== AUTH/STATE ====================
def set_state(new_state):
    global current_state, fade_alpha
    current_state = new_state
    fade_alpha = 255
    for b in LOGIN_BOXES + SIGNUP_BOXES + SETTINGS_BOXES:
        b.active = False
    if new_state == LOGIN_STATE:
        login_username_box.active = True
    elif new_state == SIGNUP_STATE:
        signup_username_box.active = True
    elif new_state == SETTINGS_STATE:
        if settings_tab == "telegram" and TG_BOXES:
            TG_BOXES[0].active = True
        elif settings_tab == "email" and EM_BOXES:
            EM_BOXES[0].active = True
        elif settings_tab == "thresholds" and TH_BOXES:
            TH_BOXES[0].active = True

def switch_to_login():
    set_state(LOGIN_STATE)

def switch_to_signup():
    set_state(SIGNUP_STATE)

def perform_login():
    global current_user, session_start
    username = login_username_box.text.strip()
    password = login_password_box.text
    if verify_user(username, password):
        current_user = username
        session_start = time.time()
        events_feed.clear()
        login_password_box.text = ""
        set_state(DASHBOARD_STATE)
        show_toast(f"Welcome back, {username}!", "ok")
        start_detection()
    else:
        print("Login failed!")
        show_toast("Login failed - check username/password", "err")

def perform_signup():
    username = signup_username_box.text.strip()
    password = signup_password_box.text
    confirm = signup_confirm_box.text

    if not username or not password:
        show_toast("Username and password required", "err")
        return
    if password != confirm:
        show_toast("Passwords do not match", "err")
        return
    if create_user(username, password):
        signup_password_box.text = ""
        signup_confirm_box.text = ""
        switch_to_login()
        show_toast("Account created! Please login.", "ok")
    else:
        show_toast("Username already exists", "err")

def logout():
    global current_user
    stop_detection(announce=False)
    current_user = None
    set_state(LOGIN_STATE)
    show_toast("Logged out", "info")

def start_detection(reset_counts=True):
    global is_detecting, drowsiness_thread, cap, detect_gen
    global alert_count, yawn_count, drowsy_count, camera_frame
    if is_detecting:
        return
    # let a previously stopped thread finish releasing the camera
    if drowsiness_thread is not None and drowsiness_thread.is_alive():
        drowsiness_thread.join(timeout=2)
    with faces_lock:
        faces.clear()
    if reset_counts:
        alert_count = yawn_count = drowsy_count = 0
    camera_frame = None
    detect_gen += 1
    gen = detect_gen
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Camera not found!")
        show_toast("Camera not found!", "err")
        is_detecting = False
        return
    cap = cam
    is_detecting = True
    drowsiness_thread = threading.Thread(target=detect_drowsiness, args=(cam, gen), daemon=True)
    drowsiness_thread.start()

def stop_detection(announce=True):
    """Stop the camera and face detection (stays logged in)."""
    global is_detecting, detect_gen, camera_frame, current_ear_value, current_mar_value
    is_detecting = False
    detect_gen += 1           # tells the running thread to exit and release the camera
    camera_frame = None
    current_ear_value = 0.0
    current_mar_value = 0.0
    with faces_lock:
        faces.clear()
    if announce:
        show_toast("Detection stopped", "warn")

def toggle_detection():
    if is_detecting:
        stop_detection()
    elif current_user:
        start_detection(reset_counts=False)
        if is_detecting:
            show_toast("Detection started", "ok")

# ==================== ALERTS (with numbered photo) ====================
def send_email_alert(message, jpg=None, subject=None, filename="alert.jpg"):
    """Send an email, optionally with the snapshot attached. Returns True on success."""
    cfg = SETTINGS["email"]
    if not (cfg.get("username") and cfg.get("password") and cfg.get("recipient")):
        print("Email enabled but incomplete configuration; skipping.")
        return False
    try:
        msg = MIMEMultipart()
        msg["Subject"] = subject or f"[Fatigue Alert] {current_user}"
        msg["From"] = cfg["username"]
        msg["To"] = cfg["recipient"]
        msg.attach(MIMEText(message, "plain", "utf-8"))
        if jpg:
            img = MIMEImage(jpg, _subtype="jpeg")
            img.add_header("Content-Disposition", "attachment", filename=filename)
            msg.attach(img)

        server = smtplib.SMTP(cfg["smtp_host"], int(cfg["smtp_port"]), timeout=20)
        if cfg.get("use_tls", True):
            server.starttls()
        server.login(cfg["username"], cfg["password"])
        server.send_message(msg)
        server.quit()
        print("Email alert sent.")
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False

def send_telegram_photo(message, jpg, face_no):
    """Send the snapshot with a caption to Telegram (falls back to text if there is no image)."""
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Telegram not configured. Alert logged only.")
        return
    try:
        if jpg:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": message[:1000]},
                files={"photo": (f"face_{face_no}_alert.jpg", jpg, "image/jpeg")},
                timeout=25,
            )
        else:
            requests.post(TELEGRAM_API_URL, data={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)
        print(f"Telegram alert sent for Face {face_no}")
    except Exception as e:
        print(f"Failed to send Telegram alert: {e}")

def build_snapshot(orig, meas, alert_fid, alert_type, scale):
    """Full-resolution photo with every face boxed and numbered; the alerting face is highlighted in red."""
    img = orig.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for m in meas:
        l, t, r, b = [int(v * scale) for v in m["rect"]]
        is_alert = m["id"] == alert_fid
        col = (0, 0, 255) if is_alert else (0, 200, 0)
        cv2.rectangle(img, (l, t), (r, b), col, 3 if is_alert else 2)
        label = f"Face {m['id']}" + (f" - {alert_type.upper()} ALERT" if is_alert else "")
        (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
        ty = max(th + 10, t - 6)
        cv2.rectangle(img, (l, ty - th - 6), (l + tw + 8, ty + 4), col, -1)
        cv2.putText(img, label, (l + 4, ty - 2), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    footer = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Operator: {current_user}  |  Faces: {len(meas)}"
    h = img.shape[0]
    cv2.rectangle(img, (0, h - 28), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, footer, (8, h - 9), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else None

def process_alert(alert_type, fid, total_faces, jpg):
    """Runs in a worker thread: save photo, log to Excel, send Telegram and email (both with the photo)."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if alert_type == "eye":
        message = (f"👀 Face {fid} - Eye closure alert!\n"
                   f"Operator: {current_user}\nFaces in frame: {total_faces}\n"
                   f"Face {fid} appears to be falling asleep.\nTime: {stamp}")
    else:
        message = (f"😴 Face {fid} - Yawning alert!\n"
                   f"Operator: {current_user}\nFaces in frame: {total_faces}\n"
                   f"Face {fid} is yawning frequently.\nTime: {stamp}")

    path = ""
    if jpg:
        try:
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
            path = os.path.join(SNAPSHOT_DIR, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_face{fid}_{alert_type}.jpg")
            with open(path, "wb") as f:
                f.write(jpg)
        except Exception as e:
            print(f"Could not save snapshot: {e}")
            path = ""

    log_to_excel(alert_type.upper(), message.replace("\n", " | "), fid, path)

    tg = SETTINGS["telegram"]
    tg_ok = tg.get("enabled", True) and (
        (alert_type == "eye" and tg.get("eye_alerts", True)) or
        (alert_type == "yawn" and tg.get("yawn_alerts", True)))
    if tg_ok:
        send_telegram_photo(message, jpg, fid)

    if SETTINGS["email"].get("enabled"):
        send_email_alert(message, jpg,
                         subject=f"[Fatigue Alert] Face {fid} - {alert_type.upper()} - {current_user}",
                         filename=f"face_{fid}_{alert_type}.jpg")

# ==================== DETECTION ====================
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[3], mouth[9])
    B = distance.euclidean(mouth[2], mouth[10])
    C = distance.euclidean(mouth[4], mouth[8])
    D = distance.euclidean(mouth[0], mouth[6])
    avg_vertical = (A + B + C) / 3.0
    return avg_vertical / D

def detect_drowsiness(cam, gen):
    global camera_frame, is_detecting

    def alive():
        return is_detecting and gen == detect_gen

    while alive() and cam.isOpened():
        ret, orig = cam.read()
        if not ret or not alive():
            break

        frame = imutils.resize(orig, width=450)
        scale = orig.shape[1] / frame.shape[1]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        subjects = detect(gray, 0)

        # 1) measure every face
        meas = []
        for subject in subjects:
            shape = face_utils.shape_to_np(predict(gray, subject))
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]
            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
            mar = mouth_aspect_ratio(mouth)
            l, t, r, b = subject.left(), subject.top(), subject.right(), subject.bottom()
            meas.append({
                "rect": (l, t, r, b),
                "center": ((l + r) / 2.0, (t + b) / 2.0),
                "left": leftEye, "right": rightEye, "mouth": mouth,
                "ear": ear, "mar": mar,
            })

        # 2) track faces (stable numbers), update per-face state, collect alerts
        with faces_lock:
            pending = update_faces(meas)

        # 3) annotate the live frame with numbered boxes
        for m in meas:
            l, t, r, b = m["rect"]
            if m["eye_status"] == "Closed":
                col = (0, 0, 255)
            elif m["mouth_status"] == "Open":
                col = (0, 165, 255)
            else:
                col = (0, 200, 0)
            cv2.rectangle(frame, (l, t), (r, b), col, 2)
            label = f"Face {m['id']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, t - 4)
            cv2.rectangle(frame, (l, ty - th - 6), (l + tw + 8, ty + 3), col, -1)
            cv2.putText(frame, label, (l + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"EAR {m['ear']:.2f} MAR {m['smoothed_mar']:.2f}", (l, min(frame.shape[0] - 4, b + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
            cv2.drawContours(frame, [cv2.convexHull(m["left"])], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(m["right"])], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(m["mouth"])], -1, (0, 255, 255), 1)

        cv2.putText(frame, f"Faces: {len(meas)}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # 4) send alerts (photo shows ALL faces, numbered, offender highlighted)
        for alert_type, fid in pending:
            jpg = build_snapshot(orig, meas, fid, alert_type, scale)
            threading.Thread(target=process_alert, args=(alert_type, fid, len(meas), jpg), daemon=True).start()

        # 5) hand the frame to the GUI (correct orientation, no mirrored text)
        if not alive():
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        camera_frame = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")

    cam.release()

# ==================== BUTTONS ====================
login_button = Button(720, 385, 360, 52, "Login", PRIMARY, SECONDARY, perform_login)
signup_button = Button(720, 490, 360, 48, "Create New Account", PRIMARY, SECONDARY, switch_to_signup, ghost=True)
back_to_login_button = Button(720, 500, 360, 46, "Back to Login", PRIMARY, SECONDARY, switch_to_login, ghost=True)
signup_submit_button = Button(720, 440, 360, 52, "Create Account", PRIMARY, SECONDARY, perform_signup)
logout_button = Button(1010, 22, 150, 44, "Logout", ACCENT, SECONDARY, logout)
view_logs_button = Button(840, 22, 150, 44, "View Logs", PRIMARY, SECONDARY, view_logs)
settings_button = Button(680, 22, 140, 44, "Settings", PRIMARY, SECONDARY, open_settings)
detect_button = Button(340, 106, 160, 34, "Stop Detection", ACCENT, SECONDARY, toggle_detection, font=small_font)

tab_tg_button = Button(120, 160, 200, 44, "Telegram", PRIMARY, SECONDARY, lambda: set_settings_tab("telegram"))
tab_em_button = Button(330, 160, 200, 44, "Email", PRIMARY, SECONDARY, lambda: set_settings_tab("email"))
tab_th_button = Button(540, 160, 200, 44, "Thresholds", PRIMARY, SECONDARY, lambda: set_settings_tab("thresholds"))
save_settings_button = Button(760, 600, 180, 52, "Save", PRIMARY, SECONDARY, save_settings_from_boxes)
cancel_settings_button = Button(960, 600, 180, 52, "Cancel", PRIMARY, SECONDARY, back_from_settings, ghost=True)
test_tg_button = Button(850, 230, 200, 44, "Send Test", PRIMARY, SECONDARY, test_telegram)
test_em_button = Button(820, 410, 200, 44, "Send Test", PRIMARY, SECONDARY, test_email)

# ==================== DRAWING ====================
def draw_eye_logo(surface, cx, cy, t):
    for i in range(3):
        ph = (t * 0.6 + i / 3) % 1.0
        c = lerp_color(PRIMARY_LIGHT, BACKGROUND, ph)
        pygame.draw.circle(surface, c, (cx, cy), int(60 + ph * 110), 2)
    phase = t % 4
    blink = 1.0
    if phase > 3.7:
        blink = abs(phase - 3.85) / 0.15
    h = max(6, int(110 * min(1.0, blink)))
    eye = pygame.Rect(cx - 100, cy - h // 2, 200, h)
    pygame.draw.ellipse(surface, (235, 235, 255), eye)
    pygame.draw.ellipse(surface, PRIMARY_LIGHT, eye, 4)
    if h > 30:
        mx, my = get_mouse()
        dx = max(-25, min(25, (mx - cx) * 0.06))
        dy = max(-12, min(12, (my - cy) * 0.04))
        pygame.draw.circle(surface, PRIMARY, (int(cx + dx), int(cy + dy)), min(38, h // 2 - 3))
        pygame.draw.circle(surface, (10, 10, 20), (int(cx + dx), int(cy + dy)), min(16, h // 4))
        pygame.draw.circle(surface, WHITE, (int(cx + dx - 8), int(cy + dy - 8)), 5)

def draw_branding(surface, t):
    title = heading_font.render("Drowsiness Detection", True, WHITE)
    sub = heading_font.render("& Corporate Fatigue Management", True, SECONDARY)
    surface.blit(title, (60, 70))
    surface.blit(sub, (60, 112))
    tag = small_font.render("AI-powered safety monitoring for every shift", True, MUTED)
    surface.blit(tag, (62, 162))
    draw_eye_logo(surface, 330, 330, t)
    features = ["Multi-face tracking with numbered IDs",
                "Per-face eye closure (EAR) & yawn (MAR) checks",
                "Telegram & email alerts with numbered photo",
                "Excel audit log for fatigue reports"]
    for i, f in enumerate(features):
        y = 470 + i * 36
        pulse = 0.5 + 0.5 * math.sin(t * 2 + i)
        pygame.draw.circle(surface, lerp_color(PRIMARY_LIGHT, SECONDARY, pulse), (72, y + 11), 6)
        surface.blit(input_font.render(f, True, WHITE), (92, y))

def password_strength(pw):
    score = 0
    if len(pw) >= 8: score += 1
    if any(c.islower() for c in pw) and any(c.isupper() for c in pw): score += 1
    if any(c.isdigit() for c in pw): score += 1
    if any(not c.isalnum() for c in pw): score += 1
    return score

strength_anim = 0.0

def draw_login_page():
    t = pygame.time.get_ticks() / 1000
    draw_background(screen)
    draw_branding(screen, t)
    card = pygame.Rect(660, 80, 480, 540)
    draw_card(screen, card)
    h = heading_font.render("Welcome Back", True, WHITE)
    screen.blit(h, (card.centerx - h.get_width() // 2, 115))
    s = small_font.render("Sign in to start your monitoring session", True, MUTED)
    screen.blit(s, (card.centerx - s.get_width() // 2, 160))
    login_username_box.draw(screen)
    login_password_box.draw(screen)
    login_button.draw(screen)
    pygame.draw.line(screen, (70, 65, 120), (720, 465), (1080, 465), 1)
    q = small_font.render("Don't have an account?", True, MUTED)
    screen.blit(q, (card.centerx - q.get_width() // 2, 468))
    signup_button.draw(screen)
    hint = tiny_font.render("Tab: next field    Enter: login", True, (110, 110, 150))
    screen.blit(hint, (card.centerx - hint.get_width() // 2, 570))

def draw_signup_page():
    global strength_anim
    t = pygame.time.get_ticks() / 1000
    draw_background(screen)
    draw_branding(screen, t)
    card = pygame.Rect(660, 60, 480, 580)
    draw_card(screen, card)
    h = heading_font.render("Create Account", True, WHITE)
    screen.blit(h, (card.centerx - h.get_width() // 2, 85))
    s = small_font.render("Join your team's fatigue safety program", True, MUTED)
    screen.blit(s, (card.centerx - s.get_width() // 2, 130))
    signup_username_box.draw(screen)
    signup_password_box.draw(screen)
    signup_confirm_box.draw(screen)

    sc = password_strength(signup_password_box.text) if signup_password_box.text else 0
    strength_anim = lerp(strength_anim, sc, 0.15)
    colors = [ACCENT, ACCENT, WARNING, SECONDARY, SECONDARY]
    labels = ["Too weak", "Weak", "Okay", "Strong", "Excellent"]
    draw_bar(screen, 720, 402, 260, 8, strength_anim / 4, colors[sc])
    lab = small_font.render(labels[sc] if signup_password_box.text else "Strength", True, colors[sc] if signup_password_box.text else MUTED)
    screen.blit(lab, (996, 394))

    if signup_confirm_box.text:
        ok = signup_confirm_box.text == signup_password_box.text
        m = tiny_font.render("Passwords match" if ok else "Passwords do not match", True, SECONDARY if ok else ACCENT)
        screen.blit(m, (722, 418))

    signup_submit_button.draw(screen)
    back_to_login_button.draw(screen)

def draw_stat_card(rect, title, value, color):
    draw_card(screen, rect, title)
    v = big_num_font.render(str(value), True, color)
    screen.blit(v, (rect.x + 20, rect.y + 38))

def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"

MAX_FACE_ROWS = 5

def draw_face_rows(card, snap):
    """One row per tracked face: number badge, eye/mouth status, EAR/MAR and a personal fatigue bar."""
    if not snap:
        msg = small_font.render("No faces detected - waiting for someone to step into view.", True, MUTED)
        screen.blit(msg, (card.x + 20, card.y + 60))
        return

    items = sorted(snap.items())
    hidden = 0
    if len(items) > MAX_FACE_ROWS:
        hidden = len(items) - MAX_FACE_ROWS
        items = sorted(items, key=lambda kv: (-face_fatigue(kv[1]), kv[0]))[:MAX_FACE_ROWS]
        items.sort()
        more = small_font.render(f"+{hidden} more (showing highest risk)", True, WARNING)
        screen.blit(more, (card.right - more.get_width() - 20, card.y + 14))

    for i, (fid, st) in enumerate(items):
        y = card.y + 42 + i * 54
        row = pygame.Rect(card.x + 14, y, card.w - 28, 48)
        visible = st["visible"]
        eyes_closed = visible and st["eye_status"] == "Closed"
        yawning = visible and st["mouth_status"] == "Open"
        fat = face_fatigue(st)

        if eyes_closed:
            draw_alpha_rect(screen, ACCENT, row, 10, 80, border=ACCENT, border_w=1)
        elif yawning:
            draw_alpha_rect(screen, WARNING, row, 10, 55, border=WARNING, border_w=1)
        else:
            draw_alpha_rect(screen, (50, 48, 90), row, 10, 120)

        badge_col = (90, 90, 120) if not visible else (ACCENT if eyes_closed else (WARNING if yawning else SECONDARY))
        pygame.draw.circle(screen, badge_col, (row.x + 26, row.centery), 17)
        num = input_font.render(str(fid), True, (15, 15, 25))
        screen.blit(num, num.get_rect(center=(row.x + 26, row.centery)))

        name_col = WHITE if visible else MUTED
        screen.blit(input_font.render(f"Face {fid}", True, name_col), (row.x + 54, row.y + 4))

        if not visible:
            screen.blit(small_font.render("Not in view", True, MUTED), (row.x + 215, row.y + 14))
            continue

        screen.blit(tiny_font.render(f"EAR {st['ear']:.2f}   MAR {st['mar']:.2f}", True, MUTED), (row.x + 54, row.y + 29))

        screen.blit(tiny_font.render("EYES", True, MUTED), (row.x + 215, row.y + 6))
        screen.blit(small_font.render(st["eye_status"], True, ACCENT if eyes_closed else SECONDARY), (row.x + 215, row.y + 22))
        screen.blit(tiny_font.render("MOUTH", True, MUTED), (row.x + 300, row.y + 6))
        screen.blit(small_font.render(st["mouth_status"], True, WARNING if yawning else SECONDARY), (row.x + 300, row.y + 22))

        fcol = SECONDARY if fat < 30 else (WARNING if fat < 65 else ACCENT)
        draw_bar(screen, row.x + 392, row.centery - 5, 90, 10, fat / 100, fcol)
        screen.blit(small_font.render(f"{fat}%", True, fcol), (row.x + 490, row.centery - 10))

def draw_dashboard():
    t = pygame.time.get_ticks() / 1000
    draw_background(screen)

    snap = get_faces_snapshot()
    visible_faces = {k: v for k, v in snap.items() if v["visible"]}

    title_text = heading_font.render("Drowsiness & Fatigue Monitor", True, WHITE)
    screen.blit(title_text, (40, 14))
    chip = small_font.render(f"Operator: {current_user}", True, SECONDARY)
    screen.blit(chip, (42, 58))

    logout_button.draw(screen)
    view_logs_button.draw(screen)
    if is_admin(current_user):
        settings_button.draw(screen)

    # ---- camera ----
    cam_card = pygame.Rect(40, 100, 540, 400)
    draw_card(screen, cam_card, "Live feed")
    detect_button.text = "Stop Detection" if is_detecting else "Start Detection"
    detect_button.color = ACCENT if is_detecting else PRIMARY
    detect_button.draw(screen)
    pulse = 0.5 + 0.5 * math.sin(t * 4)
    dot_col = lerp_color((120, 40, 40), ACCENT, pulse) if is_detecting else MUTED
    pygame.draw.circle(screen, dot_col, (cam_card.right - 30, cam_card.y + 22), 6)
    screen.blit(tiny_font.render("LIVE" if is_detecting else "OFF", True, dot_col), (cam_card.right - 66, cam_card.y + 15))
    if is_detecting and camera_frame is not None:
        fw, fh = camera_frame.get_size()
        sc = min(500 / fw, 345 / fh)
        sw, sh = int(fw * sc), int(fh * sc)
        scaled = pygame.transform.smoothscale(camera_frame, (sw, sh))
        fx = cam_card.centerx - sw // 2
        fy = 140
        screen.blit(scaled, (fx, fy))
        any_closed = any(v["eye_status"] == "Closed" for v in visible_faces.values())
        pygame.draw.rect(screen, ACCENT if any_closed else SECONDARY, (fx, fy, sw, sh), 3, border_radius=4)
    else:
        if is_detecting:
            msg = "Starting camera" + "." * (int(t * 2) % 4)
        else:
            msg = "Detection stopped"
        placeholder = subtitle_font.render(msg, True, WHITE)
        screen.blit(placeholder, (cam_card.centerx - placeholder.get_width() // 2, cam_card.centery))

    # ---- fatigue index (worst face in frame) ----
    worst_id, worst_fat = None, 0
    for fid, st in visible_faces.items():
        f = face_fatigue(st)
        if worst_id is None or f > worst_fat:
            worst_id, worst_fat = fid, f
    fatigue = worst_fat
    if not visible_faces:
        f_col, f_lbl, advice = MUTED, "NO FACE", "No one in view - waiting for a face."
    elif fatigue < 30:
        f_col, f_lbl, advice = SECONDARY, "LOW", "Everyone looks alert. Keep up the good work."
    elif fatigue < 65:
        f_col, f_lbl, advice = WARNING, "MODERATE", f"Face {worst_id}: consider a short break and some water."
    else:
        f_col, f_lbl, advice = ACCENT, "HIGH", f"Face {worst_id}: take a break now - fatigue risk is high!"
    fat_card = pygame.Rect(40, 520, 540, 160)
    draw_card(screen, fat_card, "Corporate fatigue index (worst face)")
    screen.blit(big_num_font.render(f"{fatigue}%", True, f_col), (60, 552))
    screen.blit(subtitle_font.render(f_lbl, True, f_col), (170, 562))
    if worst_id is not None:
        screen.blit(small_font.render(f"Highest risk: Face {worst_id}", True, MUTED), (340, 568))
    draw_bar(screen, 60, 612, 500, 14, fatigue / 100, f_col)
    screen.blit(small_font.render(advice, True, WHITE), (60, 640))
    el = fmt_time(time.time() - session_start) if session_start else "00:00:00"
    tt = small_font.render(f"Session {el}", True, MUTED)
    screen.blit(tt, (fat_card.right - tt.get_width() - 20, 14 + fat_card.y))

    # ---- summary stats ----
    closed_now = sum(1 for v in visible_faces.values() if v["eye_status"] == "Closed")
    cw, gap = 132, 10
    sx = 600
    draw_stat_card(pygame.Rect(sx, 100, cw, 90), "Faces", len(visible_faces), WHITE if visible_faces else MUTED)
    draw_stat_card(pygame.Rect(sx + (cw + gap), 100, cw, 90), "Alerts", alert_count, ACCENT if alert_count else WHITE)
    draw_stat_card(pygame.Rect(sx + 2 * (cw + gap), 100, cw, 90), "Yawns", yawn_count, WARNING if yawn_count else WHITE)
    draw_stat_card(pygame.Rect(sx + 3 * (cw + gap), 100, cw, 90), "Eyes closed", closed_now, ACCENT if closed_now else WHITE)

    # ---- per-face monitor ----
    face_card = pygame.Rect(600, 200, 560, 310)
    draw_card(screen, face_card, "Per-face monitor")
    draw_face_rows(face_card, snap)

    # ---- events ----
    ev = pygame.Rect(600, 520, 560, 160)
    draw_card(screen, ev, "Recent events")
    if not events_feed:
        screen.blit(small_font.render("No alerts yet - all clear.", True, MUTED), (620, 560))
    for i, (ts, typ, fno) in enumerate(events_feed[:5]):
        y = 548 + i * 22
        col = ACCENT if typ == "EYE" else WARNING
        pygame.draw.circle(screen, col, (628, y + 9), 5)
        who = f"Face {fno}  " if fno != "" else ""
        screen.blit(small_font.render(f"{ts}   {who}{typ.title()} alert sent", True, WHITE), (644, y))

def draw_settings_page():
    t = pygame.time.get_ticks() / 1000
    draw_background(screen)

    title = heading_font.render("Admin Settings", True, WHITE)
    screen.blit(title, (40, 14))
    sub = small_font.render("Configure alerts and detection for this deployment", True, MUTED)
    screen.blit(sub, (42, 58))

    admin_chip = small_font.render(f"Admin: {current_user}", True, SECONDARY)
    screen.blit(admin_chip, (900, 30))

    card = pygame.Rect(100, 120, 1000, 470)
    draw_card(screen, card)

    def tab_draw(btn, key):
        active = settings_tab == key
        base = SECONDARY if active else PRIMARY
        btn.color = base
        btn.draw(screen)
        if active:
            pygame.draw.rect(screen, WHITE, btn.rect.inflate(-4, -4), 2, border_radius=12)

    tab_draw(tab_tg_button, "telegram")
    tab_draw(tab_em_button, "email")
    tab_draw(tab_th_button, "thresholds")

    if settings_tab == "telegram":
        tg_token_box.draw(screen)
        tg_chat_box.draw(screen)
        screen.blit(small_font.render("Truthy values: true/false, 1/0, yes/no", True, MUTED), (120, 460))
        tg_enabled_box.draw(screen)
        tg_eye_box.draw(screen)
        tg_yawn_box.draw(screen)
        test_tg_button.draw(screen)
        hint = tiny_font.render("Tip: create a bot with @BotFather. Use a negative chat ID for groups. Alerts include a numbered photo.", True, (150, 150, 185))
        screen.blit(hint, (120, 510))

    elif settings_tab == "email":
        em_host_box.draw(screen)
        em_port_box.draw(screen)
        em_user_box.draw(screen)
        em_pass_box.draw(screen)
        em_rcpt_box.draw(screen)
        em_enabled_box.draw(screen)
        em_tls_box.draw(screen)
        test_em_button.draw(screen)
        hint = tiny_font.render("Gmail: use an App Password (2FA required). TLS usually on port 587. Alerts attach the numbered photo.", True, (150, 150, 185))
        screen.blit(hint, (120, 470))

    elif settings_tab == "thresholds":
        th_eye_box.draw(screen)
        th_mouth_box.draw(screen)
        th_frames_box.draw(screen)
        th_cooldown_box.draw(screen)
        try:
            eye_v = float(th_eye_box.text or "0.25")
            mouth_v = float(th_mouth_box.text or "0.38")
        except Exception:
            eye_v, mouth_v = 0.25, 0.38
        screen.blit(small_font.render("EAR preview (lowest EAR among visible faces vs threshold)", True, MUTED), (120, 430))
        draw_bar(screen, 120, 460, 500, 12, max(0.0, min(1.0, current_ear_value / 0.45)),
                 ACCENT if current_ear_value < eye_v and current_ear_value > 0 else SECONDARY, eye_v / 0.45)
        screen.blit(small_font.render("MAR preview (highest MAR among visible faces)", True, MUTED), (120, 500))
        draw_bar(screen, 120, 530, 500, 12, max(0.0, min(1.0, current_mar_value / 0.8)),
                 WARNING if current_mar_value > mouth_v else SECONDARY, mouth_v / 0.8)
        note = tiny_font.render("Lower EAR = more sensitive. Higher MAR = less sensitive to yawns. Cooldown applies per face.", True, (150, 150, 185))
        screen.blit(note, (120, 560))

    save_settings_button.draw(screen)
    cancel_settings_button.draw(screen)

# ==================== MAIN LOOP ====================
clock = pygame.time.Clock()
running = True

initialize_excel()
_ensure_user_file()
bootstrap_admin()
apply_settings_to_runtime()
set_state(LOGIN_STATE)

while running:
    update_view()
    mouse_pos = get_mouse()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.VIDEORESIZE and not is_fullscreen:
            windowed_size = (event.w, event.h)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
            toggle_fullscreen()
            update_view()
            continue
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and is_fullscreen:
            toggle_fullscreen()
            update_view()
            continue
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            event = pygame.event.Event(event.type, {**event.dict, 'pos': to_virtual(event.pos)})

        # Tab cycling (login/signup)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB and current_state in (LOGIN_STATE, SIGNUP_STATE):
            boxes = LOGIN_BOXES if current_state == LOGIN_STATE else SIGNUP_BOXES
            idx = next((i for i, b in enumerate(boxes) if b.active), -1)
            for b in boxes:
                b.active = False
            step = -1 if event.mod & pygame.KMOD_SHIFT else 1
            boxes[(idx + step) % len(boxes)].active = True
            continue

        if current_state == LOGIN_STATE:
            login_username_box.handle_event(event)
            login_password_box.handle_event(event)
            login_button.handle_event(event)
            signup_button.handle_event(event)

        elif current_state == SIGNUP_STATE:
            signup_username_box.handle_event(event)
            signup_password_box.handle_event(event)
            signup_confirm_box.handle_event(event)
            signup_submit_button.handle_event(event)
            back_to_login_button.handle_event(event)

        elif current_state == DASHBOARD_STATE:
            logout_button.handle_event(event)
            view_logs_button.handle_event(event)
            detect_button.handle_event(event)
            if is_admin(current_user):
                settings_button.handle_event(event)

        elif current_state == SETTINGS_STATE:
            if settings_tab == "telegram":
                for b in TG_BOXES:
                    b.handle_event(event)
                test_tg_button.handle_event(event)
            elif settings_tab == "email":
                for b in EM_BOXES:
                    b.handle_event(event)
                test_em_button.handle_event(event)
            else:
                for b in TH_BOXES:
                    b.handle_event(event)
            tab_tg_button.handle_event(event)
            tab_em_button.handle_event(event)
            tab_th_button.handle_event(event)
            save_settings_button.handle_event(event)
            cancel_settings_button.handle_event(event)

    # Update UI elements
    if current_state == LOGIN_STATE:
        login_username_box.update()
        login_password_box.update()
        login_button.update(mouse_pos)
        signup_button.update(mouse_pos)

    elif current_state == SIGNUP_STATE:
        signup_username_box.update()
        signup_password_box.update()
        signup_confirm_box.update()
        signup_submit_button.update(mouse_pos)
        back_to_login_button.update(mouse_pos)

    elif current_state == DASHBOARD_STATE:
        logout_button.update(mouse_pos)
        view_logs_button.update(mouse_pos)
        detect_button.update(mouse_pos)
        if is_admin(current_user):
            settings_button.update(mouse_pos)

    elif current_state == SETTINGS_STATE:
        active = TG_BOXES if settings_tab == "telegram" else (EM_BOXES if settings_tab == "email" else TH_BOXES)
        for b in active:
            b.update()
        tab_tg_button.update(mouse_pos)
        tab_em_button.update(mouse_pos)
        tab_th_button.update(mouse_pos)
        save_settings_button.update(mouse_pos)
        cancel_settings_button.update(mouse_pos)
        if settings_tab == "telegram":
            test_tg_button.update(mouse_pos)
        if settings_tab == "email":
            test_em_button.update(mouse_pos)

    # Draw
    if current_state == LOGIN_STATE:
        draw_login_page()
    elif current_state == SIGNUP_STATE:
        draw_signup_page()
    elif current_state == DASHBOARD_STATE:
        draw_dashboard()
    elif current_state == SETTINGS_STATE:
        draw_settings_page()

    draw_toasts(screen)

    if fade_alpha > 0:
        ov = pygame.Surface((WIDTH, HEIGHT))
        ov.fill(BACKGROUND)
        ov.set_alpha(fade_alpha)
        screen.blit(ov, (0, 0))
        fade_alpha = max(0, fade_alpha - 18)

    win = pygame.display.get_surface()
    win.fill(DARK_BG)
    if view_size == (WIDTH, HEIGHT):
        win.blit(screen, view_off)
    else:
        win.blit(pygame.transform.smoothscale(screen, view_size), view_off)
    pygame.display.flip()
    clock.tick(30)

# Clean up
is_detecting = False
if cap:
    cap.release()
cv2.destroyAllWindows()
pygame.quit()
sys.exit()