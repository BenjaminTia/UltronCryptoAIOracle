# -*- coding: utf-8 -*-
"""
Ultron Oracle - Cryptocurrency Price Predictor
With colors and your original Ultron art
"""

import sys
import io
import re

# Force UTF-8 output
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import requests
import time
import os
import random
import json
from datetime import datetime
from pathlib import Path

# ============== CONFIG ==============
DATA_DIR = Path(__file__).parent / "data"
MODEL_FILE = DATA_DIR / "ultron_model.npz"
PRICE_FILE = DATA_DIR / "price_history.json"

# ============== COLORS ==============
class Colors:
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

C = Colors()

# ANSI escape code pattern for stripping
ANSI_PATTERN = re.compile(r'\033\[[0-9;]*m')

def strip_ansi(text):
    """Remove ANSI escape codes from text."""
    return ANSI_PATTERN.sub('', text)

def clr(text, color):
    return f"{color}{text}{C.RESET}"

def pad_to_width(text, width):
    """Pad text to specified visible width (ignoring ANSI codes)."""
    visible = strip_ansi(text)
    needed = width - len(visible)
    return text + ' ' * max(0, needed)

# ============== STATE ==============
class State:
    price = 67000.0
    prices = [67000.0] * 100
    change_24h = 2.34
    pred_1h = 67335.0
    pred_24h = 68340.0
    pred_7d = 70350.0
    confidence = 0.75
    rsi = 55.0
    macd = 200.0
    bb_upper = 68000.0
    bb_lower = 66000.0
    done = False
    launch_count = 0
    total_epochs = 0
    log = ["> Initializing..."]
    frame = 0
    nn = None

S = State()

# ============== YOUR ORIGINAL ULTRON ART ==============
HEAD = [
    "             ▄▄▄▄▄▄▄▄▄             ",
    "   █◣    ▄█▀            ▀█▄    ◢█   ",
    "   ██   █◤    █    ◢█    ◥█   ██   ",
    "   ██  █      ◥█    █◤      █  ██   ",
    "   ██  █      ▄▄▄▄▄▄▄▄      █  ██   ",
    "   ◥█  █     █        █     █  █◤   ",
    "    ◥█ █     █║█║█║█║█║█     █ █◤   ",
    "      ◥█▄     ▀▀▀▀▀▀     ▄█      ",
    "         ▀▀▀▀▀▀▀▀▀▀▀▀▀         ",
]

HEAD_OPEN = [
    "             ▄▄▄▄▄▄▄▄▄▄▄▄             ",
    "   █◣    ▄█▀            ▀█▄    ◢█   ",
    "   ██   █◤    █    ◢█    ◥█   ██   ",
    "   ██  █      ◥█    █◤      █  ██   ",
    "   ██  █      ▄▄▄▄▄▄▄▄      █  ██   ",
    "   ◥█  █     █  ▄▄▄  █     █  █◤   ",
    "    ◥█ █     █║█║█║█║█║█     █ █◤   ",
    "      ◥█▄     ▀▀▀▀▀▀▀▀     ▄█◤      ",
    "         ▀▀▀▀▀▀▀▀▀▀▀▀▀▀         ",
]

# ============== SOUND ==============
class SoundFX:
    def __init__(self):
        self.active = False
        try:
            import pygame
            pygame.mixer.init(frequency=22050, size=-16, channels=1)
            self.pygame = pygame
            self.active = True
        except:
            pass

    def beep(self, freq, dur, vol=0.3):
        if not self.active:
            return
        sr = 22050
        n = int(sr * dur)
        samples = [int(vol * 32767 * np.sin(2 * np.pi * freq * i / sr)) for i in range(n)]
        try:
            sound = self.pygame.sndarray.make_sound(np.array(samples, dtype=np.int16))
            sound.play()
        except:
            pass

    def startup(self):
        for f in [100, 150, 200, 250, 300]:
            self.beep(f, 0.1)
            time.sleep(0.1)

    def thinking(self):
        self.beep(150 + random.randint(-30, 30), 0.08)

    def done(self):
        for f in [200, 280, 350]:
            self.beep(f, 0.15, 0.4)
            time.sleep(0.15)

sfx = SoundFX()

# ============== NEURAL NETWORK ==============
class NeuralNetwork:
    def __init__(self, inp=8, hid=24, out=3):
        self.W1 = np.random.randn(inp, hid) * 0.5
        self.b1 = np.zeros((1, hid))
        self.W2 = np.random.randn(hid, hid) * 0.5
        self.b2 = np.zeros((1, hid))
        self.W3 = np.random.randn(hid, out) * 0.5
        self.b3 = np.zeros((1, out))
        self.loss = []

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.relu(self.z2)
        return self.a2 @ self.W3 + self.b3

    def predict(self, X):
        return self.forward(X)

    def train(self, X, y, epochs=200, lr=0.008):
        m = len(X)
        for e in range(epochs):
            out = self.forward(X)
            err = out - y
            dW3 = (self.a2.T @ err) / m * lr
            db3 = np.mean(err, axis=0, keepdims=True) * lr
            d2 = (err @ self.W3.T) * (self.z2 > 0)
            dW2 = (self.a1.T @ d2) / m * lr
            db2 = np.mean(d2, axis=0, keepdims=True) * lr
            d1 = (d2 @ self.W2.T) * (self.z1 > 0)
            dW1 = (X.T @ d1) / m * lr
            db1 = np.mean(d1, axis=0, keepdims=True) * lr
            self.W3 -= dW3; self.b3 -= db3
            self.W2 -= dW2; self.b2 -= db2
            self.W1 -= dW1; self.b1 -= db1
            self.loss.append(np.mean(err ** 2))
            if e % 40 == 0 and e > 0:
                S.log.append(f"> Epoch {e}/{epochs} - Loss: {self.loss[-1]:.6f}")
                sfx.thinking()

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3, loss=self.loss)

    def load(self, path):
        try:
            d = np.load(path)
            self.W1, self.b1 = d['W1'], d['b1']
            self.W2, self.b2 = d['W2'], d['b2']
            self.W3, self.b3 = d['W3'], d['b3']
            if 'loss' in d:
                self.loss = list(d['loss'])
            return True
        except:
            return False

# ============== DATA ==============
def ensure_dir():
    DATA_DIR.mkdir(exist_ok=True)

def load_prices():
    if PRICE_FILE.exists():
        try:
            with open(PRICE_FILE, 'r') as f:
                data = json.load(f)
                return np.array(data['prices']), data.get('launches', 0)
        except:
            pass
    return None, 0

def save_prices(prices, launches):
    ensure_dir()
    with open(PRICE_FILE, 'w') as f:
        json.dump({'prices': prices.tolist(), 'launches': launches}, f)

def fetch_data(days=90):
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart",
            params={'vs_currency': 'usd', 'days': days},
            timeout=10,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        if r.status_code == 200:
            return np.array([p[1] for p in r.json()['prices']])
    except Exception as e:
        S.log.append(f"    API: {e}")
    return None

# ============== INDICATORS ==============
def calc_rsi(p, n=14):
    if len(p) < n + 1:
        return 50.0
    d = np.diff(p)
    g = np.where(d > 0, d, 0)
    l = np.where(d < 0, -d, 0)
    ag, al = np.mean(g[-n:]), np.mean(l[-n:])
    return 100 if al == 0 else 100 - (100 / (1 + ag / al))

def calc_macd(p):
    if len(p) < 26:
        return 0.0
    return np.mean(p[-12:]) - np.mean(p[-26:])

def calc_bb(p, period=20, sd=2):
    if len(p) < period:
        return p[-1], p[-1], p[-1]
    m = np.mean(p[-period:])
    s = np.std(p[-period:])
    return m + sd * s, m, m - sd * s

# ============== CHART ==============
def render_chart(prices, w=28, h=8):
    """Render price chart with vertical bars."""
    if len(prices) < 2:
        return ["No data"]

    step = max(1, len(prices) // w)
    s = prices[::step][-w:]
    mn, mx = np.min(s), np.max(s)
    rng = mx - mn if mx > mn else 1

    lines = []
    for row in range(h):
        threshold = mx - ((row + 0.5) / h) * rng
        line = ""
        for price in s:
            if price >= threshold + (rng / h * 0.5):
                line += "█"
            elif price >= threshold:
                line += "▄"
            else:
                line += " "

        if row == 0:
            lines.append(f"${mx:>7,.0f} |{line}")
        elif row == h // 2:
            lines.append(f"${(mx+mn)/2:>7,.0f} |{line}")
        elif row == h - 1:
            lines.append(f"${mn:>7,.0f} |{line}")
        else:
            lines.append(f"{'':>8} |{line}")

    lines.append(" " * 9 + "+" + "-" * len(s))
    return lines

# ============== DISPLAY WITH COLORS ==============
def show():
    print('\033[2J\033[H', end='')

    # Header
    print()
    print(clr("+" + "-" * 60 + "+", C.CYAN))
    print(clr("|" + "U L T R O N   O R A C L E".center(60) + "|", C.CYAN + C.BOLD))
    print(clr(f"| {datetime.now().strftime('%H:%M:%S')} | Launch #{S.launch_count} | Epochs: {S.total_epochs:>5} |", C.CYAN))
    print(clr("+" + "-" * 60 + "+", C.CYAN))
    print()

    # Ultron head
    head = HEAD_OPEN if (S.frame % 10 < 3) else HEAD
    print(clr("  .-" + "-" * 42 + "-.", C.RED))
    print(clr("  |" + "U L T R O N".center(42) + "|", C.RED + C.BOLD))
    print(clr("  |" + "-" * 42 + "|", C.RED))
    for line in head:
        print(clr(f"  | {line} |", C.RED))
    print(clr("  '-" + "-" * 42 + "-'", C.RED))
    print()

    # Panel width
    pw = 30

    # Left panel content (without colors for length calculation)
    chg = "+" if S.change_24h >= 0 else ""
    chg_color = C.GREEN if S.change_24h >= 0 else C.RED
    left = []
    left.append(clr("BITCOIN:", C.BOLD))
    left.append(f"  Price: ${S.price:,.0f}")
    left.append(f"  24h: {clr(f'{chg}{S.change_24h:.1f}%', chg_color)}")
    left.append("")
    left.append(f"  RSI: {clr(f'{S.rsi:.1f}', C.YELLOW)}")
    left.append(f"  MACD: {clr(f'{S.macd:.0f}', C.YELLOW)}")
    left.append(f"  BB: ${S.bb_lower:,.0f} - ${S.bb_upper:,.0f}")
    left.append("")
    left.append(clr("CHART:", C.BOLD))
    chart_data = S.prices[-40:] if len(S.prices) >= 40 else S.prices
    for line in render_chart(chart_data):
        left.append(clr(f"  {line}", C.GREEN))

    # Right panel - Predictions
    c1 = (S.pred_1h - S.price) / S.price * 100
    c2 = (S.pred_24h - S.price) / S.price * 100
    c3 = (S.pred_7d - S.price) / S.price * 100
    
    pred1_color = C.GREEN if c1 >= 0 else C.RED
    pred2_color = C.GREEN if c2 >= 0 else C.RED
    pred3_color = C.GREEN if c3 >= 0 else C.RED
    arrow1 = "^" if S.pred_1h > S.price else "v"
    arrow2 = "^" if S.pred_24h > S.price else "v"
    arrow3 = "^" if S.pred_7d > S.price else "v"

    right = []
    right.append(clr("PREDICTIONS:", C.BOLD))
    right.append("")
    right.append(f"  {clr(arrow1, pred1_color)} 1h:  {clr(f'${S.pred_1h:,.0f}', pred1_color)} {clr(f'({c1:+.0f}%)', pred1_color)}")
    right.append(f"  {clr(arrow2, pred2_color)} 24h: {clr(f'${S.pred_24h:,.0f}', pred2_color)} {clr(f'({c2:+.0f}%)', pred2_color)}")
    right.append(f"  {clr(arrow3, pred3_color)} 7d:  {clr(f'${S.pred_7d:,.0f}', pred3_color)} {clr(f'({c3:+.0f}%)', pred3_color)}")
    right.append("")
    right.append(f"  Confidence: {clr(f'{S.confidence*100:.0f}%', C.BOLD)}")

    if S.done:
        right.append("")
        right.append(clr("MODEL:", C.BOLD))
        right.append(f"  Launches: {S.launch_count}")
        right.append(f"  Epochs: {S.total_epochs}")

    # Draw panels with proper alignment
    print(clr("  +" + "-" * pw + "+    +" + "-" * pw + "+", C.CYAN))
    print(clr("  |" + "MARKET DATA".center(pw) + "|    |" + "PREDICTIONS".center(pw) + "|", C.CYAN))
    print(clr("  +" + "-" * pw + "+    +" + "-" * pw + "+", C.CYAN))

    ml = max(len(left), len(right))
    for i in range(ml):
        l = left[i] if i < len(left) else ""
        r = right[i] if i < len(right) else ""
        # Use pad_to_width to handle ANSI codes properly
        print(clr("  | ", C.WHITE) + pad_to_width(l, pw) + clr(" |    | ", C.WHITE) + pad_to_width(r, pw) + clr(" |", C.WHITE))

    print(clr("  +" + "-" * pw + "+    +" + "-" * pw + "+", C.CYAN))
    print()

    # Terminal log
    print(clr("  +" + "-" * 62 + "+", C.CYAN))
    print(clr("  |" + "TERMINAL LOG".center(62) + "|", C.CYAN + C.BOLD))
    print(clr("  +" + "-" * 62 + "+", C.CYAN))
    for line in S.log[-5:]:
        d = line[:58] if len(line) > 58 else line
        print(clr(f"  | {d:<58} |", C.WHITE))
    print(clr("  +" + "-" * 62 + "+", C.CYAN))
    print()
    print(clr("  Press Ctrl+C to exit", C.CYAN))

# ============== ANALYSIS ==============
def analyze():
    S.log.append("> Connecting to API...")
    sfx.startup()

    prices = fetch_data(90)
    hist, S.launch_count = load_prices()
    S.launch_count += 1

    if prices is not None:
        S.log.append(f"> Downloaded {len(prices)} points")
        if hist is not None and len(hist) > len(prices):
            S.log.append(f"> +{len(hist)} historical")
            prices = np.concatenate([hist, prices])
    else:
        S.log.append("> API failed - using history")
        prices = hist if hist is not None else 67000 + np.cumsum(np.random.randn(2000) * 80)

    save_prices(prices, S.launch_count)
    S.prices = list(prices)
    S.price = float(prices[-1])

    S.rsi = calc_rsi(prices)
    S.macd = calc_macd(prices)
    S.bb_upper, _, S.bb_lower = calc_bb(prices)
    S.log.append(f"> RSI: {S.rsi:.1f} | MACD: {S.macd:.0f}")

    S.nn = NeuralNetwork(inp=8, hid=24, out=3)
    if MODEL_FILE.exists():
        if S.nn.load(MODEL_FILE):
            S.log.append("> Model loaded")

    base = 200
    bonus = min(S.launch_count * 50, 150)
    epochs = min(base + bonus, 500)
    S.total_epochs = epochs
    S.log.append(f"> Training {epochs} epochs...")
    sfx.thinking()

    X, y = [], []
    for i in range(30, min(len(prices) - 7, 800)):
        feat = [
            (prices[i] - prices[i-1]) / prices[i-1],
            (calc_rsi(prices[i-14:i+1]) - 50) / 50,
            calc_macd(prices[i-26:i+1]) / prices[i],
            (prices[i] - np.mean(prices[i-20:i+1])) / (np.std(prices[i-20:i+1]) + 1),
            1 if prices[i] > prices[i-5] else 0,
            (prices[i] - S.bb_lower) / (S.bb_upper - S.bb_lower + 1),
            np.std(prices[i-10:i+1]) / prices[i],
            (prices[i] - prices[i-10]) / prices[i-10] if i >= 10 else 0,
        ]
        X.append(feat)
        y.append([
            (prices[i+1] - prices[i]) / prices[i],
            (prices[min(i+24, len(prices)-1)] - prices[i]) / prices[i],
            (prices[min(i+168, len(prices)-1)] - prices[i]) / prices[i],
        ])

    X, y = np.array(X), np.array(y)
    S.log.append(f"> Samples: {len(X)}")

    S.nn.train(X, y, epochs=epochs, lr=0.008)

    ensure_dir()
    S.nn.save(MODEL_FILE)
    S.log.append("> Model saved")
    sfx.done()

    feat = [
        (prices[-1] - prices[-2]) / prices[-2],
        (calc_rsi(prices) - 50) / 50,
        calc_macd(prices) / prices[-1],
        (prices[-1] - np.mean(prices[-20:])) / (np.std(prices[-20:]) + 1),
        1 if prices[-1] > prices[-6] else 0,
        (prices[-1] - S.bb_lower) / (S.bb_upper - S.bb_lower + 1),
        np.std(prices[-10:]) / prices[-1],
        (prices[-1] - prices[-10]) / prices[-10] if len(prices) >= 10 else 0,
    ]
    pred = S.nn.predict(np.array([feat]))[0]

    S.pred_1h = S.price * (1 + np.clip(pred[0], -0.03, 0.03))
    S.pred_24h = S.price * (1 + np.clip(pred[1], -0.08, 0.12))
    S.pred_7d = S.price * (1 + np.clip(pred[2], -0.15, 0.20))

    dirs = [pred[0] > 0, pred[1] > 0, pred[2] > 0]
    S.confidence = 0.5 + sum(dirs) / 3 * 0.4

    if len(prices) > 24:
        S.change_24h = (prices[-1] - prices[-24]) / prices[-24] * 100

    c1 = (S.pred_1h - S.price) / S.price * 100
    c2 = (S.pred_24h - S.price) / S.price * 100
    c3 = (S.pred_7d - S.price) / S.price * 100
    S.log.append(f"> 1h:  ${S.pred_1h:,.0f} ({c1:+.1f}%)")
    S.log.append(f"> 24h: ${S.pred_24h:,.0f} ({c2:+.1f}%)")
    S.log.append(f"> 7d:  ${S.pred_7d:,.0f} ({c3:+.1f}%)")
    S.log.append(f"> Confidence: {S.confidence*100:.0f}%")
    S.done = True
    S.log.append("> ===== COMPLETE =====")

# ============== MAIN ==============
def main():
    print("=" * 60)
    print("  U L T R O N   O R A C L E")
    print("  Cryptocurrency Prediction System")
    print("=" * 60)
    print()
    print("Initializing...")
    print()

    analyze()

    print()
    print("Ready!")
    time.sleep(2)

    try:
        while True:
            S.frame += 1
            if S.done and S.frame % 50 == 0:
                sfx.thinking()
            show()
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n\nGoodbye.")

if __name__ == "__main__":
    main()
