"""Cursed energy around a closed fist: rising, tearing flame with trails. Press q or ESC to quit."""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ---------------- TUNABLES ----------------
COL_INNER = "#BFFFFF"      # near-white cyan hot core
COL_BODY = "#3FE3E0"       # turquoise body
COL_TIP = "#0E9AA8"        # deep teal at the thin ends
COL_OUTLINE = "#08080E"    # near-black flame shell, shards and outline
SMOKE_SIZE = 1.15          # black mass size, in fist radii
FIRE_SIZE = 0.86           # cyan fire size, in fist radii
TONGUE_COUNT = 7           # flame tongues (5 to 9)
TONGUE_HEIGHT = 0.85       # tongue length, in fist radii
RISE_SPEED = 3.3           # how fast flame climbs, fist radii per second
TURBULENCE = 3.2           # how hard the flame is torn sideways
SMOKE_LIFE = 0.36          # seconds the black lasts (longer = longer trails)
SMOKE_LINGER = 0.55        # seconds the black lasts after you open your hand
FIRE_LIFE = 0.27           # seconds the cyan lasts (dies before the black)
BLOOM_STRENGTH = 0.55      # cyan glow
OUTLINE_PX = 5             # minimum black edge around the cyan, in pixels
HAND_COVER = 0.0           # 0 = fist fully visible, 0.8 = buried in flame like the video
HAND_TINT = 0.18           # cyan tint on the edge of the skin
HAND_PAD = 0.34            # how far past the landmarks skin is searched for, in fist radii
SPARK_RATE = 14            # loose sparks per second per fist
BURST_SPARKS = 45          # sparks thrown on ignition and on the second impact
STRAND_COUNT = 4           # thin cyan threads rising through the flame
RAMP_UP_S = 0.25           # ignition time
RAMP_DOWN_S = 0.20         # how fast a released fist stops feeding the flame
IGNITE_DELAY_S = 0.12      # black tatters appear first, then the cyan explodes
FIST_HOLD_S = 0.15         # ignore tracking flicker shorter than this
PUNCH_SPEED = 8.0          # fist radii per second that counts as a punch
IMPACT_DELAY_S = 0.14      # Divergent Fist: the second hit lands this much later
IMPACT_LEN_S = 0.38        # length of the second-impact flare
CAMERA_INDEX = 0           # change if the wrong webcam opens
FRAME_W, FRAME_H = 1280, 720  # capture size
SIM_SCALE = 0.25           # flame simulation resolution (lower = faster, softer)
CV_THREADS = 1             # OpenCV threads: these small images run faster on one
# ------------------------------------------

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def bgr(hex_colour):
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (4, 2, 0)], np.float32)


C_INNER, C_BODY, C_TIP = bgr(COL_INNER), bgr(COL_BODY), bgr(COL_TIP)
C_OUTLINE = bgr(COL_OUTLINE)
ANGLES = np.linspace(0, 2 * np.pi, 120, endpoint=False)
RADIAL = np.stack([np.cos(ANGLES), np.sin(ANGLES)], 1)  # image coords: -y is up


def ensure_model():
    if MODEL_PATH.exists():
        return
    print("Downloading hand_landmarker.task ...")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(MODEL_PATH)


def finger_ratios(world):
    """Fingertip-to-wrist over knuckle-to-wrist distance (3D). Low means curled."""
    p = np.array([[l.x, l.y, l.z] for l in world])
    tips = np.linalg.norm(p[[8, 12, 16, 20]] - p[0], axis=1)
    mcps = np.linalg.norm(p[[5, 9, 13, 17]] - p[0], axis=1)
    return np.sort(tips / np.maximum(mcps, 1e-6))


def geometry(pts):
    centre = pts[[0, 5, 9, 13, 17]].mean(0)
    reach = np.linalg.norm(pts[[4, 8, 12, 16, 20]] - centre, axis=1).max()
    # Curled fingertips sit close to the centre, so palm length is a second floor.
    palm = np.linalg.norm(pts[9] - pts[0])
    return centre, max(reach, 0.85 * palm, 24.0)


class Hand:
    def __init__(self, pts, seed):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.pts = pts
        self.centre, self.r = geometry(pts)
        self.prev_centre = self.centre
        self.vel = np.zeros(2)
        self.speed = 0.0
        self.level = 0.0
        self.age = 0.0               # seconds since ignition
        self.is_fist = False
        self.fist_seen = -10.0
        self.last_seen = 0.0
        self.peak = 0.0
        self.peak_time = 0.0
        self.impact_at = None
        self.flare = 0.0
        self.bursts = 0
        self.spark_debt = 0.0
        n = TONGUE_COUNT
        span = np.linspace(-1.05 * np.pi, 0.05 * np.pi, n)  # upper side of the fist
        self.t_angle = span + rng.uniform(-0.16, 0.16, n)
        self.t_len = rng.uniform(0.45, 0.9, n)
        self.t_len[n // 2] = 1.2
        self.t_phase = rng.uniform(0, 2 * np.pi, n)
        self.phase = rng.uniform(0, 2 * np.pi, 4)

    def observe(self, pts, ratios, now, dt):
        centre, r = geometry(pts)
        v = (centre - self.centre) / dt
        self.vel += (v - self.vel) * min(1.0, dt * 14)
        # sideways speed plus growth speed (a punch towards the camera)
        speed = np.linalg.norm(v) / r + 2.0 * max(r - self.r, 0) / r / dt
        self.speed = speed
        self.centre = centre
        self.r += (r - self.r) * min(1.0, dt * 25)
        self.pts = pts
        self.last_seen = now

        if self.is_fist:   # easier to stay a fist than to become one
            fist = ratios[2] < 1.55 and ratios[3] < 1.80
        else:
            fist = ratios[3] < 1.38
        if fist:
            self.fist_seen = now
        self.is_fist = fist

        if self.level > 0.5:
            if speed > PUNCH_SPEED and speed > self.peak:
                self.peak, self.peak_time = speed, now
            elif self.peak and speed < 0.35 * self.peak:
                if now - self.peak_time < 0.5 and self.impact_at is None:
                    self.impact_at = now + IMPACT_DELAY_S
                self.peak = 0.0
        if now - self.peak_time > 0.5:
            self.peak = 0.0

    def step(self, now, dt):
        if now - self.last_seen > 0.05:
            self.vel *= max(0.0, 1 - 8 * dt)
            self.speed = 0.0
        if now - self.fist_seen <= FIST_HOLD_S:
            before = self.age
            self.level = min(1.0, self.level + dt / RAMP_UP_S)
            self.age += dt
            if before < IGNITE_DELAY_S <= self.age:
                self.bursts += 1
        else:
            self.level = max(0.0, self.level - dt / RAMP_DOWN_S)
            self.impact_at = None
            if self.level == 0:
                self.age = 0.0
        if self.impact_at is not None and now >= self.impact_at:
            self.impact_at, self.flare = None, 1.0
            self.bursts += 1
        else:
            self.flare = max(0.0, self.flare - dt / IMPACT_LEN_S)

    @property
    def feeding(self):
        return self.level > 0 and self.is_fist

    def shape(self, t, size, tongue):
        """Ragged teardrop that feeds the simulation, in frame pixels."""
        r, a, p = self.r, ANGLES, self.phase
        noise = (0.55 * np.sin(3 * a + 4.0 * t + p[0]) + 0.30 * np.sin(7 * a - 7.0 * t + p[1]) +
                 0.15 * np.sin(13 * a + 11.0 * t + p[2]))
        up = np.maximum(0.0, -np.sin(a))
        pts = RADIAL * (r * size * (1.0 + 0.30 * noise + 0.22 * up))[:, None]
        d = np.angle(np.exp(1j * (a[None, :] - self.t_angle[:, None])))
        s = np.clip(1 - np.abs(d) / 0.34, 0, 1) ** 1.8
        length = (tongue * TONGUE_HEIGHT * r * self.t_len *
                  (0.6 + 0.4 * np.sin(9.0 * t + self.t_phase)))
        pts[:, 1] -= (s * length[:, None]).sum(0)
        pts[:, 0] += (s ** 2 * (0.3 * length * np.sin(6 * t + self.t_phase))[:, None]).sum(0)
        grow = (0.45 + 0.55 * self.level) * (1 + 0.55 * self.flare)
        if IGNITE_DELAY_S <= self.age < IGNITE_DELAY_S + 0.2:
            grow *= 1.3              # ignition explosion
        return pts * grow + self.centre - [0, 0.15 * r]


def noise_field(rng, h, w, cell_x, cell_y):
    """Smooth noise in -1..1 that wraps vertically so it can scroll for ever."""
    small = rng.uniform(-1, 1, (max(3, 2 * h // cell_y), max(3, w // cell_x))).astype(np.float32)
    tall = cv2.resize(np.vstack([small] * 3), (w, 6 * h), interpolation=cv2.INTER_CUBIC)
    period = tall[2 * h:4 * h]
    return np.clip(np.vstack([period, period[:h + 1]]), -1, 1)


class Flame:
    """Persistent smoke and fire fields: stamped at the fists, then carried up and torn apart."""

    def __init__(self, fw, fh):
        self.w, self.h = int(fw * SIM_SCALE), int(fh * SIM_SCALE)
        w, h = self.w, self.h
        rng = np.random.default_rng(7)
        self.smoke = np.zeros((h, w), np.float32)
        self.fire = np.zeros((h, w), np.float32)
        self.x, self.y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.n_dx = noise_field(rng, h, w, 9, 18)
        self.n_dy = noise_field(rng, h, w, 7, 12)
        self.n_streak = noise_field(rng, h, w, 4, 30)
        self.n_edge = noise_field(rng, h, w, 3, 8)
        self.radius = 25.0           # typical fist radius in simulation pixels

    def scroll(self, field, pixels):
        off = int(pixels) % (2 * self.h)
        return field[off:off + self.h]

    def advect(self, dt, t, fed):
        if not self.smoke.any():
            return
        r = self.radius
        turb = float(TURBULENCE * r * dt)
        map_x = self.x + self.scroll(self.n_dx, t * r * 3.0) * turb
        map_y = self.y + float(RISE_SPEED * r * dt) + self.scroll(self.n_dy, t * r * 4.5) * turb * 0.8

        def carry(field):
            return cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR, borderValue=0)

        tear = np.maximum(self.scroll(self.n_edge, t * r * 2.0), 0) * (dt * 0.9)
        life = SMOKE_LIFE if fed else SMOKE_LINGER
        self.smoke = np.maximum(carry(self.smoke) * float(np.exp(-dt / life)) - tear, 0)
        self.fire = np.maximum(carry(self.fire) * float(np.exp(-dt / FIRE_LIFE)) - tear * 1.6, 0)
        if self.smoke.max() < 0.2:
            self.smoke[:] = 0
            self.fire[:] = 0

    def stamp(self, hand, t):
        r = hand.r * SIM_SCALE
        self.radius += float(r - self.radius) * 0.2

        def poly(size, tongue):
            return np.round(hand.shape(t, size, tongue) * SIM_SCALE * 16).astype(np.int32)

        move = np.linalg.norm(hand.centre - hand.prev_centre) / hand.r
        for field, size, tongue, width, gain in ((self.smoke, SMOKE_SIZE, 1.35, 1.7, 1.0),
                                                 (self.fire, FIRE_SIZE, 0.75, 1.15, 1.0)):
            if field is self.fire and hand.age < IGNITE_DELAY_S:
                continue
            mask = np.zeros((self.h, self.w), np.uint8)
            cv2.fillPoly(mask, [poly(size, tongue)], 255, cv2.LINE_AA, 4)
            if 0.15 < move < 6:      # fill the gap between frames: the ribbon trail
                a = tuple(int(v) for v in hand.prev_centre * SIM_SCALE)
                b = tuple(int(v) for v in hand.centre * SIM_SCALE)
                cv2.line(mask, a, b, 255, max(1, int(width * r * hand.level)), cv2.LINE_AA)
            value = mask.astype(np.float32) * (gain / 255)
            if field is self.fire:   # uneven feeding gives vertical streaks
                streak = self.scroll(self.n_streak, t * r * 7.0)
                value *= np.clip(0.82 + 0.55 * streak, 0, 1)
            np.maximum(field, value, out=field)


class Sparks:
    """Flying dashes: cyan sparks and black shards."""
    N = 260

    def __init__(self):
        self.rng = np.random.default_rng(3)
        self.pos = np.zeros((self.N, 2))
        self.vel = np.zeros((self.N, 2))
        self.age = np.full(self.N, 9.0)
        self.life = np.ones(self.N)
        self.size = np.ones(self.N)
        self.dark = np.zeros(self.N, bool)
        self.next = 0

    def emit(self, origin, direction, speed, life, size, dark_share=0.3):
        k = len(direction)
        i = (self.next + np.arange(k)) % self.N
        self.next = (self.next + k) % self.N
        self.pos[i] = origin
        self.vel[i] = direction * self.rng.uniform(0.6, 1.3, (k, 1)) * speed
        self.age[i] = 0
        self.life[i] = life * self.rng.uniform(0.6, 1.3, k)
        self.size[i] = self.rng.uniform(1.0, size, k)
        self.dark[i] = self.rng.random(k) < dark_share

    def from_hand(self, hand, dt):
        rng, r = self.rng, hand.r
        if hand.bursts:              # radial explosion
            a = rng.uniform(0, 2 * np.pi, BURST_SPARKS)
            d = np.stack([np.cos(a), np.sin(a)], 1)
            self.emit(hand.centre + d * r * 1.0, d, 7.0 * r, 0.28, 4.0, 0.15)
            hand.bursts = 0
        if not hand.feeding:
            return
        fast = hand.speed > 0.4 * PUNCH_SPEED
        hand.spark_debt += dt * SPARK_RATE * (5 if fast else 1)
        k = int(hand.spark_debt)
        if not k:
            return
        hand.spark_debt -= k
        if fast:                     # flung off the leading side
            heading = np.arctan2(hand.vel[1], hand.vel[0])
            a = heading + rng.uniform(-0.6, 0.6, k)
        else:
            a = rng.uniform(-1.1 * np.pi, 0.1 * np.pi, k)
        d = np.stack([np.cos(a), np.sin(a)], 1)
        self.emit(hand.centre + d * r * rng.uniform(1.1, 1.7, (k, 1)), d,
                  (5.0 if fast else 1.8) * r, 0.4, 3.5)

    def draw(self, frame, dt):
        self.age += dt
        self.pos += self.vel * dt
        self.vel *= float(np.exp(-2.5 * dt))
        for i in np.flatnonzero(self.age < self.life):
            left = 1 - self.age[i] / self.life[i]
            head, v = self.pos[i], self.vel[i]
            tail = head - v * 0.05
            side = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-6)
            mid = (head + tail) / 2 + side * 3.0 * np.sin(self.age[i] * 40 + i)
            line = np.round(np.array([head, mid, tail])).astype(np.int32)
            colour = C_OUTLINE if self.dark[i] else C_BODY
            cv2.polylines(frame, [line], False, colour.tolist(),
                          max(1, int(round(self.size[i] * left))), cv2.LINE_AA)


def ellipse(size):
    size = max(3, int(size) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def skin_mask(small, lm, r):
    """Tight mask of the real hand (and bare forearm) so the flame hugs the skin.

    lm are the 21 landmarks in the coordinates of `small`, r is the fist radius there.
    """
    h, w = small.shape[:2]
    p = np.round(lm).astype(np.int32)
    palm = max(4.0, float(np.linalg.norm(lm[9] - lm[0])))

    # bones drawn thick: these pixels are hand for sure, whatever the light
    core = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(core, cv2.convexHull(p[[0, 1, 2, 5, 9, 13, 17]]), 255)
    for chain in ([0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                  [13, 14, 15, 16], [17, 18, 19, 20]):
        cv2.polylines(core, [p[chain]], False, 255, max(2, int(0.16 * palm)), cv2.LINE_AA)

    # where skin may extend: around the hull and down the forearm
    allowed = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(allowed, cv2.convexHull(p), 255)
    allowed = cv2.dilate(allowed, ellipse(2 * HAND_PAD * r))
    elbow = np.round(lm[0] - (lm[9] - lm[0]) * 1.6).astype(np.int32)
    cv2.line(allowed, p[0].tolist(), elbow.tolist(), 255, max(2, int(palm * 0.95)))

    # learn this person's skin colour from the landmarks themselves
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    inside = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
    skin = np.zeros_like(core)
    if len(inside) >= 8:
        cr, cb = np.median(ycc[inside[:, 1], inside[:, 0], 1:].astype(np.float32), 0)
        if np.hypot(cr - 128, cb - 128) > 9:  # grey light or gloves: use bones only
            dcr = cv2.absdiff(ycc[..., 1], float(cr))
            dcb = cv2.absdiff(ycc[..., 2], float(cb))
            skin = cv2.compare(cv2.add(dcr, dcb), 17, cv2.CMP_LT)
            skin = cv2.bitwise_and(skin, allowed)
    mask = cv2.bitwise_or(core, skin)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(0.12 * r))


def make_ramp():
    u = np.linspace(0, 1, 256, dtype=np.float32)[:, None]
    ramp = np.where(u < 0.35, C_TIP + (C_BODY - C_TIP) * (u / 0.35),
                    C_BODY + (C_INNER - C_BODY) * np.clip((u - 0.55) / 0.45, 0, 1))
    return ramp.astype(np.uint8).reshape(256, 1, 3)


RAMP = make_ramp()


def three(mask):
    return cv2.merge([mask, mask, mask])


def hand_mask(frame, hands, w, h, mid):
    """One mask of all visible hands at composing resolution (w x h)."""
    mask = np.zeros((h, w), np.uint8)
    for hand in hands:
        cx, cy, reach = hand.centre[0], hand.centre[1], 2.4 * hand.r
        x0, y0 = max(0, int((cx - reach) * mid)), max(0, int((cy - reach) * mid))
        x1, y1 = min(w, int((cx + reach) * mid)), min(h, int((cy + reach) * mid))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = frame[int(y0 / mid):int(y1 / mid), int(x0 / mid):int(x1 / mid)]
        small = cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        found = skin_mask(small, hand.pts * mid - [x0, y0], hand.r * mid)
        np.maximum(mask[y0:y1, x0:x1], found, out=mask[y0:y1, x0:x1])
    return mask


def regions(flame):
    """Separate boxes around the live flame, so empty screen costs nothing."""
    live = cv2.compare(flame.smoke, 0.2, cv2.CMP_GT)
    pad = int(max(8, 0.4 * flame.radius))
    live = cv2.dilate(live, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad + 1, 2 * pad + 1)))
    contours = cv2.findContours(live, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        box = [x, y, x + w, y + h]
        while True:                  # merge boxes that overlap
            hit = next((o for o in boxes if o[0] < box[2] and box[0] < o[2] and
                        o[1] < box[3] and box[1] < o[3]), None)
            if hit is None:
                break
            boxes.remove(hit)
            box = [min(box[0], hit[0]), min(box[1], hit[1]), max(box[2], hit[2]), max(box[3], hit[3])]
        boxes.append(box)
    return boxes


def level8(a, gain, offset, b=None, b_gain=0.0):
    """clip(a*gain + b*b_gain + offset, 0, 1) as 0..255."""
    b = a if b is None else b
    return cv2.addWeighted(a, gain * 255, b, b_gain * 255, offset * 255, dtype=cv2.CV_8U)


def mul(a, b):
    return cv2.multiply(a, b, scale=1 / 255)


def compose(frame, flame, hands, t):
    """Turn the simulation fields into black shell, cyan fire and glow on the frame."""
    boxes = regions(flame)
    if not boxes:
        return
    mid = 2 * SIM_SCALE              # edges are cut at twice the simulation size
    mw, mh = flame.w * 2, flame.h * 2
    hands_hard = hand_mask(frame, hands, mw, mh, mid)
    r = float(flame.radius)
    edge = ellipse(2 * OUTLINE_PX * mid + 1)
    ragged_field = flame.scroll(flame.n_edge, t * r * 5.0)
    streak_field = flame.scroll(flame.n_streak, t * r * 6.0)

    for x0, y0, x1, y1 in boxes:
        size = ((x1 - x0) * 2, (y1 - y0) * 2)
        w, h = size

        def up(field):
            return cv2.resize(field[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)

        ragged, streak = up(ragged_field), up(streak_field)
        smoke, fire = up(flame.smoke), up(flame.fire)
        fire = cv2.scaleAdd(streak, 0.14, fire)
        fire = cv2.scaleAdd(ragged, 0.11, fire)
        black = level8(smoke, 14, -0.34 * 14, ragged, 0.24 * 14)
        cyan = level8(fire, 14, -0.40 * 14)
        black = cv2.max(black, cv2.dilate(cyan, edge))

        hard = hands_hard[y0 * 2:y1 * 2, x0 * 2:x1 * 2]
        has_hand = cv2.countNonZero(hard) > 0
        u = level8(fire, 1.7, -0.40 * 1.7)
        skin = np.zeros_like(hard)
        if has_hand:                 # hottest right against the fist
            skin = cv2.GaussianBlur(cv2.erode(hard, ellipse(3)), (0, 0), 0.7)
            dist = cv2.distanceTransform(255 - hard, cv2.DIST_L2, 3)
            u = cv2.max(u, mul(level8(dist, -1 / (1.6 * r), 1.0), cyan))
        u = cv2.subtract(u, level8(streak, -0.7, -0.25 * 0.7))  # dark lanes in the fire
        colour = cv2.LUT(three(u), RAMP)

        show = level8(skin, -(1 - HAND_COVER) / 255, 1.0)
        a_black, a_cyan = mul(black, show), mul(cyan, show)
        ink = np.empty_like(colour)
        ink[:] = C_OUTLINE.astype(np.uint8)
        premult = cv2.add(mul(ink, three(mul(a_black, 255 - a_cyan))), mul(colour, three(a_cyan)))
        keep = mul(255 - a_black, 255 - a_cyan)
        if has_hand:                 # faint cyan light on the edge of the skin
            inner = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
            lit = mul(level8(inner, -1 / (0.5 * r), 1.0), skin)
            lit = mul(lit, level8(smoke, 2, 0))
            lit = cv2.convertScaleAbs(lit, alpha=HAND_TINT * (1 - HAND_COVER))
            body = np.empty_like(colour)
            body[:] = C_BODY.astype(np.uint8)
            premult = cv2.add(mul(premult, three(255 - lit)), mul(body, three(lit)))
            keep = mul(keep, 255 - lit)

        glow = cv2.resize(mul(colour, three(a_cyan)), (max(2, w // 4), max(2, h // 4)),
                          interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, 0.15 * r))
        glow = cv2.convertScaleAbs(glow, alpha=BLOOM_STRENGTH)
        glow = mul(cv2.resize(glow, size), three(level8(skin, -0.75 / 255, 1.0)))

        fx0, fy0 = int(x0 / SIM_SCALE), int(y0 / SIM_SCALE)
        fx1 = min(frame.shape[1], int(x1 / SIM_SCALE))
        fy1 = min(frame.shape[0], int(y1 / SIM_SCALE))
        roi = frame[fy0:fy1, fx0:fx1]
        full = (fx1 - fx0, fy1 - fy0)
        premult, keep, glow = (cv2.resize(m, full) for m in (premult, keep, glow))
        out = cv2.add(mul(roi, three(keep)), premult)
        roi[:] = cv2.add(out, mul(glow, 255 - out))


def draw_strands(frame, hand, t):
    """Thin threads of energy whipping upwards through the flame."""
    if not hand.feeding or hand.age < IGNITE_DELAY_S:
        return
    r = hand.r
    for i in range(STRAND_COUNT):
        q = (t * 2.2 + i / STRAND_COUNT + hand.phase[i % 4]) % 1.0
        k = np.linspace(0, 1, 9)
        y = hand.centre[1] - r * (0.5 + 1.1 * q + 0.8 * (1 - q) * k)
        x = (hand.centre[0] + r * ((i - (STRAND_COUNT - 1) / 2) * 0.55 +
                                   0.22 * np.sin(k * 2.6 + t * 12 + i * 2)))
        line = np.round(np.stack([x, y], 1)).astype(np.int32)
        cv2.polylines(frame, [line], False, C_BODY.tolist(), 2 if q < 0.6 else 1, cv2.LINE_AA)


class Effect:
    def __init__(self):
        self.hands = []
        self.seed = 1
        self.prev = None
        self.flame = None
        self.sparks = Sparks()

    def __call__(self, frame, detections, now):
        """detections: list of (21x2 pixel landmarks, sorted finger ratios)."""
        dt = 1 / 30 if self.prev is None else min(0.1, max(1e-3, now - self.prev))
        self.prev = now
        if self.flame is None:
            self.flame = Flame(frame.shape[1], frame.shape[0])
        for hand in self.hands:
            hand.prev_centre = hand.centre
        free = list(self.hands)
        for pts, ratios in detections:
            centre, r = geometry(pts)
            best = min(free, key=lambda h: np.linalg.norm(h.centre - centre), default=None)
            if best is None or np.linalg.norm(best.centre - centre) > max(6 * r, 300):
                best = Hand(pts, self.seed)
                self.seed += 1
                self.hands.append(best)
            else:
                free.remove(best)
            best.observe(pts, ratios, now, dt)
        for hand in self.hands:
            hand.step(now, dt)
        self.hands = [h for h in self.hands if h.level > 0 or now - h.last_seen < 0.5]

        self.flame.advect(dt, now, any(h.feeding for h in self.hands))
        for hand in self.hands:
            if hand.feeding:
                self.flame.stamp(hand, now)
        compose(frame, self.flame, [h for h in self.hands if now - h.last_seen < 0.2], now)
        for hand in self.hands:
            draw_strands(frame, hand, now)
            self.sparks.from_hand(hand, dt)
        self.sparks.draw(frame, dt)
        return frame


def make_landmarker():
    ensure_model()
    options = vision.HandLandmarkerOptions(
        # read the bytes ourselves: works with non-English folder names on Windows
        base_options=mp_tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4)
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, frame, timestamp_ms):
    half = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(half, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
    fh, fw = frame.shape[:2]
    return [(np.array([[p.x * fw, p.y * fh] for p in lm]), finger_ratios(world))
            for lm, world in zip(result.hand_landmarks, result.hand_world_landmarks)]


def open_camera():
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit("Could not open the camera. Close other apps using it, or change CAMERA_INDEX.")
    return cap


def main():
    cv2.setNumThreads(CV_THREADS)
    landmarker = make_landmarker()
    cap = open_camera()
    effect = Effect()
    start = last = time.perf_counter()
    last_ms, fps = -1, 0.0
    title = "Cursed Energy"
    # track the next frame on a second thread while this one is being drawn
    tracker = ThreadPoolExecutor(max_workers=1)
    pending = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            last_ms = max(last_ms + 1, int((now - start) * 1000))
            job = tracker.submit(detect, landmarker, frame, last_ms)
            ready, pending = pending, (frame, job, now)
            if ready is None:
                continue
            shown, found, stamp = ready
            effect(shown, found.result(), stamp)
            clock = time.perf_counter()
            inst = 1.0 / max(clock - last, 1e-6)
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            last = clock
            cv2.putText(shown, f"{fps:4.1f} fps", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(title, shown)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        tracker.shutdown()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
