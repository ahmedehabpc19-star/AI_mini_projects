"""Hand Portal: a live, filtered "window" stretched between your two hands.

Filters only. Two gestures, nothing else:
  pinch (thumb + index touch) ... next filter
  peace sign (hold a moment) .... previous filter

Run:   python main.py     (q quits)
"""

import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

HERE = os.path.dirname(os.path.abspath(__file__))

HAND_MODEL = os.path.join(HERE, "hand_landmarker.task")
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
# Optional. If this file sits next to main.py, filters apply to people only.
SELFIE_MODEL = os.path.join(HERE, "selfie_segmenter.tflite")

WINDOW = "Hand Portal"
THUMB_TIP, INDEX_TIP = 4, 8

SMOOTHING = 0.6        # weight of the previous corner position
HOLD_FRAMES = 10       # frames the portal survives after a hand is lost
MIN_AREA = 400         # px^2; smaller quads are not worth drawing

PINCH_ON, PINCH_OFF = 0.25, 0.45   # thumb-index gap relative to palm length
PINCH_COOLDOWN = 1.0               # seconds between pinch switches
PEACE_HOLD = 0.8                   # seconds to hold a peace sign

# Colours are BGR.
WHITE = (255, 255, 255)
CYAN = (255, 255, 0)
YELLOW = (0, 255, 255)
DARK = (20, 20, 20)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def ensure_hand_model():
    """Download the hand model once. A partial download is never kept."""
    if os.path.exists(HAND_MODEL):
        return
    print("Downloading hand_landmarker.task ...")
    tmp = HAND_MODEL + ".part"
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        os.replace(tmp, HAND_MODEL)
    except OSError as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"Download failed: {exc}\nDownload it manually from\n  "
                 f"{HAND_MODEL_URL}\nand save it as {HAND_MODEL}")


def create_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_segmenter():
    """Return a selfie segmenter, or None if it is unavailable."""
    if not os.path.exists(SELFIE_MODEL):
        print("No selfie_segmenter.tflite found: filters apply to the whole portal.")
        return None
    try:
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=SELFIE_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        return vision.ImageSegmenter.create_from_options(options)
    except Exception as exc:  # optional feature: never let it stop the app
        print(f"Segmenter disabled ({exc})")
        return None


def person_mask(segmenter, mp_image, timestamp_ms):
    """Float mask (H, W) in 0..1, where 1 means 'person'."""
    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    mask = np.squeeze(result.confidence_masks[0].numpy_view())
    return mask.astype(np.float32).copy()


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def hand_points(result, width, height):
    """Return the raw quad from a detection result, or None without two hands.

    Hands are told apart by screen position, not by MediaPipe's handedness
    label, so it does not matter which way the palms face.
    """
    if len(result.hand_landmarks) < 2:
        return None

    hands = sorted(result.hand_landmarks[:2], key=lambda lm: lm[0].x)  # wrist x

    def pixel(lm, i):
        return (lm[i].x * width, lm[i].y * height)

    left, right = hands
    return np.array([pixel(left, INDEX_TIP), pixel(right, INDEX_TIP),
                     pixel(right, THUMB_TIP), pixel(left, THUMB_TIP)],
                    dtype=np.float32)


def segments_cross(a, b, c, d):
    """True if segment ab properly crosses segment cd."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (side(a, b, c) * side(a, b, d) < 0 and
            side(c, d, a) * side(c, d, b) < 0)


def signed_area(quad):
    """Shoelace formula. Positive = clockwise on screen (y points down)."""
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def order_quad(q):
    """Make [L index, R index, R thumb, L thumb] a simple, clockwise quad.

    The result is in top-left, top-right, bottom-right, bottom-left order.
    """
    q = q.copy()
    if segments_cross(q[0], q[1], q[2], q[3]):    # top and bottom edges cross
        q[[1, 2]] = q[[2, 1]]                     # one hand is upside down
    if segments_cross(q[1], q[2], q[3], q[0]):    # side edges cross
        q[[0, 1]] = q[[1, 0]]
    if signed_area(q) < 0:                        # would render mirrored
        q = q[[3, 2, 1, 0]]                       # swap top and bottom
    return q


def angle_deg(a, b, c):
    """Angle at b between the segments b->a and b->c, in degrees."""
    v1 = np.array([a.x - b.x, a.y - b.y], dtype=np.float64)
    v2 = np.array([c.x - b.x, c.y - b.y], dtype=np.float64)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))))


def fingers_up(lm):
    """[thumb, index, middle, ring, pinky] as booleans.

    Straightness, not height, so it works however the hand is turned.
    """
    thumb = angle_deg(lm[2], lm[3], lm[4]) > 150
    out = [thumb]
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        out.append(angle_deg(lm[mcp], lm[pip], lm[tip]) > 160)
    return out


def pose_of(lm):
    """Name the held gesture, or 'none'."""
    f = fingers_up(lm)
    if f[1] and f[2] and f[3] and f[4]:
        return "open"
    if f[1] and f[2] and f[3] and not f[4]:
        return "three"
    if f[1] and f[2] and not f[3] and not f[4]:
        return "peace"
    if f[0] and not any(f[1:]):
        # only a clearly vertical thumb counts, so a loose hand is not a command
        dy = lm[4].y - lm[3].y
        if dy < -0.03:
            return "thumb_up"
        if dy > 0.03:
            return "thumb_down"
        return "none"
    if not any(f):
        return "fist"
    return "none"


# --------------------------------------------------------------------------
# Filters: each takes (BGR image, time in ms), returns an image of equal size
# --------------------------------------------------------------------------
def mono(img, t=0):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def sketch(img, t=0):
    h, w = img.shape[:2]
    # pencilSketch is slow, so process large portals at reduced resolution.
    scale = min(1.0, 480 / max(h, w))
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    grey, _ = cv2.pencilSketch(small, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(cv2.resize(grey, (w, h)), cv2.COLOR_GRAY2BGR)


SEPIA_MATRIX = np.array([[0.131, 0.534, 0.272],   # new blue
                         [0.168, 0.686, 0.349],   # new green
                         [0.189, 0.769, 0.393]],  # new red
                        dtype=np.float32)


def sepia(img, t=0):
    return cv2.transform(img, SEPIA_MATRIX)       # saturates at 255


def kaleidoscope(img, t=0):
    """Shrink to a tile, then mirror it into a 2 x 2 grid."""
    h, w = img.shape[:2]
    tile = cv2.resize(img, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    top = np.hstack((tile, cv2.flip(tile, 1)))
    return np.vstack((top, cv2.flip(top, 0)))[:h, :w]


def glitch(img, t=0, slices=12, max_shift=30, split=6):
    """Shift horizontal slices sideways and offset the red channel.

    Also accepts a single-channel mask, which is shifted but not colour split.
    """
    rng = np.random.default_rng(t)   # same t = same shifts (needed for masks)
    out = img.copy()
    edges = np.linspace(0, img.shape[0], slices + 1).astype(int)
    for y0, y1 in zip(edges[:-1], edges[1:]):
        shift = int(rng.integers(-max_shift, max_shift + 1))
        out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)
    if out.ndim == 3:
        out[:, :, 2] = np.roll(out[:, :, 2], split, axis=1)
    return out


def thermal(img, t=0):
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(cv2.equalizeHist(grey), cv2.COLORMAP_JET)


def neon(img, t=0):
    """Glowing edges whose colour slowly cycles."""
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 140)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    lines = np.zeros_like(img)
    lines[edges > 0] = hue_colour(t / 20)
    glow = cv2.GaussianBlur(lines, (0, 0), 6)
    return cv2.add(cv2.add(img // 6, lines), cv2.add(glow, glow))


def pixel(img, t=0, block=16):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // block), max(1, h // block)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def matrix_rain(img, t=0, cell=16, tail=10):
    """Green night vision with falling digits."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    out[:, :, 1] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) // 2
    for col, x in enumerate(range(0, w, cell)):
        speed = 0.12 + (col * 37 % 11) / 60          # px per ms, per column
        head = int(t * speed + col * 97) % (h + tail * cell)
        for i in range(tail):
            y = head - i * cell
            if 0 <= y < h + cell:
                char = str((col * 7 + y // cell * 3 + t // 150) % 10)
                colour = (220, 255, 220) if i == 0 else (0, 255 - i * 22, 0)
                cv2.putText(out, char, (x, y), cv2.FONT_HERSHEY_PLAIN, 1.0, colour, 1)
    return out


_tunnel = {"last": None}     # previous TUNNEL output, for the feedback loop


def tunnel(img, t=0):
    """Put the previous output inside the current one, again and again."""
    out = img.copy()
    last = _tunnel["last"]
    if last is not None:
        h, w = img.shape[:2]
        iw, ih = int(w * 0.8), int(h * 0.8)
        x, y = (w - iw) // 2, (h - ih) // 2
        out[y:y + ih, x:x + iw] = cv2.resize(last, (iw, ih))
        cv2.rectangle(out, (x, y), (x + iw, y + ih), hue_colour(t / 15), 2)
    _tunnel["last"] = out
    return out


# --------------------------------------------------------------------------
# Marvel / Doomsday filters
# --------------------------------------------------------------------------
def doomsday(img, t=0):
    """Dark green metal grade with a vignette and rising embers."""
    h, w = img.shape[:2]
    grey = cv2.convertScaleAbs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), alpha=1.45, beta=-35)
    out = cv2.merge([(grey * 0.30).astype(np.uint8), grey, (grey * 0.45).astype(np.uint8)])
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.62), int(h * 0.62)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, w * 0.06)).astype(np.float32) / 255.0
    out = (out * mask[..., None]).astype(np.uint8)
    rng = np.random.default_rng(int(t / 150))
    for _ in range(26):
        x = int(rng.integers(0, max(1, w)))
        y = int((rng.integers(0, max(1, h)) - t * 0.05) % max(1, h))
        cv2.circle(out, (x, y), 2, (70, 255, 130), -1, cv2.LINE_AA)
    return out


def repulsor(img, t=0):
    """Cyan-white glow on the edges, like a powered-up suit."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 50, 130)
    base = cv2.add(img // 3, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))
    glow = cv2.GaussianBlur(base, (0, 0), 7)
    out = cv2.addWeighted(base, 1.0, glow, 1.1, 0)
    out = out.astype(np.float32) * np.array([1.45, 1.10, 0.65], np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def spidey(img, t=0):
    """Red and blue duotone with a web over it."""
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    red = np.dstack([45 * grey, 45 * grey, 235 * grey])
    blue = np.dstack([210 * (1 - grey), 70 * (1 - grey), 25 * (1 - grey)])
    out = np.clip(red + blue, 0, 255).astype(np.uint8)
    web = np.zeros_like(out)
    centre = (w // 2, h // 2)
    for k in range(8):
        a = k * np.pi / 4 + np.pi / 8
        cv2.line(web, centre, (int(centre[0] + np.cos(a) * w), int(centre[1] + np.sin(a) * h)),
                 (235, 235, 235), 1, cv2.LINE_AA)
    for r in range(40, max(h, w), 58):
        cv2.circle(web, centre, r, (235, 235, 235), 1, cv2.LINE_AA)
    return cv2.addWeighted(out, 1.0, web, 0.55, 0)


STONES = ((80, 40, 235), (0, 200, 255), (255, 120, 20),
          (200, 60, 180), (60, 220, 255), (185, 185, 185))


def infinity(img, t=0):
    """Cycles the six stone colours over the scene."""
    stone = np.array(STONES[int(t / 700) % len(STONES)], np.float32)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    out = np.clip(grey[..., None] * stone, 0, 255).astype(np.uint8)
    glow = cv2.GaussianBlur(out, (0, 0), 9)
    return cv2.addWeighted(out, 1.0, glow, 0.55, 0)


def strange(img, t=0):
    """Mirror-dimension sway with warm sparks."""
    h, w = img.shape[:2]
    angle = 22.0 * np.sin(t / 850.0)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.09)
    out = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = np.clip(out.astype(np.float32) * np.array([0.55, 0.80, 1.25], np.float32),
                  0, 255).astype(np.uint8)
    rng = np.random.default_rng(int(t / 120))
    for _ in range(30):
        x = int(rng.integers(0, max(1, w)))
        y = int(rng.integers(0, max(1, h)))
        cv2.circle(out, (x, y), int(rng.integers(1, 3)), (60, 190, 255), -1, cv2.LINE_AA)
    return out


FILTERS = [("DOOMSDAY", doomsday), ("REPULSOR", repulsor), ("SPIDEY", spidey),
           ("INFINITY", infinity), ("STRANGE", strange),
           ("MONO", mono), ("SKETCH", sketch), ("SEPIA", sepia),
           ("KALEIDOSCOPE", kaleidoscope), ("GLITCH", glitch),
           ("THERMAL", thermal), ("NEON", neon), ("PIXEL", pixel),
           ("MATRIX", matrix_rain), ("TUNNEL", tunnel)]
GEOMETRIC = {kaleidoscope, glitch}  # these move pixels, so masks must move too


def render_portal(frame, quad, filter_fn, mask=None, t=0, source=None):
    """Warp the scene into the quad, filter it, and composite it onto frame.

    `mask` is an optional person mask aligned with the source. `source` is the
    image seen through the portal (a frozen frame, or `frame` itself).
    Modifies `frame`.
    """
    fh, fw = frame.shape[:2]
    pts = np.round(quad).astype(np.int32)

    # Part of the quad's bounding box that is actually on screen.
    bx, by, bw, bh = cv2.boundingRect(pts)
    x0, y0 = max(bx, 0), max(by, 0)
    x1, y1 = min(bx + bw, fw), min(by + bh, fh)
    if x1 - x0 < 8 or y1 - y0 < 8 or abs(signed_area(quad)) < MIN_AREA:
        return

    # Homography: bounding rectangle -> quad. A concave quad (or a triangle)
    # has no usable perspective transform, so it becomes a flat window.
    if cv2.isContourConvex(pts):
        rect = np.array([[bx, by], [bx + bw, by],
                         [bx + bw, by + bh], [bx, by + bh]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(rect, quad.astype(np.float32))
    else:
        matrix = np.eye(3)

    warped = cv2.warpPerspective(frame if source is None else source, matrix, (fw, fh), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    roi = warped[y0:y1, x0:x1]
    effect = filter_fn(roi, t)

    if mask is not None:
        # Warp the person mask the same way as the pixels it describes.
        alpha = cv2.warpPerspective(mask, matrix, (fw, fh),
                                    borderMode=cv2.BORDER_REPLICATE)[y0:y1, x0:x1]
        if filter_fn in GEOMETRIC:
            alpha = filter_fn(alpha, t)
        alpha = alpha[..., None]
        effect = (effect * alpha + roi * (1.0 - alpha)).astype(np.uint8)

    # Polygon mask: only pixels inside the quad are replaced.
    inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(inside, [pts - (x0, y0)], 255)
    cv2.copyTo(effect, inside, frame[y0:y1, x0:x1])


def put_text(img, text, origin, scale, thickness):
    """White text with a thin dark shadow."""
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (x + thickness, y + thickness), font, scale, DARK, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, WHITE, thickness, cv2.LINE_AA)


def draw_overlay(frame, quad, name, rainbow=False, t=0):
    pts = np.round(quad).astype(np.int32)
    if rainbow:
        for i in range(4):
            cv2.line(frame, tuple(map(int, pts[i])), tuple(map(int, pts[(i + 1) % 4])),
                     hue_colour(t / 8 + i * 45), 5, cv2.LINE_AA)
    else:
        cv2.polylines(frame, [pts], True, WHITE, 3, cv2.LINE_AA)

    for i in range(4):                            # dots every 10% of each edge
        a, b = quad[i], quad[(i + 1) % 4]
        for step in np.arange(1, 10) / 10:
            x, y = a + (b - a) * step
            cv2.circle(frame, (int(round(x)), int(round(y))), 3, YELLOW, -1, cv2.LINE_AA)

    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 7, CYAN, -1, cv2.LINE_AA)

    # Label just above the top-left corner, kept inside the frame.
    label = f"PORTAL: {name}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x = int(np.clip(pts[0][0], 5, max(5, frame.shape[1] - tw - 5)))
    y = int(np.clip(pts[0][1] - 14, th + 5, frame.shape[0] - 10))
    put_text(frame, label, (x, y), 0.7, 2)


def draw_hud(frame, name, extra=""):
    """Bottom bar on a dark strip so it reads over any background."""
    h, w = frame.shape[:2]
    bar = frame[h - 34:h, 0:w]
    bar[:] = bar // 4
    text = f"{name}   |   pinch: next filter   peace: previous   fist: freeze"
    put_text(frame, text, (12, h - 12), 0.55, 1)
    put_text(frame, "thumb up: photo   thumb down: record   palm: game   3 fingers: help",
             (w - 520, h - 12), 0.5, 1)
    if extra:
        put_text(frame, extra, (12, h - 44), 0.6, 2)


def hue_colour(hue):
    """A bright BGR colour for any hue value (wraps around at 180)."""
    hsv = np.uint8([[[int(hue) % 180, 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


class Pinch:
    """Fires once when a thumb and index finger touch."""

    def __init__(self):
        self.closed = False
        self.ready_at = 0.0

    def update(self, hands, width, height, now):
        """Return the pinch point (x, y) on the frame it happens, else None."""
        size = np.array([width, height])
        ratios, points = [], []
        for lm in hands:
            p = {i: np.array([lm[i].x, lm[i].y]) * size for i in (0, 4, 8, 9)}
            palm = max(np.linalg.norm(p[9] - p[0]), 1.0)
            ratios.append(np.linalg.norm(p[4] - p[8]) / palm)
            points.append((p[4] + p[8]) / 2)
        if not ratios:
            return None                    # keep state if tracking blinks
        best = int(np.argmin(ratios))
        if self.closed:
            self.closed = ratios[best] < PINCH_OFF    # hysteresis
        elif ratios[best] < PINCH_ON:
            self.closed = True
            if now >= self.ready_at:
                self.ready_at = now + PINCH_COOLDOWN
                return points[best]
        return None



# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def draw_hud(frame, name, total):
    """Bottom strip: current filter and the two gestures."""
    h, w = frame.shape[:2]
    bar = frame[h - 34:h, 0:w]
    bar[:] = bar // 4
    put_text(frame, f"{name}   {total} filters", (12, h - 12), 0.6, 2)
    put_text(frame, "pinch: next filter     peace sign (hold): previous", (w - 460, h - 12), 0.5, 1)


def main():
    ensure_hand_model()

    cap = landmarker = None
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            sys.exit("Could not open the webcam. Check that no other app is using it "
                     "and that camera permission is granted.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        landmarker = create_landmarker()

        current = 0
        quad = None
        missing = 0
        pinch = Pinch()
        peace_since = None
        peace_fired = False
        start = previous = time.monotonic()
        last_ts = -1
        failed_reads = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 30:
                    print("Camera stopped delivering frames.")
                    break
                time.sleep(0.03)
                continue
            failed_reads = 0

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.monotonic()
            dt, previous = min(now - previous, 0.1), now
            last_ts = max(last_ts + 1, int((now - start) * 1000))

            result = landmarker.detect_for_video(mp_image, last_ts)
            hands = result.hand_landmarks

            # pinch -> next filter
            pinched = pinch.update(hands, w, h, now)
            if pinched is not None:
                current = (current + 1) % len(FILTERS)
                _tunnel["last"] = None

            # peace held -> previous filter
            pose = pose_of(hands[0]) if hands else "none"
            if pose == "peace":
                if peace_since is None:
                    peace_since, peace_fired = now, False
                elif not peace_fired and now - peace_since >= PEACE_HOLD:
                    current = (current - 1) % len(FILTERS)
                    _tunnel["last"] = None
                    peace_fired = True
            else:
                peace_since, peace_fired = None, False

            raw = hand_points(result, w, h)
            if raw is not None:
                raw = order_quad(raw)
                quad = raw if quad is None else SMOOTHING * quad + (1 - SMOOTHING) * raw
                missing = 0
            elif quad is not None:
                missing += 1
                if missing > HOLD_FRAMES:
                    quad = None
                    _tunnel["last"] = None

            name, filter_fn = FILTERS[current]
            if quad is not None:
                shape = order_quad(quad)
                render_portal(frame, shape, filter_fn, None, last_ts, frame)
                draw_overlay(frame, shape, name, False, last_ts)

            draw_hud(frame, name, len(FILTERS))
            cv2.imshow(WINDOW, frame)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if landmarker is not None:
            landmarker.close()


if __name__ == "__main__":
    main()
