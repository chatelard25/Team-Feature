"""Teaser GIF: how the project turns one photo into an 'unease' score.
For three example photos (Low / Mid / High) it shows the photo, two of the image features
we measure (flat empty surfaces, edges & long straight lines) and the human score."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, S = 720, 405, 405            # frame size, square photo size
IMG = "/home/claude/site/static/images/"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)
NAVY, ORANGE, BLUE, GRAY, INK, MUTED = (31, 56, 100), (237, 125, 49), (46, 117, 182), (165, 165, 165), (38, 38, 38), (110, 110, 110)

EX = [("ex_low.jpg", 1.3, "Low"), ("ex_mid.jpg", 2.0, "Mid"), ("ex_high.jpg", 3.1, "High")]
STEPS = ["Input photo", "Flat, empty surfaces", "Edges & long lines", "Human score"]


def load(name):
    bgr = cv2.imread(IMG + name)
    return cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)


def flat_overlay(bgr):
    """Same idea as the 'flat empty area' feature: 16-px blocks with almost no texture."""
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255
    k = 15
    out = (bgr * 0.45).astype(np.uint8)
    mask = np.zeros(g.shape, np.uint8)
    for y in range(0, S - k + 1, k):
        for x in range(0, S - k + 1, k):
            if g[y:y + k, x:x + k].std() < 0.04:
                mask[y:y + k, x:x + k] = 255
    tint = np.zeros_like(bgr); tint[:] = (230, 200, 90)            # light blue-cyan in BGR
    blend = cv2.addWeighted(bgr, 0.45, tint, 0.55, 0)
    out[mask > 0] = blend[mask > 0]
    share = (mask > 0).mean()
    return out, share


def edge_overlay(bgr):
    """Canny edges (detail / clutter) and Hough long straight lines (structure)."""
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    med = np.median(g)
    e = cv2.Canny(g, 0.66 * med, 1.33 * med)
    out = np.full_like(bgr, 25)
    out[e > 0] = (235, 235, 235)
    lines = cv2.HoughLinesP(e, 1, np.pi / 180, 60, minLineLength=S // 6, maxLineGap=4)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(out, (x1, y1), (x2, y2), (49, 125, 237), 2, cv2.LINE_AA)   # orange in BGR
    return out


def side_panel(step, ex_i, score, cls, extra=""):
    im = Image.new("RGB", (W - S, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    x = 26
    d.text((x, 22), "How liminal does this", font=f(17, True), fill=NAVY)
    d.text((x, 44), "space feel?", font=f(17, True), fill=NAVY)
    y = 92
    for i, s in enumerate(STEPS):
        on = i == step
        col = ORANGE if on else (GRAY if i > step else MUTED)
        d.ellipse((x, y, x + 22, y + 22), fill=col)
        d.text((x + 11, y + 11), str(i + 1), font=f(12, True), fill=(255, 255, 255), anchor="mm")
        d.text((x + 34, y + 2), s, font=f(15, on), fill=INK if on else MUTED)
        y += 36
    if extra:
        d.text((x, y + 4), extra, font=f(13), fill=MUTED)
    if step == 3:
        # score bar 1..5 with Low / Mid / High zones
        bx0, bx1, by = x, W - S - 30, 290
        span = lambda v: bx0 + (v - 1) / 4 * (bx1 - bx0)
        for a, b, c in [(1, 1.67, BLUE), (1.67, 2.33, GRAY), (2.33, 5, ORANGE)]:
            d.rectangle((span(a), by, span(b), by + 12), fill=c)
        for v in range(1, 6):
            d.text((span(v), by + 26), str(v), font=f(12), fill=MUTED, anchor="mm")
        px = span(score)
        d.polygon([(px - 8, by - 14), (px + 8, by - 14), (px, by - 2)], fill=INK)
        d.text((x, by - 52), f"{score:.1f} / 5  →  {cls}", font=f(22, True), fill=INK)
    d.text((x, H - 26), "Team Feature · SME3006 Machine Learning", font=f(11), fill=MUTED)
    dots = "".join("● " if i == ex_i else "○ " for i in range(3))
    d.text((W - S - 30, 22), dots.strip(), font=f(11), fill=MUTED, anchor="ra")
    return im


def frame(photo_bgr, panel):
    im = Image.new("RGB", (W, H), (255, 255, 255))
    im.paste(Image.fromarray(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB)), (0, 0))
    im.paste(panel, (S, 0))
    return im


frames, durs = [], []
def add(im, ms):
    frames.append(im); durs.append(ms)

def fade(a, b, n=2, ms=80):
    for t in range(1, n + 1):
        add(Image.blend(a, b, t / (n + 1)), ms)

prev = None
for i, (name, score, cls) in enumerate(EX):
    bgr = load(name)
    flat, share = flat_overlay(bgr)
    edges = edge_overlay(bgr)
    seq = [(bgr, 0, ""), (flat, 1, f"{share:.0%} of the photo is flat"), (edges, 2, "white = detail, orange = lines"), (bgr, 3, "")]
    for img, step, extra in seq:
        cur = frame(img, side_panel(step, i, score, cls, extra))
        if prev is not None:
            fade(prev, cur)
        add(cur, 2200 if step == 3 else 1500)
        prev = cur
fade(prev, frames[0])

pal = [im.convert("P", palette=Image.ADAPTIVE, colors=256, dither=Image.Dither.NONE) for im in frames]
pal[0].save("/home/claude/site/static/media/teaser.gif", save_all=True, append_images=pal[1:],
            duration=durs, loop=0, disposal=1)
print(len(frames), "frames")
