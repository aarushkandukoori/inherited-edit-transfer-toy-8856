"""Toy illustration on synthetic data: what an inherited harness is worth
after the setting changes, and how far measured source gains drift from
true source effects.

Inspired by Yu et al., Self-Improvement Memory Enables Continual Recursive
Self-Improvement (arXiv:2611.18856). This is not a model of their method.
Every design choice here (40 edits per run, effect sizes, two noise levels,
400 runs, the keep rule) belongs to this toy alone.

Toy model, in score points, with additive edit effects.
  * Each source run proposes K candidate harness edits.
  * Edit i has a true source effect s_i and a true target effect t_i.
    Both are Normal(MEAN, SD^2) and their correlation is rho.
    MEAN is slightly negative, so a random edit hurts a little on average.
  * The source optimizer tests each edit once and gets a measured gain
    g_i = s_i + noise. It keeps the edit when g_i > 0.
  * The kept edits form the evolved harness. It is carried to the target
    unchanged, and we sum t_i over the kept edits.
Selection only looks at the source, and the same random draws are reused
at every rho. So the kept set, its true source effect and its measured
source gain are identical at every rho. Only the target value changes.

Standard library only (no numpy, no matplotlib). The figure is drawn into
an RGB pixel buffer and written as PNG with zlib + struct.

Run from the repo root:  python3 src/run_demo.py
"""
import json
import math
import os
import random
import struct
import zlib

K = 40                    # candidate edits per source run (toy choice)
MEAN = -0.2               # mean true effect of a random edit, in points
SD = 1.0                  # spread of true edit effects, in points
N_RUNS = 400              # independent source runs
SEED = 7                  # fixed seed for all synthetic data
NOISE = {"low": 0.5, "high": 2.0}   # sd of one source measurement
RHOS = [i / 20 for i in range(21)]  # source to target correlation grid
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       os.pardir, "results")


# ----------------------------------------------------------------- maths

def phi(x):
    """Standard normal density."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def Phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mean(xs):
    return math.fsum(xs) / len(xs)


def stdev(xs):
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def closed_form(noise_sd, rho):
    """Exact expectations for one toy source run of K edits.

    With g = s + noise and sg = sqrt(SD^2 + noise_sd^2), z = MEAN / sg:
      E[t 1{g>0}] = MEAN Phi(z) + rho SD^2 / sg phi(z)
      E[s 1{g>0}] = the same with rho = 1
      E[g 1{g>0}] = MEAN Phi(z) + sg phi(z)
    The break-even rho sets the first line to zero.
    """
    sg = math.sqrt(SD ** 2 + noise_sd ** 2)
    z = MEAN / sg
    target = K * (MEAN * Phi(z) + rho * SD ** 2 / sg * phi(z))
    src_true = K * (MEAN * Phi(z) + SD ** 2 / sg * phi(z))
    src_measured = K * (MEAN * Phi(z) + sg * phi(z))
    breakeven = -MEAN * Phi(z) * sg / (SD ** 2 * phi(z))
    return target, src_true, src_measured, breakeven


def draw_normals(rng):
    """N_RUNS x K standard normal draws as a list of lists."""
    return [[rng.gauss(0.0, 1.0) for _ in range(K)] for _ in range(N_RUNS)]


def simulate(noise_sd, a, b, e):
    """Run the toy source selection once, then score the kept set per rho."""
    kept = []          # per run: (a_i, b_i, s_i, g_i) of the kept edits
    for ar, br, er in zip(a, b, e):
        run = []
        for ai, bi, ei in zip(ar, br, er):
            s = MEAN + SD * ai              # true source effect
            g = s + noise_sd * ei           # measured source gain
            if g > 0:                       # keep rule (toy choice)
                run.append((ai, bi, s, g))
        kept.append(run)
    total_kept = sum(len(r) for r in kept)
    out = {
        "n_kept": total_kept / N_RUNS,
        "src_true": mean([math.fsum(x[2] for x in r) for r in kept]),
        "src_measured": mean([math.fsum(x[3] for x in r) for r in kept]),
        "target_mean": [],
        "target_se": [],
        "harmful_frac": [],
    }
    for rho in RHOS:
        # Same a and b at every rho, so only the target link changes.
        c = math.sqrt(max(0.0, 1.0 - rho ** 2))
        per_run = []
        harmful = 0
        for r in kept:
            ts = [MEAN + SD * (rho * ai + c * bi) for ai, bi, _, _ in r]
            harmful += sum(1 for t in ts if t < 0)
            per_run.append(math.fsum(ts))
        out["target_mean"].append(mean(per_run))
        out["target_se"].append(stdev(per_run) / math.sqrt(N_RUNS))
        out["harmful_frac"].append(harmful / total_kept)
    return out


def crossing(xs, ys):
    """Smallest x where ys turns positive, by linear interpolation."""
    if ys[0] > 0:
        return float(xs[0])
    for i in range(1, len(xs)):
        if ys[i - 1] <= 0 < ys[i]:
            frac = (0.0 - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
    return "none"


# --------------------------------------------------- tiny raster drawing

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
LIGHT = (200, 200, 200)

# 5x7 bitmap font, rows top to bottom.
FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "10001", "11001", "10101", "10011", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    " ": ("00000",) * 7,
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "01100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00000", "00001", "00010", "00100", "01000", "10000", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
}


def text_w(s, scale=2):
    return (len(s) * 6 - 1) * scale


class Canvas:
    """White RGB pixel buffer with a few drawing primitives."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h * 3))

    def fill(self, x0, y0, x1, y1, c):
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.w - 1, x1), min(self.h - 1, y1)
        if x1 < x0 or y1 < y0:
            return
        row = bytes(c) * (x1 - x0 + 1)
        for y in range(y0, y1 + 1):
            i = 3 * (y * self.w + x0)
            self.px[i:i + len(row)] = row

    def dot(self, x, y, c):
        self.fill(x, y, x, y, c)

    def box(self, x0, y0, x1, y1, c):
        self.fill(x0, y0, x1, y0, c)
        self.fill(x0, y1, x1, y1, c)
        self.fill(x0, y0, x0, y1, c)
        self.fill(x1, y0, x1, y1, c)

    def polyline(self, pts, c, width=1, dash=None):
        """Connect points; dash=(on, off) in pixels, None for solid."""
        lo = -(width // 2)
        hi = lo + width - 1
        count = 0

        def stamp(x, y):
            if dash is None or count % (dash[0] + dash[1]) < dash[0]:
                self.fill(x + lo, y + lo, x + hi, y + hi, c)

        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            dx, dy = xb - xa, yb - ya
            n = int(max(abs(dx), abs(dy))) + 1
            for k in range(n):
                t = k / n
                stamp(round(xa + t * dx), round(ya + t * dy))
                count += 1
        stamp(round(pts[-1][0]), round(pts[-1][1]))

    def text(self, x, y, s, scale=2, c=BLACK, vertical=False):
        """Draw text; (x, y) is top-left, or bottom-left if vertical."""
        for i, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT[" "])
            for r, row in enumerate(glyph):
                for col, bit in enumerate(row):
                    if bit != "1":
                        continue
                    u, v = (i * 6 + col) * scale, r * scale
                    if vertical:
                        px, py = x + v, y - u - scale + 1
                    else:
                        px, py = x + u, y + v
                    self.fill(px, py, px + scale - 1, py + scale - 1, c)

    def save_png(self, path):
        stride = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.px[y * stride:(y + 1) * stride])
                        for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h,
                                            8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def nice_range(lo, hi, target=6):
    """Round axis limits outward to a 1-2-5 tick step; return ticks too."""
    raw = (hi - lo) / target
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw - 1e-12)
    start = math.floor(lo / step + 1e-9)
    stop = math.ceil(hi / step - 1e-9)
    ticks = [round(k * step, 10) for k in range(start, stop + 1)]
    return ticks[0], ticks[-1], ticks


def fmt_tick(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


class Axes:
    """Maps data coordinates to a pixel rectangle on a Canvas."""

    def __init__(self, cv, x0, y0, x1, y1, xlo, xhi, ylo, yhi):
        self.cv = cv
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.xlo, self.xhi, self.ylo, self.yhi = xlo, xhi, ylo, yhi

    def X(self, v):
        return self.x0 + (v - self.xlo) / (self.xhi - self.xlo) * (self.x1 - self.x0)

    def Y(self, v):
        return self.y1 - (v - self.ylo) / (self.yhi - self.ylo) * (self.y1 - self.y0)

    def frame(self):
        self.cv.box(self.x0, self.y0, self.x1, self.y1, BLACK)

    def title(self, lines):
        y = 48 - 18 * (len(lines) - 1)
        for line in lines:
            mid = (self.x0 + self.x1) // 2
            self.cv.text(mid - text_w(line) // 2, y, line)
            y += 18

    def yticks(self, ticks):
        widest = 0
        for v in ticks:
            y = round(self.Y(v))
            lab = fmt_tick(v)
            self.cv.fill(self.x0 - 5, y, self.x0 - 1, y, BLACK)
            self.cv.text(self.x0 - 8 - text_w(lab), y - 7, lab)
            widest = max(widest, text_w(lab))
        return widest

    def ylabel(self, s, widest):
        x = self.x0 - 8 - widest - 10 - 14
        y = (self.y0 + self.y1) // 2 + text_w(s) // 2
        self.cv.text(x, y, s, vertical=True)

    def xticks(self, values, labels):
        for v, lab in zip(values, labels):
            x = round(self.X(v))
            self.cv.fill(x, self.y1 + 1, x, self.y1 + 5, BLACK)
            self.cv.text(x - text_w(lab) // 2, self.y1 + 9, lab)

    def xlabel(self, s):
        mid = (self.x0 + self.x1) // 2
        self.cv.text(mid - text_w(s) // 2, self.y1 + 30, s)


def disc(cv, cx, cy, r, c):
    for dy in range(-r, r + 1):
        dx = int(math.sqrt(r * r - dy * dy))
        cv.fill(cx - dx, cy + dy, cx + dx, cy + dy, c)


def marker(cv, name, x, y):
    """Low noise: filled black circle. High noise: white square."""
    if name == "low":
        disc(cv, x, y, 4, BLACK)
    else:
        cv.fill(x - 4, y - 4, x + 4, y + 4, WHITE)
        cv.box(x - 4, y - 4, x + 4, y + 4, BLACK)


def hatched(cv, x0, y0, x1, y1):
    """White rectangle with '/' hatching and a black border."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    cv.fill(x0, y0, x1, y1, WHITE)
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            if (x + y) % 8 == 0:
                cv.dot(x, y, BLACK)
    cv.box(x0, y0, x1, y1, BLACK)


def shaded(cv, x0, y0, x1, y1):
    cv.fill(x0, y0, x1, y1, GRAY)
    cv.box(x0, y0, x1, y1, BLACK)


def legend(cv, x, y, entries):
    """entries: list of (draw_sample(cx, cy), label)."""
    width = 44 + max(text_w(lab) for _, lab in entries) + 8
    height = 18 * len(entries) + 8
    cv.fill(x, y, x + width, y + height, WHITE)
    cv.box(x, y, x + width, y + height, LIGHT)
    for i, (draw, lab) in enumerate(entries):
        cy = y + 6 + 18 * i + 7
        draw(x + 22, cy)
        cv.text(x + 44, cy - 7, lab)


def make_figure(sims, breakevens, path):
    """Two panels, black and white friendly, 900x528 px."""
    W, H = 900, 528
    cv = Canvas(W, H)
    title = "SYNTHETIC DATA TOY: KEPT SOURCE EDITS AFTER A SETTING CHANGE"
    cv.text((W - text_w(title)) // 2, 6, title)

    # ---- panel (a): true target effect of the kept edits against rho
    fine = [i / 100 for i in range(101)]
    curves = {n: [closed_form(sd, r)[0] for r in fine] for n, sd in NOISE.items()}
    vals = [0.0]
    for n in NOISE:
        vals += curves[n]
        for m, s in zip(sims[n]["target_mean"], sims[n]["target_se"]):
            vals += [m - s, m + s]
    lo, hi = min(vals), max(vals)
    hi += 0.45 * (hi - lo)           # headroom for the legend
    ylo, yhi, yt = nice_range(lo, hi)
    ax = Axes(cv, 80, 70, 500, 440, 0.0, 1.0, ylo, yhi)
    ax.title(["(A) KEPT HARNESS ON THE TARGET"])

    yz = ax.Y(0.0)
    cv.polyline([(ax.x0, yz), (ax.x1, yz)], GRAY, 1, (2, 3))
    for row, n in enumerate(NOISE):
        be = breakevens[n]
        if isinstance(be, str):
            continue
        x = ax.X(be)
        cv.polyline([(x, ax.y0), (x, ax.y1)], BLACK, 1, (2, 4))
        cv.text(round(x) + 5, ax.y1 - 38 + 18 * row, f"{n} {be:.2f}")

    dashes = {"low": None, "high": (8, 5)}
    for n in NOISE:
        pts = [(ax.X(r), ax.Y(v)) for r, v in zip(fine, curves[n])]
        cv.polyline(pts, BLACK, 2, dashes[n])
    for n, off in (("low", -3), ("high", 3)):
        for r, m, s in zip(RHOS, sims[n]["target_mean"], sims[n]["target_se"]):
            x = round(ax.X(r)) + off
            ya, yb = round(ax.Y(m - s)), round(ax.Y(m + s))
            cv.fill(x, yb, x, ya, BLACK)
            cv.fill(x - 2, ya, x + 2, ya, BLACK)
            cv.fill(x - 2, yb, x + 2, yb, BLACK)
            marker(cv, n, x, round(ax.Y(m)))

    def line_sample(dash):
        return lambda cx, cy: cv.polyline([(cx - 16, cy), (cx + 16, cy)],
                                          BLACK, 2, dash)

    def marker_sample(name):
        return lambda cx, cy: marker(cv, name, cx, cy)

    legend(cv, ax.x0 + 6, ax.y0 + 6, [
        (line_sample(None), "low noise, formula"),
        (marker_sample("low"), "low noise, simulated"),
        (line_sample((8, 5)), "high noise, formula"),
        (marker_sample("high"), "high noise, simulated"),
        (lambda cx, cy: cv.polyline([(cx, cy - 7), (cx, cy + 7)], BLACK, 1,
                                    (2, 2)), "break-even rho (sim.)"),
    ])
    ax.frame()
    ax.ylabel("target effect of kept edits", ax.yticks(yt))
    ax.xticks([i / 5 for i in range(6)], [f"{i / 5:.1f}" for i in range(6)])
    ax.xlabel("rho (source-target correlation)")

    # ---- panel (b): source side, true effect vs measured gain
    names = list(NOISE)
    tv = [sims[n]["src_true"] for n in names]
    mv = [sims[n]["src_measured"] for n in names]
    lo, hi = min([0.0] + tv + mv), max([0.0] + tv + mv)
    hi += 0.4 * (hi - lo)
    ylo, yhi, yt = nice_range(lo, hi)
    bx = Axes(cv, 600, 70, 885, 440, 0.0, float(len(names)), ylo, yhi)
    bx.title(["(B) SOURCE SIDE,", "SAME AT EVERY RHO"])
    base = round(bx.Y(0.0))
    for i, n in enumerate(names):
        c = round(bx.X(i + 0.5))
        for (xa, xb), v, draw in (((c - 48, c - 4), tv[i], hatched),
                                  ((c + 4, c + 48), mv[i], shaded)):
            top = round(bx.Y(v))
            draw(cv, xa, min(top, base), xb, max(top, base))
            lab = f"{v:.1f}"
            cv.text((xa + xb) // 2 - text_w(lab, 1) // 2,
                    min(top, base) - 10, lab, scale=1)
        cv.fill(c, bx.y1 + 1, c, bx.y1 + 5, BLACK)
        for k, line in enumerate((f"{n} noise", f"sd {NOISE[n]}")):
            cv.text(c - text_w(line) // 2, bx.y1 + 9 + 18 * k, line)
    legend(cv, bx.x0 + 6, bx.y0 + 6, [
        (lambda cx, cy: hatched(cv, cx - 12, cy - 6, cx + 12, cy + 6),
         "true effect"),
        (lambda cx, cy: shaded(cv, cx - 12, cy - 6, cx + 12, cy + 6),
         "measured gain"),
    ])
    bx.frame()
    bx.ylabel("sum over kept edits (points)", bx.yticks(yt))

    note = ("Illustrative toy on synthetic data. No claim about any real "
            "harness, benchmark or published result.")
    cv.text((W - text_w(note, 1)) // 2, H - 18, note, scale=1)
    cv.save_png(path)


# ------------------------------------------------------------------ main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)
    a, b, e = draw_normals(rng), draw_normals(rng), draw_normals(rng)
    sims = {name: simulate(sd, a, b, e) for name, sd in NOISE.items()}

    i0 = 0
    i5 = min(range(len(RHOS)), key=lambda j: abs(RHOS[j] - 0.5))
    i1 = len(RHOS) - 1
    lo, hi = sims["low"], sims["high"]
    breakevens = {n: crossing(RHOS, sims[n]["target_mean"]) for n in NOISE}
    be_lo, be_hi = breakevens["low"], breakevens["high"]

    print("Toy illustration on synthetic data. All settings are the toy's own.")
    print(f"Runs {N_RUNS}, edits per run {K}, mean edit effect {MEAN}")
    for name, sd in NOISE.items():
        sim = sims[name]
        _, ct, cm, cb = closed_form(sd, 0.0)
        gap = max(abs(sim["target_mean"][j] - closed_form(sd, r)[0])
                  for j, r in enumerate(RHOS))
        print(f"\n[{name} source noise, sd {sd}]")
        print(f"  mean kept edits per run: {sim['n_kept']:.2f}")
        print("  Source side (same at every rho, kept set does not see the target)")
        print(f"    true source effect of kept edits: {sim['src_true']:.3f}"
              f" (closed form {ct:.3f})")
        print(f"    measured source gain of kept edits: {sim['src_measured']:.3f}"
              f" (closed form {cm:.3f})")
        print("  Target side, true target effect of kept edits, per rho")
        for j in (i0, i5, i1):
            print(f"    rho {RHOS[j]:.1f}: {sim['target_mean'][j]:.3f}")
        be = breakevens[name]
        print(f"  break-even rho, simulated {be if isinstance(be, str) else round(be, 3)}"
              f", closed form {cb:.3f}")
        print(f"  largest gap between simulation and closed form: {gap:.3f}")

    results = {
        "target_rho0_low": round(lo["target_mean"][i0], 3),
        "target_rho05_low": round(lo["target_mean"][i5], 3),
        "target_rho1_low": round(lo["target_mean"][i1], 3),
        "target_rho0_high": round(hi["target_mean"][i0], 3),
        "target_rho1_high": round(hi["target_mean"][i1], 3),
        "src_true_low": round(lo["src_true"], 3),
        "src_measured_low": round(lo["src_measured"], 3),
        "src_true_high": round(hi["src_true"], 3),
        "src_measured_high": round(hi["src_measured"], 3),
        "harmful_frac_rho0_low": round(lo["harmful_frac"][i0], 3),
        "breakeven_rho_low": be_lo if isinstance(be_lo, str) else round(be_lo, 3),
        "breakeven_rho_high": be_hi if isinstance(be_hi, str) else round(be_hi, 3),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_figure(sims, breakevens, os.path.join(OUT_DIR, "figure.png"))
    print("\nWrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
