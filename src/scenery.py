"""Visual-only scenery: the building interior, pit area, bridge and stairs.
Nothing here is named with a digit prefix, so none of it takes part in physics."""
import io
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import kart_props as KART

UP = np.array([0, 1.0, 0])
CEIL = 8.6
U0, U1, V0, V1 = -34.0, 49.0, -41.0, 48.0          # walls, along the building axes
EU = np.array([.669, .743]); EV = np.array([.743, -.669])
rng = np.random.default_rng(11)

def unit(a): return a / np.linalg.norm(a)
def W3(p, h): return np.array([p[0], h, -p[1]])
def uvp(u, v): return EU * u + EV * v

class Scene:
    def __init__(self, ctx):
        xy, z = ctx['xy'], ctx['z']
        cen = (xy.min(0) + xy.max(0)) / 2
        self.P = xy - cen; self.z = z; self.wl = ctx['wl']; self.wr = ctx['wr']; self.T = ctx['T']
        self.DECKT = ctx['DECKT']; self.N = len(xy)
        t = np.roll(self.P, -1, 0) - np.roll(self.P, 1, 0); t /= np.linalg.norm(t, axis=1)[:, None]
        self.tan = t; self.nor = np.c_[-t[:, 1], t[:, 0]]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.deck = float(z.max())
        self.P0 = self.P[0].copy(); self.t0 = t[0].copy(); self.n0 = np.array([t[0][1], -t[0][0]])   # n0 = right of travel = pit side
        self.tex = []; self.mats = []; self.mid = {}; self.groups = {}

    def ss(self, a, o):
        """start-straight frame: a metres past the line, o metres toward the pit side"""
        return self.P0 + self.t0 * a + self.n0 * o

    # ---- road clearance
    def gap(self, p, zlo, zhi, skip=()):
        """smallest horizontal clearance from plan point p to any road surface (+barrier) whose height is within [zlo,zhi]"""
        m = (self.z >= zlo) & (self.z <= zhi)
        if len(skip): m[skip] = False
        if not m.any(): return 99.0
        d = p - self.P[m]; o = (d * self.nor[m]).sum(1); r = np.linalg.norm(d, axis=1)
        w = np.where(o >= 0, self.wl[m], self.wr[m]) + self.T
        return float((r - w).min())

    def hangs_clear(self, a, b, h, top=-.08):
        """True if nothing at height h between plan points a and b sits just above some road"""
        return all(self.gap(a + (b - a) * f, h - 2.2, h + top) > -.02 for f in np.linspace(0, 1, 17))

    # ---- materials
    def mat(self, name, img, amb=.55, dif=.3, emis=.1):
        b = io.BytesIO(); Image.fromarray(np.asarray(img).astype(np.uint8), 'RGB').save(b, 'PNG')
        self.mid[name] = len(self.mats)
        self.tex.append(('s_%s.png' % name, b.getvalue()))
        self.mats.append((name, 's_%s.png' % name, amb, dif, emis))

    def add(self, group, mat, p, uv, facing, tg=(1, 0, 0)):
        V, I = self.groups.setdefault((group, mat), ([[]], [[]]))
        if len(V[-1]) > 60000: V.append([]); I.append([])
        p = [np.asarray(q, float) for q in p]; uv = list(uv)
        n = np.cross(p[1] - p[0], p[2] - p[0]) + np.cross(p[2] - p[0], p[3] - p[0])
        if np.dot(n, facing) < 0: p = p[::-1]; uv = uv[::-1]; n = -n
        if np.linalg.norm(n) < 1e-9: return
        n = unit(n); b = len(V[-1])
        for q, t in zip(p, uv): V[-1].append((tuple(q), tuple(n), t, tuple(tg)))
        I[-1] += [b, b + 1, b + 2, b, b + 2, b + 3]

    def tube(self, group, a, b, w, m0, m1):
        """lit rail: the rainbow runs along its length, m0 and m1 are distances in metres"""
        ax = unit(b - a); side = unit(np.cross(ax, UP)); up = np.cross(side, ax)
        ring = lambda p: [p - side * w / 2 - up * w / 2, p + side * w / 2 - up * w / 2,
                          p + side * w / 2 + up * w / 2, p - side * w / 2 + up * w / 2]
        A, B = ring(a), ring(b); u0, u1 = m0 / RAINBOW_M, m1 / RAINBOW_M; mid = (a + b) / 2
        for k in range(4):
            f = (A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k])
            self.add(group, 'rainbow', f, [(u0, 0), (u0, 1), (u1, 1), (u1, 0)], sum(f) / 4 - mid)
        for f, u in ((A, u0), (B, u1)):
            self.add(group, 'rainbow', f, [(u, 0)] * 4, sum(f) / 4 - mid)

    # ---- solids
    def hexa(self, group, mat, c, bottom=True, tile=2.0):
        """c: 8 world corners, 0-3 the lower ring, 4-7 the upper ring above them"""
        mid = sum(c) / 8
        faces = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        if bottom: faces.append((0, 1, 2, 3))
        for f in faces:
            q = [c[i] for i in f]
            a = np.linalg.norm(q[1] - q[0]) / tile; b = np.linalg.norm(q[3] - q[0]) / tile
            self.add(group, mat, q, [(0, b), (a, b), (a, 0), (0, 0)], sum(q) / 4 - mid)

    def box(self, group, mat, p, d, length, width, h0, h1, **k):
        d = unit(np.asarray(d, float)); e = np.array([-d[1], d[0]])
        ring = [p - d * length / 2 - e * width / 2, p + d * length / 2 - e * width / 2,
                p + d * length / 2 + e * width / 2, p - d * length / 2 + e * width / 2]
        self.hexa(group, mat, [W3(q, h0) for q in ring] + [W3(q, h1) for q in ring], **k)

    def beam(self, group, mat, a, b, w, h=None):
        h = h or w; ax = unit(b - a)
        side = np.cross(ax, UP)
        side = np.array([1.0, 0, 0]) if np.linalg.norm(side) < 1e-6 else unit(side)
        up = np.cross(side, ax)
        ring = lambda p: [p - side * w / 2 - up * h / 2, p + side * w / 2 - up * h / 2,
                          p + side * w / 2 + up * h / 2, p - side * w / 2 + up * h / 2]
        A, B = ring(a), ring(b)
        mid = (a + b) / 2
        for f in [(A[0], A[1], B[1], B[0]), (A[1], A[2], B[2], B[1]), (A[2], A[3], B[3], B[2]),
                  (A[3], A[0], B[0], B[3]), tuple(A), tuple(B)]:
            self.add(group, mat, f, [(0, 0), (1, 0), (1, 1), (0, 1)], sum(f) / 4 - mid)

    def cyl(self, group, mat, base, r, h, n=10, axis=UP, cap=True):
        axis = unit(np.asarray(axis, float))
        a = unit(np.cross(axis, [0.3, 0.1, 0.9] if abs(axis[1]) > .9 else UP)); b = np.cross(axis, a)
        ring = [base + (a * np.cos(t) + b * np.sin(t)) * r for t in np.linspace(0, 2 * np.pi, n + 1)]
        top = base + axis * h
        for i in range(n):
            q = [ring[i], ring[i + 1], ring[i + 1] + axis * h, ring[i] + axis * h]
            self.add(group, mat, q, [(i / n, 1), ((i + 1) / n, 1), ((i + 1) / n, 0), (i / n, 0)],
                     (ring[i] + ring[i + 1]) / 2 - base)
            if cap:
                self.add(group, mat, [top, ring[i] + axis * h, ring[i + 1] + axis * h, top], [(.5, .5)] * 4, axis)

    def floor(self, group, mat, ring, h, tile=4.0):
        self.add(group, mat, [W3(p, h) for p in ring], [(p[0] / tile, p[1] / tile) for p in ring], UP)

    def panel(self, group, mat, p, face, width, h0, h1, tile=None):
        """flat picture on a wall: p = plan point on it, face = plan direction it looks"""
        face = unit(np.asarray(face, float)); f3 = np.array([face[0], 0, -face[1]])
        right = np.cross(-f3, UP); c = W3(p, 0)
        a, b = c - right * width / 2, c + right * width / 2
        ua, va = (1, 1) if tile is None else (width / tile, (h1 - h0) / tile)
        self.add(group, mat, [a + UP * h0, b + UP * h0, b + UP * h1, a + UP * h1],
                 [(0, va), (ua, va), (ua, 0), (0, 0)], f3, tuple(right))

# ------------------------------------------------------------------ textures
RAINBOW_M = 14.0                # metres of rail for one full trip round the colours


def flat(c): return np.full((8, 8, 3), c, float)
def noisy(c, amp, n=64):
    return np.clip(np.array(c, float) + rng.normal(0, amp, (n, n, 1)), 0, 255)
def font(px):
    for name in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'arialbd.ttf'):
        try: return ImageFont.truetype(name, px)
        except OSError: pass
    return ImageFont.load_default(px)

def sign(w, h, bg, lines, border=None, accent=None):
    """plain lettering only; lines = [(text, size as fraction of height, colour, y fraction)]"""
    im = Image.new('RGB', (w, h), bg); d = ImageDraw.Draw(im)
    if accent:
        d.polygon([(0, h * .72), (w, h * .52), (w, h * .66), (0, h * .86)], fill=accent)
    if border: d.rectangle([3, 3, w - 4, h - 4], outline=border, width=max(4, h // 40))
    for text, size, col, y in lines:
        px = int(h * size); f = font(px)
        while d.textlength(text, font=f) > w * .9: px -= 2; f = font(px)
        d.text((w / 2, h * y), text, fill=col, font=f, anchor='mm')
    return np.array(im)

def arcade_glass():
    im = Image.new('RGB', (512, 256), (26, 16, 44)); d = ImageDraw.Draw(im)
    cols = [(235, 40, 160), (40, 200, 240), (250, 190, 30), (120, 230, 60), (170, 70, 250), (240, 70, 40)]
    for i in range(14):
        x = int(10 + i * 36 + rng.integers(-6, 6)); hh = int(rng.integers(80, 150)); c = cols[i % 6]
        d.rectangle([x, 256 - hh, x + 28, 256], fill=(18, 18, 24))
        d.rectangle([x + 3, 256 - hh + 8, x + 25, 256 - hh + 40], fill=c)
        d.rectangle([x + 3, 256 - hh - 10, x + 25, 256 - hh + 2], fill=cols[(i + 2) % 6])
    for _ in range(90):
        x, y = int(rng.integers(0, 512)), int(rng.integers(0, 90)); c = cols[int(rng.integers(0, 6))]
        d.ellipse([x, y, x + 5, y + 5], fill=c)
    for x in range(0, 513, 64): d.rectangle([x - 4, 0, x + 4, 256], fill=(10, 10, 12))
    for y in (0, 84, 250): d.rectangle([0, y, 512, y + 6], fill=(10, 10, 12))
    return np.array(im)

def textures(S):
    wall = np.full((256, 256, 3), 238.0) + rng.normal(0, 1.2, (256, 256, 1))
    for x in range(0, 256, 64): wall[:, x:x + 2] -= 20; wall[:, x + 2:x + 4] += 6
    S.mat('wall', np.clip(wall, 0, 255), .6, .2, .34)
    roof = np.full((64, 64, 3), 222.0)
    for x in range(0, 64, 16): roof[:, x:x + 5] = 196; roof[:, x + 5:x + 7] = 240
    S.mat('roof', roof, .6, .2, .28)
    S.mat('white', flat((232, 233, 234)), .6, .25, .24)
    S.mat('black', noisy((27, 28, 30), 2), .5, .35, .02)
    S.mat('dark', flat((52, 54, 58)), .5, .35, .04)
    S.mat('steel', flat((150, 154, 160)), .6, .3, .16)
    S.mat('blue', noisy((38, 92, 168), 4), .55, .3, .12)
    S.mat('carpet', noisy((62, 62, 68), 5), .55, .3, .08)
    S.mat('paint', flat((236, 236, 232)), .55, .3, .16)
    S.mat('red', flat((200, 32, 36)), .55, .35, .18)
    S.mat('yellow', flat((238, 196, 24)), .55, .35, .18)
    S.mat('grass', noisy((66, 128, 48), 22), .55, .35, .08)
    S.mat('wood', noisy((150, 108, 70), 8), .55, .35, .08)
    S.mat('lamp', flat((255, 255, 250)), .5, .1, 1.5)
    for n, c in (('led_cyan', (40, 225, 255)), ('led_green', (80, 255, 110)), ('led_purple', (185, 80, 255)),
                 ('led_white', (235, 245, 255))):
        S.mat(n, flat(c), .4, .1, 1.1)
    hue = np.tile(np.arange(512) * 180 // 512, (8, 1)).astype(np.uint8)
    tube = np.dstack([hue, np.full_like(hue, 235), np.full_like(hue, 255)])
    S.mat('rainbow', cv2.cvtColor(tube, cv2.COLOR_HSV2RGB), .4, .1, .9)
    S.mat('arcade', arcade_glass(), .5, .2, .55)
    navy, ink, wht = (20, 34, 74), (16, 16, 20), (245, 245, 245)
    S.mat('parties', sign(512, 512, (196, 34, 44), [('BIRTHDAY', .13, wht, .26), ('PARTIES', .2, wht, .45),
                                                    ('BOOK AT THE DESK', .07, wht, .64)], border=wht), emis=.22)
    S.mat('corporate', sign(512, 512, navy, [('CORPORATE', .15, wht, .34), ('EVENTS', .2, wht, .55),
                                             ('TEAM BUILDING', .07, (255, 196, 40), .72)], border=wht), emis=.22)
    S.mat('gear', sign(768, 256, ink, [('RACE GEAR', .42, wht, .38)], accent=(200, 30, 36)), emis=.2)
    S.mat('league', sign(768, 256, ink, [('LEAGUE RACING', .34, wht, .38)], accent=(40, 110, 220)), emis=.2)
    S.mat('talent', sign(768, 192, (232, 232, 226), [("DON'T DRINK AND DRIVE", .36, ink, .5)],
                         border=(200, 30, 36)), emis=.2)
    S.mat('headline', sign(1024, 256, navy, [('RAINBOW RAIL RACEWAY', .36, wht, .42)], accent=(200, 30, 36)), emis=.22)
    S.mat('series', sign(512, 384, ink, [('RR', .3, (255, 196, 40), .24), ('MONTHLY RACE', .13, wht, .52),
                                         ('SERIES', .13, wht, .7)], border=wht), emis=.2)
    rules = Image.fromarray(sign(512, 384, (240, 240, 236), [('FLAGS AND RULES', .1, ink, .1)], border=ink))
    d = ImageDraw.Draw(rules)
    for k, (c, t) in enumerate((((30, 160, 60), 'RACE'), ((240, 200, 20), 'SLOW DOWN'), ((40, 90, 210), 'LET PASS'),
                                ((210, 30, 36), 'STOP'), ((20, 20, 20), 'SEE MARSHAL'))):
        y = 78 + k * 58; d.rectangle([40, y, 130, y + 42], fill=c); d.text((150, y + 21), t, fill=ink, font=font(28), anchor='lm')
    S.mat('rules', np.array(rules), emis=.2)
    S.mat('exit', sign(256, 96, (190, 20, 24), [('EXIT', .7, wht, .52)]), emis=.7)
    scr = sign(256, 160, (10, 16, 34), [('LAP TIMES', .17, (120, 220, 255), .14), ('1   21.84', .14, wht, .38),
                                        ('2   22.10', .14, wht, .56), ('3   22.47', .14, wht, .74)])
    S.mat('screen', scr, emis=.6)
    door = np.full((256, 256, 3), 214.0)
    for y in range(0, 256, 32): door[y:y + 3] = 150; door[y + 3:y + 6] = 236
    S.mat('rollup', door, .55, .3, .14)
    blk = Image.new('RGB', (128, 256), (24, 24, 26)); d = ImageDraw.Draw(blk)
    d.rectangle([4, 4, 123, 255], outline=(80, 80, 84), width=3); d.rectangle([16, 128, 112, 138], fill=(150, 150, 156))
    S.mat('door', np.array(blk), emis=.05)
    for k in range(1, 19):
        S.mat('spot%d' % k, sign(64, 64, (30, 86, 170), [(str(k), .66, wht, .52)], border=wht), emis=.14)

# ------------------------------------------------------------------ the building shell
def shell(S):
    c = [uvp(U0, V0), uvp(U1, V0), uvp(U1, V1), uvp(U0, V1)]
    walls = [(c[0], c[1], EV), (c[1], c[2], -EU), (c[2], c[3], -EV), (c[3], c[0], EU)]
    for a, b, inward in walls:
        ln = np.linalg.norm(b - a); d = (b - a) / ln; n = int(ln / 4) + 1
        for k in range(n):
            p = a + d * ln * (k + .5) / n
            S.panel('WALLS', 'wall', p, inward, ln / n + .002, -0.02, CEIL, tile=4.0)
        m = int(round(ln / 9))
        for j in range(1, m):                                     # white wall columns
            p = a + d * ln * j / m + inward * .16
            S.box('STEEL', 'white', p, d, .3, .3, 0, CEIL)
        S.beam('STEEL', 'white', W3(a + inward * .08, 6.3), W3(b + inward * .08, 6.3), .1, .22)
    # corrugated roof deck, black ceiling over the lobby end
    for a in np.arange(U0, U1, 7.0):
        for b in np.arange(V0, V1, 8.0):
            a2, b2 = min(a + 7.0, U1), min(b + 8.0, V1)
            m = 'black' if a >= 29 and b < 6 else 'roof'
            ring = [uvp(a, b), uvp(a2, b), uvp(a2, b2), uvp(a, b2)]
            S.add('CEILING', m, [W3(p, CEIL) for p in ring], [(p[0] / 2, p[1] / 2) for p in ring], -UP)
    # open-web steel joists
    for u in np.arange(U0 + 3.5, U1 - 1, 5.5):
        m = 'white' if u < 33 else 'dark'
        for h in (CEIL - .08, CEIL - .75):
            S.beam('JOISTS', m, W3(uvp(u, V0), h), W3(uvp(u, V1), h), .1, .1)
        vs = np.arange(V0, V1 + .01, 1.1)
        for k in range(len(vs) - 1):
            h0, h1 = (CEIL - .75, CEIL - .08) if k % 2 == 0 else (CEIL - .08, CEIL - .75)
            a, b = W3(uvp(u, vs[k]), h0), W3(uvp(u, vs[k + 1]), h1)
            S.beam('JOISTS', m, a, b, .05)
    # round high-bay lamps and a few hanging heater / air units
    for u in np.arange(U0 + 6.2, U1 - 3, 8.2):
        for v in np.arange(V0 + 5, V1 - 3, 8.0):
            c0 = W3(uvp(u, v), CEIL - 1.0)
            S.cyl('LAMPS', 'lamp', c0, .42, .06, 12)
            S.add('LAMPS', 'lamp', [c0 + [-.3, 0, -.3], c0 + [.3, 0, -.3], c0 + [.3, 0, .3], c0 + [-.3, 0, .3]], [(.5, .5)] * 4, -UP)
            S.cyl('LAMPS', 'steel', c0 + UP * .06, .2, .22, 8)
            S.beam('LAMPS', 'steel', c0 + UP * .28, c0 + UP * 1.0, .03)
    for u, v in ((-24, -18), (-20, 22), (4, -30), (8, 14), (24, -16), (20, 36)):
        p = uvp(u, v)
        S.box('STEEL', 'white', p, EU, 1.5, 1.5, CEIL - 2.0, CEIL - 1.3)
        S.box('STEEL', 'steel', p, EU, 1.0, 1.0, CEIL - 2.08, CEIL - 2.0)
        S.beam('STEEL', 'white', W3(p, CEIL - 1.3), W3(p, CEIL), .45)

# ------------------------------------------------------------------ floor paint and lit rails
def paint(S):
    for a in np.arange(U0, U1, 7.0):
        for b in np.arange(V0, V1, 8.0):
            a2, b2 = min(a + 7.0, U1), min(b + 8.0, V1)
            ring = [uvp(a, b), uvp(a2, b), uvp(a2, b2), uvp(a, b2)]
            S.floor('PAINT', 'blue', ring, -0.012)
    # white line just outside the barriers on the ground floor
    for side, w in ((1, S.wl), (-1, S.wr)):
        for i in range(0, S.N, 3):
            j = (i + 3) % S.N
            if max(S.z[i], S.z[j]) > .05: continue
            q = lambda k, o: S.P[k] + side * S.nor[k] * (w[k] + S.T + o)
            S.floor('PAINT', 'paint', [q(i, .55), q(j, .55), q(j, .67), q(i, .67)], -0.008)

def led_rails(S, keep_clear):
    cols = ['led_cyan', 'led_green', 'led_purple', 'led_white']
    step = 8                                                      # about 2 m
    for side, w in ((1, S.wl), (-1, S.wr)):
        prev = None
        for k, i in enumerate(range(0, S.N, step)):
            p = S.P[i] + side * S.nor[i] * (w[i] + S.T + .28)
            ok = S.z[i] < .06 and S.gap(p, -1, 2.2) > .2 and not keep_clear(p)
            if ok:
                base = W3(p, 0)
                S.beam('RAILS', 'black', base, base + UP * .9, .07)
                if prev is not None and np.linalg.norm(p - prev) < 3.2 and S.gap((p + prev) / 2, -1, 2.2) > .15:
                    S.tube('LEDS', W3(prev, .93), W3(p, .93), .065, S.s[i - step], S.s[i])
                prev = p
            else:
                prev = None

# ------------------------------------------------------------------ the raised deck: rails, posts, braces
def deck_structure(S, openings):
    for side, w in ((1, S.wl), (-1, S.wr)):
        prev = None
        for i in range(0, S.N, 6):                                # about 1.5 m
            z = S.z[i]
            p = S.P[i] + side * S.nor[i] * (w[i] + S.T + .07)
            ok = z > .35 and S.gap(p, z - 1.2, z + 1.2) > .02 and not any(np.linalg.norm(p - q) < r and z > S.deck - .4 for q, r in openings)
            if not ok: prev = None; continue
            S.beam('DECKRAIL', 'black', W3(p, z - .12), W3(p, z + 1.12), .07)
            if prev is not None:
                pp, pz = prev
                if np.linalg.norm(p - pp) < 2.6:
                    for hh in (.74, .96):
                        S.beam('DECKRAIL', 'red', W3(pp, pz + hh), W3(p, z + hh), .04, .06)
                    S.tube('DECKLED', W3(pp, pz + 1.15), W3(p, z + 1.15), .075, S.s[i - 6], S.s[i])
            prev = (p, z)
    # black steel girder face hung just outside the deck edge
    for side, w in ((1, S.wl), (-1, S.wr)):
        for i in range(0, S.N, 4):
            j = (i + 4) % S.N
            if min(S.z[i], S.z[j]) < .6: continue
            q = lambda k: S.P[k] + side * S.nor[k] * (w[k] + S.T + .012)
            mp = (q(i) + q(j)) / 2
            if S.gap(mp, S.z[i] - 1.2, S.z[i] + 1.2) < -.02: continue
            if not S.hangs_clear(q(i), q(j), S.z[i] - .42): continue
            lo = lambda k: max(S.z[k] - .42, 0.0)
            out = side * np.array([S.nor[i][0], 0, -S.nor[i][1]])
            S.add('DECKSTEEL', 'black', [W3(q(i), lo(i)), W3(q(j), lo(j)), W3(q(j), S.z[j] - .02), W3(q(i), S.z[i] - .02)],
                  [(0, 1), (1, 1), (1, 0), (0, 0)], out)
    # joists under the deck
    for i in range(0, S.N, 9):
        z = S.z[i]
        if z < 2.8: continue
        a = S.P[i] - S.nor[i] * (S.wr[i] + S.T); b = S.P[i] + S.nor[i] * (S.wl[i] + S.T)
        if S.hangs_clear(a, b, z - S.DECKT - .16, top=.14):
            S.beam('DECKSTEEL', 'black', W3(a, z - S.DECKT - .08), W3(b, z - S.DECKT - .08), .09, .16)
    # columns with Y braces and padded feet, kept off the track below
    placed = []
    for side, w in ((1, S.wl), (-1, S.wr)):
        last = -99
        for i in range(0, S.N, 2):
            z = S.z[i]
            if z < 1.7 or S.s[i] - last < 5.5: continue
            p = S.P[i] + side * S.nor[i] * (w[i] + S.T - .16)
            if S.gap(p, -1, z - 1.3) < .3: continue
            if any(np.linalg.norm(p - q) < 3.0 for q in placed): continue
            last = S.s[i]; placed.append(p)
            top = z - S.DECKT
            S.beam('DECKSTEEL', 'black', W3(p, 0), W3(p, top), .2)
            S.cyl('DECKSTEEL', 'dark', W3(p, 0), .24, min(1.05, top - .1), 10)
            d = S.tan[i]
            for k in (-1, 1):
                if top > 2.0 and S.hangs_clear(p, p + d * k * .85, top - 1.0):
                    S.beam('DECKSTEEL', 'black', W3(p, top - 1.0), W3(p + d * k * .85, top - .06), .1)
    return placed

# ------------------------------------------------------------------ stairs and footbridge
def rail_run(S, group, a, b, h=1.05, step=1.2):
    ln = np.linalg.norm(b - a); n = max(1, int(round(ln / step)))
    for k in range(n + 1):
        p = a + (b - a) * k / n
        S.beam(group, 'black', p, p + UP * h, .06)
    for hh in (h * .68, h * .9):
        S.beam(group, 'red', a + UP * hh, b + UP * hh, .04, .06)
    S.beam(group, 'black', a + UP * h, b + UP * h, .06)

def stairs(S, bottom, top, rise, width, group='STAIRS'):
    d = unit(top - bottom); e = np.array([-d[1], d[0]]); run = np.linalg.norm(top - bottom)
    n = int(round(rise / .19))
    for k in range(n):
        p = bottom + d * run * (k + .5) / n; h = rise * (k + 1) / n
        S.box(group, 'dark', p, d, run / n + .03, width, h - .05, h)
    for side in (-1, 1):
        off = e * side * width / 2
        S.beam(group, 'black', W3(bottom + off, .1), W3(top + off, rise - .08), .08, .3)
        rail_run(S, group, W3(bottom + off, .18), W3(top + off, rise), 1.0, 1.4)

def bridge(S):
    deck = S.deck; along = 5.5; half = .85
    # find where the upper deck's outer edge crosses the bridge line
    o = 0.0
    while o > -15 and S.gap(S.ss(along, o), deck - .4, deck + .1) > .0: o -= .05
    inner, outer = o, 5.3
    mid = S.ss(along, (inner + outer) / 2); d = S.n0
    S.box('BRIDGE', 'dark', mid, d, outer - inner, 2 * half, deck - .08, deck)
    for k in (-1, 1):
        a = S.ss(along + k * half, inner); b = S.ss(along + k * half, outer)
        S.beam('BRIDGE', 'black', W3(a, deck - .28), W3(b, deck - .28), .14, .42)
    rail_run(S, 'BRIDGE', W3(S.ss(along + half, inner), deck), W3(S.ss(along + half, outer), deck))
    rail_run(S, 'BRIDGE', W3(S.ss(along - half, inner), deck), W3(S.ss(along - half, 3.85), deck))
    rail_run(S, 'BRIDGE', W3(S.ss(along - half, outer), deck), W3(S.ss(along + half, outer), deck))
    for a in (along - half + .08, along + half - .08):
        S.beam('BRIDGE', 'black', W3(S.ss(a, 5.15), 0), W3(S.ss(a, 5.15), deck - .08), .18)
    stairs(S, S.ss(along - half - 8.6, 4.55), S.ss(along - half, 4.55), deck, 1.15)
    # pair of timing screens hung under the deck by the bridge
    for k in (0, 1):
        p = S.ss(along + 1.35 + k * 1.3, 4.5)
        S.box('BRIDGE', 'black', p, S.t0, 1.15, .1, 2.45, 3.2)
        for f in (1, -1):
            S.panel('BRIDGE', 'screen', p - S.t0 * 0 + S.n0 * .055 * f, S.n0 * f, 1.05, 2.5, 3.15)
        S.beam('BRIDGE', 'black', W3(p, 3.2), W3(p, deck - .3), .05)
    return [(S.ss(along, inner), half + .25)], inner

def infield_stairs(S):
    deck = S.deck
    bottom = np.array([-25.6, 8.0]); aim = np.array([-22.0, 15.6])
    d = unit(aim - bottom); top = aim.copy()
    # stop the flight where it meets the deck edge
    p = bottom.copy()
    while S.gap(p, deck - .4, deck + .1) > .0 and np.linalg.norm(p - bottom) < 14: p = p + d * .05
    top = p
    start = top - d * 8.4
    k = 0
    while S.gap(start, -1, 1.0) < .9 and k < 40: start = start + d * .1; k += 1
    stairs(S, start, top, deck, 1.1)
    return [(top, .85)], start, top

# ------------------------------------------------------------------ pit area beside the grid
def parked_kart(S, p, heading, spin=0.0):
    f = np.array([heading[0], 0, -heading[1]]); f = f / np.linalg.norm(f); x = np.cross(UP, f)
    R = np.stack([x, UP, f], 1); origin = W3(p, 0.0)
    def put(part, offset=np.zeros(3), axes=np.eye(3)):
        for name, (V, I) in part.m.items():
            key = ('KARTS', 'k_' + name)
            Vs, Is = S.groups.setdefault(key, ([[]], [[]]))
            if len(Vs[-1]) + len(V) > 60000: Vs.append([]); Is.append([])
            b = len(Vs[-1])
            for pos, nrm, uv, tg in V:
                q = R @ (axes.T @ np.array(pos) + offset) + origin
                Vs[-1].append((tuple(q), tuple(R @ (axes.T @ np.array(nrm))), uv, tuple(R @ (axes.T @ np.array(tg)))))
            Is[-1] += [b + i for i in I]
    put(KART.body())
    put(KART.steering_wheel(), np.array(KART.STEER_POS), np.array(KART.STEER_AXES))
    for tag, (wx, wy, wz, r, w, side) in KART.WHEELS.items():
        put(KART.wheel(r, w, side), np.array([wx, wy, wz]))

def pit(S):
    t, n = S.t0, S.n0
    for name in KART.MATERIALS:
        img, amb, dif = KART.MATERIALS[name][:3]
        extra = KART.MATERIALS[name][3:]
        S.mat('k_' + name, img, amb, dif, *extra[-1:])
    # barrier between the walkway and the pit lane
    a0, a1 = -12.0, 13.0
    for a in np.arange(a0, 17.0, 2.5):
        S.box('PIT', 'paint', S.ss(a + 1.25, 5.65), t, 2.46, .24, 0, .5)
    for a in list(np.arange(8.6, 17.5, 1.7)) + list(np.arange(-11.5, -5.0, 1.7)):
        S.cyl('PIT', 'black', W3(S.ss(a, 4.5), 0), .035, .75, 8)
    # dark pit lane with painted bays
    S.floor('PITFLOOR', 'carpet', [S.ss(a0 - 1.5, 6.95), S.ss(a1 + .8, 6.95), S.ss(a1 + .8, 13.0), S.ss(a0 - 1.5, 13.0)], -0.006)
    for o in (7.0, 12.9):
        S.floor('PITFLOOR', 'paint', [S.ss(a0 - 1.5, o), S.ss(a1 + .8, o), S.ss(a1 + .8, o + .1), S.ss(a0 - 1.5, o + .1)], -0.004)
    spot = 0
    slots = np.arange(-9.6, 11.0, 2.55)
    for o in (8.25, 11.45):
        for a in slots:
            spot += 1
            for k in range(6):                                     # blue / white blocks beside each bay
                S.floor('PITFLOOR', 'paint' if k % 2 else 'blue',
                        [S.ss(a - 1.05 + k * .35, o - .78), S.ss(a - .7 + k * .35, o - .78),
                         S.ss(a - .7 + k * .35, o - .66), S.ss(a - 1.05 + k * .35, o - .66)], -0.003)
            q = S.ss(a + 1.22, o)
            ring = [q - n * .28 - t * .28, q - n * .28 + t * .28, q + n * .28 + t * .28, q + n * .28 - t * .28]
            right = t; up = -n                                     # number readable from the track side
            corners = [q - right * .28 - up * .28, q + right * .28 - up * .28, q + right * .28 + up * .28, q - right * .28 + up * .28]
            S.add('PITFLOOR', 'spot%d' % spot, [W3(c, -0.002) for c in corners], [(0, 1), (1, 1), (1, 0), (0, 0)], UP)
            if spot not in (7, 16):                                # a couple of empty bays
                parked_kart(S, S.ss(a, o), t)
    # raised guide rails each side of a row, chargers with cables, yellow posts
    for o in (7.45, 9.05, 10.65, 12.25):
        S.beam('PIT', 'black', W3(S.ss(a0 + 1.2, o), .07), W3(S.ss(a1 - .6, o), .07), .12, .1)
    for a in slots:
        c = S.ss(a - .55, 9.85)
        S.box('PIT', 'dark', c, t, .34, .34, 0, .06)
        S.beam('PIT', 'steel', W3(c, .05), W3(c, .72), .09)
        S.box('PIT', 'steel', c, t, .46, .26, .72, 1.2)
        for f in (1, -1):
            S.panel('PIT', 'screen', c + n * .135 * f, n * f, .3, .86, 1.1)
            tip = S.ss(a - .72, 9.85 - f * 1.38)
            S.beam('PIT', 'black', W3(c, .8), W3((c + tip) / 2, .06), .035)
            S.beam('PIT', 'black', W3((c + tip) / 2, .06), W3(tip, .34), .035)
    for a in (a0 - .6, a1 + .3):
        for o in (7.2, 9.85, 12.6):
            S.cyl('PIT', 'yellow', W3(S.ss(a, o), 0), .08, 1.0, 8)
    # marshals' stand by the bridge, with the flags
    post = S.ss(7.0, 3.85)
    S.box('PIT', 'white', post, t, .34, .34, 0, CEIL)
    stand = S.ss(6.6, 4.5)
    S.box('PIT', 'black', stand, t, .5, .35, 0, 1.0); S.box('PIT', 'steel', stand, t, .6, .45, 1.0, 1.06)
    for k, m in enumerate(('red', 'led_green', 'yellow', 'blue')):
        a = W3(S.ss(6.4 + k * .12, 4.45), 1.06); b = a + UP * .75
        S.beam('PIT', 'steel', a, b, .025)
        e = np.array([t[0], 0, -t[1]]) * .34
        for face in (1, -1):
            S.add('PIT', m, [b - UP * .3, b - UP * .3 + e, b + e * .9, b], [(0, 1), (1, 1), (1, 0), (0, 0)], np.array([n[0], 0, -n[1]]) * face)

# ------------------------------------------------------------------ walls: arcade, doors, banners, lobby
def arcade(S):
    face = EV; v = -37.3
    ua, ub = 4.0, 33.0
    S.box('WALLS', 'white', uvp((ua + ub) / 2, (V0 + v) / 2), EU, ub - ua, v - V0, 0, CEIL)
    at = lambda u, off=.04: uvp(u, v + off)
    for u in (14.0, 21.0):                                         # glass doors into the arcade, posters above
        S.panel('SIGNS', 'arcade', at(u), face, 2.2, 0.0, 3.0)
        for du in (-1.15, 0, 1.15):
            S.box('SIGNS', 'black', at(u + du, .07), EU, .09, .08, 0, 3.05)
        for h in (1.55, 3.0):
            S.box('SIGNS', 'black', at(u, .07), EU, 2.39, .1, h, h + .1)
        S.panel('SIGNS', 'exit', at(u, .12), face, .6, 3.3, 3.52)
    S.panel('SIGNS', 'parties', at(14.0, .05), face, 5.0, 4.1, 7.5)
    S.panel('SIGNS', 'corporate', at(21.0, .05), face, 5.0, 4.1, 7.5)
    S.panel('SIGNS', 'league', at(10.6), face, 3.1, .45, 1.6)
    S.panel('SIGNS', 'gear', at(24.9), face, 3.1, .45, 1.6)

def end_walls(S):
    # south-west end, seen at the far end of the start straight
    f = EU; at = lambda v: uvp(U0 + .36, v)
    S.panel('SIGNS', 'headline', at(30.0), f, 5.6, 3.1, 7.0)
    S.panel('SIGNS', 'gear', at(30.0), f, 5.6, 1.0, 2.6)
    S.panel('SIGNS', 'league', at(16.0), f, 4.6, 3.9, 5.3)
    S.panel('SIGNS', 'gear', at(16.0), f, 5.0, 1.5, 2.9)
    S.panel('SIGNS', 'series', at(-14.0), f, 3.6, 2.4, 5.1)
    # south-east wall behind the pit
    f = -EV; at = lambda u, off=.06: uvp(u, V1 - off)
    S.panel('SIGNS', 'rollup', at(40.0, .36), f, 4.4, 0.0, 5.4)
    for du in (-2.3, 2.3): S.box('SIGNS', 'steel', at(40.0 + du, .36), EU, .2, .14, 0, 5.5)
    S.box('SIGNS', 'steel', at(40.0, .36), EU, 4.8, .14, 5.4, 5.65)
    S.panel('SIGNS', 'series', at(32.6, .36), f, 4.8, 2.0, 6.5)
    S.panel('SIGNS', 'series', at(-6.0, .36), f, 3.2, 2.2, 4.6)
    for u in (22.6, 45.8, -16.0):
        S.panel('SIGNS', 'door', at(u, .36), f, 1.2, 0.0, 2.7)
        S.panel('SIGNS', 'exit', at(u, .37), f, .7, 2.9, 3.17)
    S.box('SIGNS', 'dark', at(25.0, .2), EU, .9, .35, 5.3, 6.1)

def table(S, p):
    S.cyl('LOBBY', 'steel', W3(p, 0), .06, .72, 8); S.cyl('LOBBY', 'black', W3(p, 0), .28, .03, 12)
    S.cyl('LOBBY', 'wood', W3(p, .72), .46, .05, 14)
    for k in range(4):
        a = k * np.pi / 2 + .4; d = np.array([np.cos(a), np.sin(a)]); c = p + d * .78
        S.box('LOBBY', 'black', c, d, .42, .42, .42, .48)
        S.box('LOBBY', 'black', c + d * .2, d, .05, .42, .48, .95)
        for e in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = c + d * .17 * e[0] + np.array([-d[1], d[0]]) * .17 * e[1]
            S.beam('LOBBY', 'steel', W3(q, 0), W3(q, .43), .03)

def lobby(S):
    line = [(30.4, -30.0), (30.4, 4.0), (33.0, 8.4), (36.6, 12.5), (36.6, 29.0)]
    pts = [uvp(*q) for q in line]
    S.floor('PAINT', 'carpet', [uvp(30.4, V0), uvp(U1, V0), uvp(U1, 4.0), uvp(30.4, 4.0)], -0.007)
    S.floor('PAINT', 'carpet', [uvp(30.4, 4.0), uvp(U1, 4.0), uvp(U1, 29.0), uvp(36.6, 12.5)], -0.0065)
    S.floor('PAINT', 'carpet', [uvp(30.4, 4.0), uvp(36.6, 12.5), uvp(36.6, 29.0), uvp(36.6, 29.0)], -0.0065)
    for a, b in zip(pts[:-1], pts[1:]):                            # half wall, hedge on top, handrail
        d = unit(b - a); ln = np.linalg.norm(b - a); n = int(ln / 2.4) + 1
        for k in range(n):
            p = a + d * ln * (k + .5) / n
            if S.gap(p, -1, 2.2) < .45: continue
            S.box('LOBBY', 'dark', p, d, ln / n + .02, .34, 0, .78)
            S.box('LOBBY', 'grass', p, d, ln / n + .02, .44, .78, 1.02, tile=.6)
            out = np.array([-d[1], d[0]]); out = out if out @ EU > 0 else -out
            post = a + d * ln * k / n - out * .34
            S.beam('LOBBY', 'steel', W3(post, 0), W3(post, .9), .05)
            S.beam('LOBBY', 'steel', W3(post, .9), W3(post + d * ln / n, .9), .07)
    for u in (34.2, 38.4):
        for v in (-27, -22, -17, -12, -7, -2, 3):
            table(S, uvp(u + rng.uniform(-.3, .3), v + rng.uniform(-.4, .4)))
    for u in (40.0, 44.0):
        for v in (15.0, 20.0, 25.0, 30.0): table(S, uvp(u, v))
    col = uvp(33.0, 9.2)
    k = 0
    while S.gap(col, -1, 2.2) < .5 and k < 40: col = col + EU * .1; k += 1
    S.box('LOBBY', 'white', col, EU, .5, .5, 0, CEIL)
    S.box('LOBBY', 'black', col - EV * .3, EU, 2.0, .08, 3.15, 4.35)
    S.panel('LOBBY', 'screen', col - EV * .345, -EV, 1.9, 3.2, 4.3)
    at = lambda v: uvp(U1 - .36, v)
    S.panel('SIGNS', 'rules', at(40.0), -EU, 4.2, 2.2, 4.8)
    S.panel('SIGNS', 'corporate', at(-18.0), -EU, 2.6, 1.6, 4.2)
    S.panel('SIGNS', 'parties', at(6.0), -EU, 2.6, 1.6, 4.2)
    S.panel('SIGNS', 'door', at(-28.0), -EU, 1.1, 0, 2.25)
    S.panel('SIGNS', 'exit', at(-28.0), -EU, .7, 2.45, 2.72)
    ex = uvp(U1 - .5, -2.0)
    S.cyl('LOBBY', 'red', W3(ex, .9), .09, .48, 10); S.cyl('LOBBY', 'black', W3(ex, 1.38), .04, .1, 8)

def build(ctx):
    S = Scene(ctx)
    textures(S)
    shell(S); paint(S)
    open_b, inner = bridge(S)
    open_i, sb, st = infield_stairs(S)
    pit(S); arcade(S); end_walls(S); lobby(S)
    def keep_clear(p):                       # no lit rail where the stairs or pit gate are
        a = (p - S.P0) @ S.t0; o = (p - S.P0) @ S.n0
        near_st = np.linalg.norm(p - sb) < 1.6
        return near_st or (-16 < a < 26 and 2 < o < 13.5)
    led_rails(S, keep_clear)
    cols = deck_structure(S, open_b + open_i)
    S.info = dict(bridge_inner=inner, stairs=(sb, st), columns=len(cols))
    return S
