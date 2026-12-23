"""Simple 3D model of the kart. Coordinates: x = left, y = up, z = forward; ground at y = 0."""
import io
import numpy as np
from PIL import Image, ImageDraw
# wheel track, radius and width, and axle positions (metres)
TF = 1.02
TR = 1.12
RF = 0.128
RR = 0.14
WF = 0.115
WR = 0.17
ZF = 0.6148000000000001
ZR = -0.4452

V3 = lambda *a: np.array(a, float)


def unit(v):
    return v / (np.linalg.norm(v) or 1.0)


class Part:
    """triangles grouped by material name"""
    def __init__(self):
        self.m = {}

    def tri(self, mat, p, n, uv):
        V, I = self.m.setdefault(mat, ([], []))
        b = len(V)
        for q, nn, t in zip(p, n, uv):
            V.append((tuple(q), tuple(nn), tuple(t), (1.0, 0.0, 0.0)))
        I += [b, b + 1, b + 2]

    def face(self, mat, pts, out, uv=None):
        """flat polygon (convex, ring order); 'out' is roughly where it faces"""
        pts = [np.asarray(p, float) for p in pts]
        uv = uv or [(0.5, 0.5)] * len(pts)
        n = sum(np.cross(pts[i] - pts[0], pts[i + 1] - pts[0]) for i in range(1, len(pts) - 1))
        if np.linalg.norm(n) < 1e-9:
            return
        if np.dot(n, out) < 0:
            pts, uv, n = pts[::-1], uv[::-1], -n
        n = unit(n)
        for i in range(1, len(pts) - 1):
            self.tri(mat, (pts[0], pts[i], pts[i + 1]), (n, n, n), (uv[0], uv[i], uv[i + 1]))

    def loft(self, mat, rings, caps=True):
        """join cross sections that have the same number of points"""
        rings = [[np.asarray(p, float) for p in r] for r in rings]
        k = len(rings[0])
        for a, b in zip(rings, rings[1:]):
            mid = (np.mean(a, 0) + np.mean(b, 0)) / 2
            for i in range(k):
                j = (i + 1) % k
                q = [a[i], a[j], b[j], b[i]]
                self.face(mat, q, np.mean(q, 0) - mid)
        if caps:
            for r, other in ((rings[0], rings[1]), (rings[-1], rings[-2])):
                self.face(mat, r, np.mean(r, 0) - np.mean(other, 0))

    def box(self, mat, c, size, ax=(1, 0, 0), ay=(0, 1, 0)):
        c, ax, ay = V3(*c), unit(V3(*ax)), unit(V3(*ay))
        az = np.cross(ax, ay)
        hx, hy, hz = np.array(size) / 2
        ring = lambda s: [c + az * s * hz + ax * u * hx + ay * v * hy for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.loft(mat, [ring(-1), ring(1)])

    def tube(self, mat, path, r, sides=8, closed=False):
        P = [np.asarray(p, float) for p in path]
        n = len(P)
        rings = []
        prev = None
        for i in range(n):
            a = P[(i - 1) % n] if closed or i > 0 else P[i]
            b = P[(i + 1) % n] if closed or i < n - 1 else P[i]
            t = unit(b - a)
            ref = prev if prev is not None else (V3(0, 1, 0) if abs(t[1]) < 0.9 else V3(1, 0, 0))
            u = unit(ref - t * np.dot(ref, t))
            w = np.cross(t, u)
            prev = u
            rings.append([P[i] + (u * np.cos(q) + w * np.sin(q)) * r for q in np.linspace(0, 2 * np.pi, sides, endpoint=False)])
        if closed:
            rings.append(rings[0])
        self.loft(mat, rings, caps=not closed)

    def disc_x(self, mat, x0, x1, r, sides=24, c=(0, 0, 0)):
        """cylinder along the x axis"""
        ring = lambda x, rr: [V3(c[0] + x, c[1] + rr * np.cos(q), c[2] + rr * np.sin(q)) for q in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
        self.loft(mat, [ring(x0, r), ring(x1, r)])


# ---------------------------------------------------------------- textures and materials
def png(img):
    b = io.BytesIO()
    img.save(b, 'PNG')
    return b.getvalue()


def flat(rgb):
    return Image.new('RGB', (8, 8), rgb)


def decal_number():
    im = Image.new('RGB', (256, 256), (236, 236, 232))
    d = ImageDraw.Draw(im)
    d.polygon([(118, 30), (160, 30), (150, 200), (178, 200), (176, 228), (78, 228), (80, 200), (108, 200), (115, 88), (76, 104), (78, 70)], fill=(14, 14, 16))
    return im


def decal_stripes():
    im = Image.new('RGB', (256, 64), (236, 236, 232))
    d = ImageDraw.Draw(im)
    d.rectangle([70, 0, 106, 63], fill=(206, 32, 40))
    d.rectangle([150, 0, 186, 63], fill=(0, 140, 70))
    return im


def decal_screen():
    im = Image.new('RGB', (128, 128), (12, 14, 20))
    d = ImageDraw.Draw(im)
    d.arc([10, 10, 118, 118], 150, 390, fill=(230, 235, 240), width=10)
    d.arc([10, 10, 118, 118], 40, 140, fill=(240, 190, 30), width=10)
    d.polygon([(46, 34), (66, 34), (86, 52), (86, 76), (66, 94), (46, 94)], fill=(130, 230, 60))
    d.polygon([(58, 48), (66, 48), (74, 57), (74, 71), (66, 80), (58, 80)], fill=(12, 14, 20))
    return im


# name: (image, ambient, diffuse, emissive)
MATERIALS = {
    'white': (flat((232, 232, 228)), .45, .45, .04),
    'black': (flat((24, 24, 27)), .5, .4, .02),
    'gloss': (flat((40, 41, 46)), .5, .45, .02),
    'tyre': (flat((28, 28, 29)), .45, .35, 0),
    'rim': (flat((96, 98, 104)), .5, .5, .02),
    'red': (flat((196, 26, 34)), .5, .45, .08),
    'green': (flat((0, 146, 76)), .5, .45, .08),
    'steel': (flat((150, 154, 160)), .5, .5, .02),
    'seat': (flat((48, 49, 54)), .5, .45, .02),
    'lamp': (flat((255, 255, 250)), .5, .2, 1.3),
    'tail': (flat((255, 40, 30)), .4, .3, .9),
    'num': (decal_number(), .45, .45, .04),
    'stripes': (decal_stripes(), .45, .45, .04),
    'screen': (decal_screen(), .3, .2, .9),
}


def quad_decal(p, mat, c, right, up, w, h):
    """textured rectangle; right/up are the directions of the picture as the viewer sees it"""
    c, right, up = V3(*c), unit(V3(*right)), unit(V3(*up))
    pts = [c - right * w / 2 - up * h / 2, c + right * w / 2 - up * h / 2, c + right * w / 2 + up * h / 2, c - right * w / 2 + up * h / 2]
    p.face(mat, pts, np.cross(right, up), [(0, 1), (1, 1), (1, 0), (0, 0)])


# ---------------------------------------------------------------- body
# plan outline of the wrap-around bumper, left side, front to back
BUMPER = [(0.00, 1.045), (0.12, 1.095), (0.38, 1.108), (0.54, 1.065), (0.63, 0.945), (0.652, 0.78),
          (0.650, 0.45), (0.668, 0.27), (0.700, 0.12), (0.702, -0.66), (0.665, -0.83), (0.545, -0.925),
          (0.30, -0.945), (0.00, -0.935)]


def outline_loop():
    left = BUMPER
    right = [(-x, z) for x, z in BUMPER[1:-1]][::-1]
    return left + right


def band(p, mat, loop, y0, y1, thick):
    n = len(loop)
    rings = []
    for i in range(n):
        a, b, c = np.array(loop[i - 1]), np.array(loop[i]), np.array(loop[(i + 1) % n])
        t = unit(unit(b - a) + unit(c - b))
        nrm = V3(t[1], 0, -t[0]) if True else None
        inward = nrm if np.dot(nrm, V3(-b[0], 0, -b[1])) > 0 else -nrm
        o = V3(b[0], 0, b[1])
        i_ = o + inward * thick
        rings.append([o + V3(0, y0, 0), o + V3(0, y1, 0), i_ + V3(0, y1, 0), i_ + V3(0, y0, 0)])
    rings.append(rings[0])
    p.loft(mat, rings, caps=False)


def body():
    p = Part()
    band(p, 'black', outline_loop(), 0.070, 0.205, 0.038)
    # floor tray and frame rails
    p.box('black', (0, 0.064, 0.22), (0.74, 0.016, 1.22))
    for s in (1, -1):
        p.tube('gloss', [(s * 0.31, 0.10, -0.80), (s * 0.31, 0.095, 0.30), (s * 0.27, 0.11, 0.72), (s * 0.20, 0.12, 0.98)], 0.018)
        # front corner fins
        p.loft('black', [[(s * x, y, z) for x, y, z in r] for r in (
            [(0.625, 0.20, 0.96), (0.595, 0.20, 0.96), (0.595, 0.22, 0.96), (0.625, 0.22, 0.96)],
            [(0.648, 0.20, 0.80), (0.618, 0.20, 0.80), (0.610, 0.33, 0.80), (0.632, 0.33, 0.80)],
            [(0.650, 0.20, 0.74), (0.620, 0.20, 0.74), (0.612, 0.22, 0.74), (0.642, 0.22, 0.74)])])
        # white front fairing on top of the bumper, with a black slash
        rows = [(0.07, 0.945, 1.050, 0.236), (0.22, 0.960, 1.082, 0.228), (0.40, 0.955, 1.090, 0.222), (0.55, 0.905, 1.030, 0.214)]
        p.loft('white', [[(s * x, 0.195, z0), (s * x, 0.195, z1), (s * x, h - 0.012, z1), (s * x, h, z0)] for x, z0, z1, h in rows])
        p.face('black', [(s * 0.24, 0.232, 0.962), (s * 0.29, 0.231, 0.960), (s * 0.40, 0.2225, 1.078), (s * 0.35, 0.2235, 1.078)], (0, 1, 0))
        # side pods with white tops
        def pod(z, inner, outer, h):
            return [(s * inner, 0.075, z), (s * outer, 0.075, z), (s * outer, h - 0.035, z), (s * (outer - 0.04), h, z), (s * (inner + 0.02), h + 0.012, z), (s * inner, h - 0.015, z)]
        p.loft('gloss', [pod(0.30, 0.36, 0.56, 0.20), pod(0.17, 0.35, 0.640, 0.295), pod(-0.29, 0.35, 0.655, 0.31)])
        p.loft('white', [[(s * a, y, z), (s * b, y - 0.014, z), (s * b, y - 0.008, z), (s * a, y + 0.006, z)]
                         for a, b, y, z in ((0.41, 0.52, 0.234, 0.265), (0.40, 0.595, 0.312, 0.16), (0.40, 0.605, 0.327, -0.27))])
        # rear wheel covers
        p.loft('gloss', [[(s * 0.455, y - 0.03, z), (s * 0.672, y - 0.05, z), (s * 0.672, y - 0.025, z), (s * 0.455, y, z)]
                         for y, z in ((0.335, -0.28), (0.350, -0.40), (0.350, -0.52), (0.305, -0.64))])
        p.loft('white', [[(s * a, y + 0.001, z), (s * 0.64, y - 0.022, z), (s * 0.64, y - 0.019, z), (s * a, y + 0.004, z)]
                         for a, y, z in ((0.47, 0.335, -0.29), (0.49, 0.350, -0.40), (0.52, 0.350, -0.52))])
        # seat harness
        p.tube('black', [(s * 0.085, 0.70, -0.405), (s * 0.075, 0.45, -0.285), (s * 0.05, 0.20, -0.13)], 0.012, 6)
    # rear motor and battery cover
    def rear(z, w, h):
        return [(-w, 0.09, z), (w, 0.09, z), (w, h - 0.05, z), (w - 0.09, h, z), (-w + 0.09, h, z), (-w, h - 0.05, z)]
    p.loft('gloss', [rear(-0.445, 0.44, 0.36), rear(-0.66, 0.44, 0.36), rear(-0.90, 0.40, 0.25)])
    p.face('white', [(-0.20, 0.3625, -0.47), (0.20, 0.3625, -0.47), (0.20, 0.3625, -0.655), (-0.20, 0.3625, -0.655)], (0, 1, 0))
    quad_decal(p, 'num', (0, 0.3650, -0.563), (-1, 0, 0), (0, 0, 1), 0.15, 0.17)
    p.box('tail', (0, 0.48, -0.495), (0.18, 0.028, 0.02))
    # nose cone over the steering column
    def nose(z, w, y0, y1):
        return [(-w, y0, z), (w, y0, z), (w, y1 - 0.035, z), (w * 0.72, y1, z), (-w * 0.72, y1, z), (-w, y1 - 0.035, z)]
    stations = [(0.945, 0.075, 0.19, 0.275), (0.82, 0.155, 0.22, 0.405), (0.60, 0.145, 0.30, 0.535), (0.40, 0.115, 0.42, 0.630)]
    p.loft('black', [nose(*s) for s in stations])
    for (z0, w0, _, a), (z1, w1, _, b) in zip(stations, stations[1:]):     # narrow strips keep the stripes straight
        for i in range(12):
            u0, u1 = i / 12, (i + 1) / 12
            x = lambda w, u: w * 0.70 * (1 - 2 * u)
            p.face('stripes', [(x(w0, u0), a + 0.004, z0), (x(w0, u1), a + 0.004, z0), (x(w1, u1), b + 0.004, z1), (x(w1, u0), b + 0.004, z1)],
                   (0, 1, 0), [(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
    tilt = unit(V3(0, 0.095, -0.20))
    quad_decal(p, 'num', (0, 0.607, 0.470), (1, 0, 0), tilt, 0.145, 0.14)
    # column support and dash pod with stop button and display
    p.box('black', (0, 0.28, 0.55), (0.14, 0.30, 0.20))
    ring = lambda z, w, h, y: [(w * np.cos(q), y + h * np.sin(q), z) for q in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    p.loft('black', [ring(0.335, 0.125, 0.048, 0.622), ring(0.41, 0.115, 0.045, 0.610)])
    for r, z0, z1, mat in ((0.028, 0.305, 0.336, 'red'),):
        c = V3(0.058, 0.625, 0)
        circ = lambda z: [c + V3(r * np.cos(q), r * np.sin(q), z) for q in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        p.loft(mat, [circ(z0), circ(z1)])
    quad_decal(p, 'screen', (-0.058, 0.625, 0.333), (-1, 0, 0), (0, 1, 0), 0.068, 0.068)
    # headlight ring
    c = V3(0, 0.262, 0.953)
    p.tube('lamp', [c + V3(0.047 * np.cos(q), 0.047 * np.sin(q), 0) for q in np.linspace(0, 2 * np.pi, 20, endpoint=False)], 0.010, 6, closed=True)
    # foot guard bar and pedals (brake left, throttle right)
    p.tube('gloss', [(0.33, 0.10, 0.80), (0.31, 0.24, 0.92), (0.20, 0.27, 0.955), (-0.20, 0.27, 0.955), (-0.31, 0.24, 0.92), (-0.33, 0.10, 0.80)], 0.016)
    for s, mat in ((1, 'red'), (-1, 'green')):
        p.box(mat, (s * 0.19, 0.19, 0.80), (0.085, 0.13, 0.025))
        p.tube('steel', [(s * 0.19, 0.08, 0.80), (s * 0.19, 0.15, 0.80)], 0.010)
    # front axle and rear axle
    p.tube('steel', [(-0.43, RF, ZF), (-0.30, 0.10, ZF), (0.30, 0.10, ZF), (0.43, RF, ZF)], 0.015)
    p.tube('steel', [(-0.50, RR, ZR), (0.50, RR, ZR)], 0.017)
    # seat: base, back and side bolsters
    p.box('seat', (0, 0.115, -0.05), (0.36, 0.035, 0.27))
    back = lambda y, z, w: [(-w, y, z), (w, y, z), (w, y, z - 0.035), (-w, y, z - 0.035)]
    p.loft('seat', [back(0.11, -0.16, 0.18), back(0.30, -0.25, 0.165), back(0.52, -0.34, 0.195), back(0.70, -0.405, 0.12)])
    for s in (1, -1):
        p.loft('seat', [[(s * a, y, z), (s * (a + 0.035), y, z), (s * (a + 0.035), y + h, z), (s * a, y + h, z)]
                        for a, y, z, h in ((0.165, 0.10, 0.07, 0.07), (0.168, 0.11, -0.14, 0.17), (0.150, 0.33, -0.285, 0.12), (0.165, 0.50, -0.350, 0.05))])
    # roll hoop
    half = [(0.175, 0.30, -0.475), (0.150, 0.72, -0.500), (0.112, 1.04, -0.520), (0.062, 1.09, -0.522)]
    p.tube('black', half + [(-x, y, z) for x, y, z in half][::-1], 0.022)
    for s in (1, -1):
        p.tube('black', [(s * 0.147, 0.70, -0.505), (s * 0.30, 0.30, -0.76)], 0.016)
    p.box('black', (0, 0.855, -0.515), (0.27, 0.085, 0.022))
    return p


# ---------------------------------------------------------------- moving parts (local coordinates)
def wheel(radius, width, side):
    """side: +1 left, -1 right. Origin at the wheel centre, axle along x."""
    p = Part()
    h = width / 2
    sides = 28
    ring = lambda x, r: [V3(x, r * np.cos(q), r * np.sin(q)) for q in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
    p.loft('tyre', [ring(-h, radius * 0.80), ring(-h * 0.80, radius), ring(h * 0.80, radius), ring(h, radius * 0.80)], caps=False)
    for s in (1, -1):                                   # side walls
        a, b = ring(s * h, radius * 0.80), ring(s * h, 0.068)
        for i in range(sides):
            j = (i + 1) % sides
            p.face('tyre', [a[i], a[j], b[j], b[i]], (s, 0, 0))
    p.disc_x('rim', -h * 0.86, h * 0.86, 0.068, sides)
    o = side * h
    p.disc_x('black', o - 0.004, o + 0.004, 0.052, sides)
    p.disc_x('steel', o, o + side * 0.014, 0.020, 12)
    for q in (0, 2.094, 4.189):                          # spokes, so rotation is visible
        p.box('steel', (side * (h + 0.004), 0.034 * np.cos(q), 0.034 * np.sin(q)), (0.006, 0.030, 0.016),
              ay=(0, np.cos(q), np.sin(q)))
    return p


def steering_wheel():
    """local frame: x = left, y = up in the plane of the rim, z = down the column (away from the driver)"""
    p = Part()
    loop = [(0.070, 0.088), (0.135, 0.095), (0.165, 0.065), (0.160, -0.045), (0.130, -0.092), (0.065, -0.070),
            (-0.065, -0.070), (-0.130, -0.092), (-0.160, -0.045), (-0.165, 0.065), (-0.135, 0.095), (-0.070, 0.088),
            (-0.045, 0.060), (0.045, 0.060)]
    p.tube('gloss', [(x, y, 0) for x, y in loop], 0.017, 8, closed=True)
    p.box('gloss', (0, -0.005, 0.004), (0.30, 0.050, 0.018))
    p.box('rim', (0, -0.005, -0.006), (0.085, 0.085, 0.012))
    p.box('red', (0.105, 0.050, -0.020), (0.024, 0.024, 0.012))
    p.box('green', (-0.105, 0.050, -0.020), (0.024, 0.024, 0.012))
    p.box('black', (0, -0.01, 0.08), (0.03, 0.03, 0.15))
    return p


STEER_POS = (0.0, 0.625, 0.175)
_c, _s = np.cos(np.radians(35)), np.sin(np.radians(35))
STEER_AXES = ((1, 0, 0), (0, _c, _s), (0, -_s, _c))     # local x, y, z in car coordinates
WHEELS = {'LF': (TF / 2, RF, ZF, RF, WF, 1), 'RF': (-TF / 2, RF, ZF, RF, WF, -1),
          'LR': (TR / 2, RR, ZR, RR, WR, 1), 'RR': (-TR / 2, RR, ZR, RR, WR, -1)}
