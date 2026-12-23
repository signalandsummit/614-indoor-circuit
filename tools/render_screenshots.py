"""Take the README screenshots from the viewer with headless Chrome.
Needs `pip install playwright` and a Chrome install; build the viewer first."""
import os
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = np.loadtxt(os.path.join(ROOT, 'data', 'centreline.csv'), delimiter=',', skiprows=1)
xy, z = D[:, :2], D[:, 2]
P = xy - (xy.min(0) + xy.max(0)) / 2
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

def W(p, h): return [float(p[0]), float(h), float(-p[1])]
EU, EV = np.array([.669, .743]), np.array([.743, -.669])          # building axes
def uv(u, v): return EU * u + EV * v
t0, n0 = np.array([.518, .855]), np.array([.855, -.518])          # start straight axes
def ss(a, o): return P[0] + t0 * a + n0 * o
def onroad(d, ahead=9.0):
    i = int(np.searchsorted(s, d)) % len(P); j = int(np.searchsorted(s, d + ahead)) % len(P)
    return W(P[i], z[i] + 0.95), W(P[j], z[j] + 0.55)

SHOTS = [  # file name, horizontal field of view, eye, target, show roof
    ('01-overview', 58, W(uv(40, 66), 52), W(uv(2, 6), -4), False),
    ('02-top-view', 74, [0, 98, .01], [0, 0, 0], False),
    ('03-start-grid', 90, W(ss(-12, 0), 1.0), W(ss(8, .6), 1.2), True),
    ('04-pit-area', 85, W(ss(-13, 6.5), 2.2), W(ss(5, 7.5), .9), True),
    ('05-ramp', 88, *onroad(float(s[885])), True),
    ('06-upper-level', 88, *onroad(float(s[1200])), True),
    ('07-turn-one', 85, W(ss(14, 1), 1.0), W(ss(-6, 4), 2.0), True),
    ('08-lobby', 80, W(uv(28.8, -6), 1.9), W(uv(5, 12), 1.2), True),
]
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    page = b.new_page(viewport={'width': 1600, 'height': 900})
    errors = []
    page.on('console', lambda m: m.type == 'error' and errors.append(m.text))
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto('file://' + os.path.join(ROOT, 'viewer', 'index.html'))
    page.wait_for_function('window.viewer', timeout=120000)
    page.add_style_tag(content='.bar{display:none!important}')
    for name, hfov, eye, at, roof in SHOTS:
        vfov = float(np.degrees(2 * np.arctan(np.tan(np.radians(hfov) / 2) * 900 / 1600)))
        page.evaluate('''([e,a,f,r])=>{const v=window.viewer; v.setMode('orbit'); v.orbit.maxPolarAngle=Math.PI;
            v.orbit.minDistance=0.1; v.camera.fov=f; v.camera.near=e[1]>15?1:0.08; v.camera.updateProjectionMatrix();
            v.camera.position.set(...e); v.orbit.target.set(...a); v.orbit.update(); v.roof(r);}''', [eye, at, vfov, roof])
        page.wait_for_timeout(1500)
        page.screenshot(path=os.path.join(ROOT, 'screenshots', name + '.jpg'), type='jpeg', quality=88)
        print(name)
    print('errors:', errors)
    b.close()
