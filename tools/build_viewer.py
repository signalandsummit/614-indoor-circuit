"""Pack the model, centreline and viewer script into one self-contained viewer/index.html.
Needs Node.js: run `npm install` in the repository root first."""
import base64, gzip, json, os, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = lambda *a: os.path.join(ROOT, *a)
app = subprocess.run(['npx', 'esbuild', p('viewer', 'app.js'), '--bundle', '--minify', '--format=iife', '--legal-comments=inline'],
                     cwd=ROOT, check=True, capture_output=True, text=True).stdout
glb = open(p('model', 'rainbow_rail_raceway.glb'), 'rb').read()
D = np.loadtxt(p('data', 'centreline.csv'), delimiter=',', skiprows=1)
line = json.dumps(np.round(D[:, :3], 3).tolist(), separators=(',', ':'))
html = open(p('viewer', 'template.html'), encoding='utf-8').read()
for key, val in (('__LINE__', line), ('__MODEL__', base64.b64encode(gzip.compress(glb, 9, mtime=0)).decode()),
                 ('__APP__', app.replace('</script', '<\\/script'))):
    html = html.replace(key, val)
open(p('viewer', 'index.html'), 'w', encoding='utf-8').write(html)
print('viewer/index.html', len(html), 'characters')
