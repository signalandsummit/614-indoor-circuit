"""Convert the built KN5 into a .glb that any 3D viewer can open. Lighting is baked into vertex colours."""
import glob, json, os, struct
import numpy as np
from kn5_read import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex, mats, nodes = read(glob.glob(os.path.join(ROOT, 'build/content/tracks/*/*.kn5'))[0])
LIGHT = np.array([.35, .85, .4]); LIGHT /= np.linalg.norm(LIGHT)
blob = bytearray(); views = []; accessors = []

def view(data, target=None):
    while len(blob) % 4: blob.append(0)
    v = {'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)}
    if target: v['target'] = target
    views.append(v); blob.extend(data); return len(views) - 1

def accessor(a, ctype, kind, target, **extra):
    accessors.append(dict(bufferView=view(a.tobytes(), target), componentType=ctype, count=len(a), type=kind, **extra))
    return len(accessors) - 1

images = []; textures = []; names = list(tex)
for n in names:
    images.append({'bufferView': view(tex[n]), 'mimeType': 'image/png'}); textures.append({'source': len(images) - 1, 'sampler': 0})
materials = [{'name': m[0], 'extensions': {'KHR_materials_unlit': {}},
              'pbrMetallicRoughness': {'baseColorTexture': {'index': names.index(m[2]['txDiffuse'])}, 'metallicFactor': 0}}
             for m in mats]
meshes = []; gnodes = []
for x in nodes:
    if x[0] != 'mesh': continue
    _, name, V, I, m = x
    shade = 0.8 + 0.22 * np.clip(V[:, 3:6] @ LIGHT, 0, 1)
    if any(k in name for k in ('LAMP', 'LED', 'SIGNS', 'WALL')): shade[:] = 1
    lin = (np.clip(shade, 0, 1) ** 2.2 * 255).round().astype(np.uint8)
    col = np.c_[lin, lin, lin, np.full_like(lin, 255)]
    pos = V[:, :3].astype('<f4')
    prim = {'attributes': {
                'POSITION': accessor(pos, 5126, 'VEC3', 34962, min=pos.min(0).tolist(), max=pos.max(0).tolist()),
                'TEXCOORD_0': accessor(V[:, 6:8].astype('<f4'), 5126, 'VEC2', 34962),
                'COLOR_0': accessor(col, 5121, 'VEC4', 34962, normalized=True)},
            'indices': accessor(I.astype('<u2').ravel(), 5123, 'SCALAR', 34963), 'material': m}
    meshes.append({'primitives': [prim]}); gnodes.append({'name': name, 'mesh': len(meshes) - 1})

while len(blob) % 4: blob.append(0)
doc = {'asset': {'version': '2.0'}, 'extensionsUsed': ['KHR_materials_unlit'], 'scene': 0,
       'scenes': [{'nodes': list(range(len(gnodes)))}], 'nodes': gnodes, 'meshes': meshes, 'materials': materials,
       'textures': textures, 'images': images, 'samplers': [{'wrapS': 10497, 'wrapT': 10497}],
       'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}
js = json.dumps(doc, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
out = os.path.join(ROOT, 'model', 'rainbow_rail_raceway.glb')
with open(out, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(blob)))
    f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
    f.write(struct.pack('<II', len(blob), 0x004E4942) + blob)
print(out, os.path.getsize(out), 'bytes,', len(meshes), 'meshes')
