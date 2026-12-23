import struct
def S(s): b=s.encode(); return struct.pack('<I',len(b))+b
def material(name,tex,amb,dif,emis):
    o=S(name)+S('ksPerPixel')+struct.pack('<B?iI',0,False,0,6)
    for n,a,c in (('ksAmbient',amb,(0,0,0)),('ksDiffuse',dif,(0,0,0)),('ksSpecular',0.04,(0,0,0)),
                  ('ksSpecularEXP',8,(0,0,0)),('ksEmissive',0,(emis,)*3),('ksAlphaRef',0,(0,0,0))):
        o+=S(n)+struct.pack('<10f',a,0,0,*c,0,0,0,0)
    return o+struct.pack('<I',1)+S('txDiffuse')+struct.pack('<I',0)+S(tex)
def mesh(name,V,I,mat,shadows):
    assert len(V)<65536 and len(I)%3==0
    o=struct.pack('<I',2)+S(name)+struct.pack('<I4?I',0,True,shadows,True,False,len(V))
    for p,n,uv,t in V: o+=struct.pack('<11f',*p,*n,*uv,*t)
    o+=struct.pack('<I%dH'%len(I),len(I),*I)+struct.pack('<IIff',mat,0,0,0)
    lo=[min(v[0][k] for v in V) for k in range(3)]; hi=[max(v[0][k] for v in V) for k in range(3)]
    c=[(a+b)/2 for a,b in zip(lo,hi)]; r=max(sum((v[0][k]-c[k])**2 for k in range(3))**.5 for v in V)
    return o+struct.pack('<4f?',*c,r,True)
def node(name,kids,x=(1,0,0),y=(0,1,0),z=(0,0,1),t=(0,0,0)):
    return struct.pack('<I',1)+S(name)+struct.pack('<I?16f',kids,True,*x,0,*y,0,*z,0,*t,1)
def write(path,textures,materials,children):
    with open(path,'wb') as f:
        f.write(b'sc6969'+struct.pack('<Ii',5,len(textures)))
        for name,data in textures: f.write(struct.pack('<i',1)+S(name)+struct.pack('<I',len(data))+data)
        f.write(struct.pack('<i',len(materials))+b''.join(materials))
        f.write(node('track_root',len(children))+b''.join(children))
def write_collider(path, V, I):
    """collider.kn5 laid out as ksEditor writes it: root > 'collider' node > one GL mesh, no textures."""
    mat = S('collider') + S('GL') + struct.pack('<B?iII', 0, False, 0, 0, 0)
    with open(path, 'wb') as f:
        f.write(b'sc6969' + struct.pack('<Ii', 5, 0) + struct.pack('<i', 1) + mat)
        f.write(node('FBX: collider.fbx', 1) + node('collider', 1) + mesh('collider', V, I, 0, True))
