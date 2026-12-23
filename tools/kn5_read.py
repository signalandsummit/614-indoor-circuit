"""Minimal reader for the KN5 (v5) files this project writes."""
import struct,io,numpy as np
def read(path):
    f=open(path,'rb')
    def u(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
    def st(): return f.read(u('i')[0]).decode()
    assert f.read(6)==b'sc6969'; ver,=u('i'); assert ver==5
    tex={}
    for _ in range(u('i')[0]):
        u('i'); n=st(); tex[n]=f.read(u('i')[0])
    mats=[]
    for _ in range(u('i')[0]):
        n=st(); sh=st(); u('h'); u('i')
        for _ in range(u('i')[0]): st(); u('f'); f.read(36)
        maps={}
        for _ in range(u('i')[0]):
            k=st(); u('i'); maps[k]=st()
        assert all(v in tex for v in maps.values()); mats.append((n,sh,maps))
    nodes=[]
    def node():
        typ,=u('i'); n=st(); kids,=u('i'); u('B')
        if typ==1: nodes.append(('dummy',n,np.array(u('16f')).reshape(4,4)))
        else:
            assert typ==2; u('3B'); nv,=u('i')
            V=np.frombuffer(f.read(44*nv),'<f4').reshape(nv,11)
            ni,=u('i'); I=np.frombuffer(f.read(2*ni),'<u2').reshape(-1,3)
            mat,=u('i'); f.read(29); assert I.max()<nv and mat<len(mats)
            nodes.append(('mesh',n,V,I,mat))
        for _ in range(kids): node()
    node(); assert f.read()==b'', 'trailing bytes'
    return tex,mats,nodes
