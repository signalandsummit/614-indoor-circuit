import io,os,json,shutil,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import kn5
from geom_const import *
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=np.loadtxt(os.path.join(ROOT,'data','centreline.csv'),delimiter=',',skiprows=1); xy=D[:,:2]; z=D[:,2]; wl=D[:,3]; wr=D[:,4]; N=len(xy)
cen=(xy.min(0)+xy.max(0))/2
seg=np.linalg.norm(np.roll(xy,-1,0)-xy,axis=1); s=np.r_[0,np.cumsum(seg)]; L=s[-1]
tan=np.roll(xy,-1,0)-np.roll(xy,1,0); tan/=np.linalg.norm(tan,axis=1)[:,None]
nor=np.c_[-tan[:,1],tan[:,0]]
EDGE={1:xy+nor*wl[:,None],-1:xy-nor*wr[:,None]}      # left and right edges of the road
def world(p,h): return np.array([p[0]-cen[0],h,-(p[1]-cen[1])])
def at(i,off,h): return world(xy[i%N]+nor[i%N]*off,z[i%N]+h)
def unit(v): return v/np.linalg.norm(v)
class Mesh:
    def __init__(self): self.V=[]; self.I=[]
    def quad(self,p,uv,facing,tg):
        """p: four corners in ring order; facing: rough direction the visible side points"""
        n=np.cross(p[1]-p[0],p[2]-p[0])+np.cross(p[2]-p[0],p[3]-p[0])
        if np.dot(n,facing)<0: p=p[::-1]; uv=uv[::-1]; n=-n
        n=unit(n); b=len(self.V)
        for q,t in zip(p,uv): self.V.append((tuple(q),tuple(n),t,tuple(tg)))
        self.I+= [b,b+1,b+2,b,b+2,b+3]
UP=np.array([0,1.,0])
meshes=[]   # (name,Mesh,material index,cast shadows)
def chunked(prefix,mat,shadow,fill,step=200):
    for c,a in enumerate(range(0,N,step)):
        m=Mesh()
        for i in range(a,min(a+step,N)): fill(m,i)
        if m.I: meshes.append(('%s_%02d'%(prefix,c),m,mat,shadow))
def along(i): d=world(xy[(i+1)%N],0)-world(xy[i%N],0); return unit(d)
def cross_pts(i,h,k=7): return [world(EDGE[-1][i%N]+(EDGE[1][i%N]-EDGE[-1][i%N])*f,z[i%N]+h) for f in np.linspace(0,1,k)]
def road(m,i):
    A=cross_pts(i,0); B=cross_pts(i+1,0); oa=np.linspace(-wr[i],wl[i],7); ob=np.linspace(-wr[(i+1)%N],wl[(i+1)%N],7)
    for k in range(6):
        m.quad([A[k],B[k],B[k+1],A[k+1]],
               [(oa[k]/4,s[i]/4),(ob[k]/4,s[i+1]/4),(ob[k+1]/4,s[i+1]/4),(oa[k+1]/4,s[i]/4)],UP,along(i))
# barriers follow the road edges; stripe length is measured along each barrier
OUT={}; U={}
for side in (1,-1):
    E=EDGE[side]; t=np.roll(E,-1,0)-np.roll(E,1,0); t/=np.linalg.norm(t,axis=1)[:,None]
    OUT[side]=(E, E+side*np.c_[-t[:,1],t[:,0]]*T)
    es=np.r_[0,np.cumsum(np.linalg.norm(np.roll(E,-1,0)-E,axis=1))]; period=es[-1]/round(es[-1]/16.0); U[side]=es/period
    print('stripe length m',round(period/2,2))
def band(m,i,p0,h0,p1,h1,face,u0,u1,side):
    j=(i+1)%N
    m.quad([world(p0[i],z[i]+h0),world(p0[j],z[j]+h0),world(p1[j],z[j]+h1),world(p1[i],z[i]+h1)],
           [(u0,0),(u1,0),(u1,1),(u0,1)],face,along(i))
def wall(m,i):
    for side in (1,-1):
        E,O=OUT[side]; out=side*np.array([nor[i][0],0,-nor[i][1]]); u0,u1=U[side][i],U[side][i+1]
        band(m,i,E,-0.05,E,0.55,-out,u0,u1,side)
        band(m,i,E,0.55,O,0.55,UP,u0,u1,side)
        band(m,i,O,0.55,O,0.0,out,u0,u1,side)
def fascia(m,i):
    for side in (1,-1):
        E,O=OUT[side]; out=side*np.array([nor[i][0],0,-nor[i][1]])
        band(m,i,O,0.0,O,-DECK,out,s[i]/4,s[i+1]/4,side)
def under(m,i):
    if min(z[i],z[(i+1)%N])<0.2: return
    band(m,i,OUT[-1][1],-DECK,OUT[1][1],-DECK,-UP,s[i]/4,s[i+1]/4,1)
RAISED=[max(z[i],z[(i+1)%N])>0.005 for i in range(N)]      # ramps and upper level
chunked('1KCONC',0,False,lambda m,i: None if RAISED[i] else road(m,i))
chunked('1KRUBBER',5,False,lambda m,i: road(m,i) if RAISED[i] else None)
chunked('1WALL',1,True,wall)
chunked('DECK_SIDE',2,True,fascia)
chunked('DECK_UNDER',2,True,under)
# floor slab just under the ground level, and the painted start line
fl=Mesh(); lo=xy.min(0)-10.5; hi=xy.max(0)+10.5
xs=np.linspace(lo[0],hi[0],21); ys=np.linspace(lo[1],hi[1],17)
for x0,x1 in zip(xs[:-1],xs[1:]):
    for y0,y1 in zip(ys[:-1],ys[1:]):
        c=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        fl.quad([world(p,-0.02) for p in c],[(p[0]/6,p[1]/6) for p in c],UP,(1,0,0))
meshes.append(('1KFLOOR_00',fl,3,False))
line=Mesh()
t0=np.array([tan[0][0],0,-tan[0][1]])
for k,(a,b) in enumerate(zip(np.linspace(-wr[0],wl[0],13)[:-1],np.linspace(-wr[0],wl[0],13)[1:])):
    for r,(f0,f1) in enumerate(((-0.4,0),(0,0.4))):
        col=0.25 if (k+r)%2 else 0.75
        line.quad([at(0,a,0.006)+t0*f0,at(0,a,0.006)+t0*f1,at(0,b,0.006)+t0*f1,at(0,b,0.006)+t0*f0],
                  [(col,.5)]*4,UP,t0)
meshes.append(('START_LINE',line,4,False))

import scenery
S=scenery.build(dict(xy=xy,z=z,wl=wl,wr=wr,T=T,DECKT=DECK))
print(S.info)

# ---- textures
rng=np.random.default_rng(7)
def png(a):
    b=io.BytesIO(); Image.fromarray(a.astype(np.uint8),'RGB').save(b,'PNG'); return b.getvalue()
def noisy(rgb,amp,n=256):
    g=rng.normal(0,amp,(n,n,1))+np.array(Image.fromarray((rng.random((16,16))*255).astype(np.uint8)).resize((n,n),Image.BICUBIC))[...,None]*amp/90-amp*1.4
    return np.clip(np.array(rgb)+g,0,255)
bar=np.zeros((32,256,3)); bar[:,:128]=(214,30,36); bar[:,128:]=(240,240,236)
chk=np.zeros((8,8,3)); chk[:,:4]=(20,20,20); chk[:,4:]=(240,240,240)
wallt=np.full((256,256,3),236.0); wallt+=rng.normal(0,1.5,(256,256,1)); 
for x in range(0,256,64): wallt[:,x:x+2]-=26; wallt[:,x+2:x+4]+=8
textures=[('road.png',png(noisy((108,108,112),7))),('barrier.png',png(bar)),('deck.png',png(noisy((120,122,126),3,64))),
          ('floor.png',png(noisy((168,168,166),5))),('line.png',png(chk)),('rubber.png',png(noisy((30,30,33),4)))]
M_=kn5.material
mats=[M_('m_road','road.png',.55,.35,.06),M_('m_barrier','barrier.png',.55,.35,.14),M_('m_deck','deck.png',.6,.3,.14),
      M_('m_floor','floor.png',.55,.3,.12),M_('m_line','line.png',.55,.35,.14),
      M_('m_rubber','rubber.png',.5,.35,.03)]
base=len(mats)
textures+=S.tex
mats+=[M_('m_'+n,t,a,d,e) for n,t,a,d,e in S.mats]
for (group,mname),(Vs,Is) in S.groups.items():
    for c,(V,I) in enumerate(zip(Vs,Is)):
        if not I: continue
        m=Mesh(); m.V=V; m.I=I
        shadow=group in ('KARTS','STAIRS','BRIDGE','PIT','LOBBY','DECKSTEEL','DECKRAIL','RAILS')
        meshes.append(('BUILDING_%s_%s_%d'%(group,mname.upper(),c),m,base+S.mid[mname],shadow))

# ---- spawn and timing dummies
children=[kn5.mesh(n,m.V,m.I,mat,sh) for n,m,mat,sh in meshes]
def idx_at(d): return int(np.searchsorted(s,d%L))%N
def dummy(name,i,off,h):
    f=unit(np.array([tan[i][0],0,-tan[i][1]])); y=UP; x=np.cross(y,f)
    children.append(kn5.node(name,0,x,y,f,at(i,off,h)))
grid=[]
for k in range(8):
    i=idx_at(L-3.0-2.4*k); off=1.3 if k%2==0 else -1.3; grid.append((i,off))
    dummy('AC_START_%d'%k,i,off,0.8)
for k,(i,off) in enumerate(grid): dummy('AC_PIT_%d'%k,i,off,0.8)
dummy('AC_HOTLAP_START_0',idx_at(L-30),0,0.8)
dummy('AC_TIME_0_L',0,wl[0],0.5); dummy('AC_TIME_0_R',0,-wr[0],0.5)

# ---- files
NAME='rainbow_rail_raceway'
OUT_DIR=os.path.join(ROOT,'build')
root=os.path.join(OUT_DIR,'content','tracks',NAME)
shutil.rmtree(OUT_DIR,ignore_errors=True)
os.makedirs(root+'/data'); os.makedirs(root+'/ui')
kn5.write(root+'/%s.kn5'%NAME,textures,mats,children)
def surf(n,key,fr,valid,dirt):
    return f'''[SURFACE_{n}]
KEY={key}
FRICTION={fr}
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE={dirt}
IS_VALID_TRACK={valid}
BLACK_FLAG_TIME=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0
'''
open(root+'/data/surfaces.ini','w',newline='\r\n').write(surf(0,'KCONC',0.96,1,0)+'\n'+surf(1,'KFLOOR',0.90,0,0)+'\n'+surf(2,'KRUBBER',1.056,1,0))
# in-game map: pixel = (world + offset) / scale
wx=xy[:,0]-cen[0]; wz=-(xy[:,1]-cen[1]); M=20; SC=0.1
xo=-wx.min()+W/2+M*SC; zo=-wz.min()+W/2+M*SC
mw=int((wx.max()+xo+W/2)/SC)+M; mh=int((wz.max()+zo+W/2)/SC)+M
def drawtrack(size,pad,bg,width,colored=False):
    k=4; im=Image.new('RGBA',(size[0]*k,size[1]*k),bg); d=ImageDraw.Draw(im)
    sc=min((size[0]-2*pad)/np.ptp(wx),(size[1]-2*pad)/np.ptp(wz))*k
    ox=(size[0]*k-np.ptp(wx)*sc)/2-wx.min()*sc; oz=(size[1]*k-np.ptp(wz)*sc)/2-wz.min()*sc
    order=sorted(range(N),key=lambda i:z[i])
    for i in order:
        j=(i+1)%N; col=(110,170,240,255) if colored and z[i]>0.05 else (255,255,255,255)
        a=(wx[i]*sc+ox,wz[i]*sc+oz); b=(wx[j]*sc+ox,wz[j]*sc+oz); w=int(width*k)
        d.line([a,b],fill=col,width=w); d.ellipse([b[0]-w/2,b[1]-w/2,b[0]+w/2,b[1]+w/2],fill=col)
    a=(wx[0]*sc+ox,wz[0]*sc+oz); d.ellipse([a[0]-width*k,a[1]-width*k,a[0]+width*k,a[1]+width*k],fill=(220,30,30,255))
    return im.resize(size,Image.LANCZOS)
mp=Image.new('RGBA',(mw*2,mh*2),(0,0,0,0)); d=ImageDraw.Draw(mp)
for i in range(N):
    j=(i+1)%N; p=lambda q:((wx[q]+xo)/SC*2,(wz[q]+zo)/SC*2); w=60
    d.line([p(i),p(j)],fill='white',width=w); b=p(j); d.ellipse([b[0]-30,b[1]-30,b[0]+30,b[1]+30],fill='white')
mp.resize((mw,mh),Image.LANCZOS).save(root+'/map.png')
open(root+'/data/map.ini','w',newline='\r\n').write(f'''[PARAMETERS]
WIDTH={mw}
HEIGHT={mh}
MARGIN={M}
SCALE_FACTOR={SC}
X_OFFSET={xo:.3f}
Z_OFFSET={zo:.3f}
DRAWING_SIZE=10
MAX_SIZE=1600
''')
drawtrack((355,200),10,(0,0,0,0),7).save(root+'/ui/outline.png')
pv=drawtrack((355,200),16,(24,26,32,255),9,True); d=ImageDraw.Draw(pv)
d.text((6,4),'Rainbow Rail Raceway - draft 0.5',fill='white'); pv.save(root+'/ui/preview.png')
json.dump({"name":"Rainbow Rail Raceway - draft 0.5","description":"Rough unofficial practice layout for a two-level indoor kart circuit. Dimensions are estimates. Road, ramps, upper deck, barriers, building interior, pit area, stairs and footbridge.",
  "tags":["karting","indoor","circuit","draft"],"geotags":[],"country":"United States","city":"",
  "length":str(int(round(L))),"width":str(int(W)),"pitboxes":"8","run":"","author":"","version":"0.5"},
  open(root+'/ui/ui_track.json','w'),indent=2)
zp=os.path.join(ROOT,'track','rainbow_rail_raceway_v0.5.zip')
with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as zf:
    for dp,_,fs in os.walk(OUT_DIR):
        for f in sorted(fs):
            p=os.path.join(dp,f); zf.write(p,os.path.relpath(p,OUT_DIR))
print('meshes',len(meshes),'tris',sum(len(m.I)//3 for _,m,_,_ in meshes),'zip bytes',os.path.getsize(zp),'lap',L)
