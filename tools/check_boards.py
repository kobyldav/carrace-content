"""Usage: python tools/check_boards.py package.zip

How well every sponsor board can be seen from the driver's eye."""
import sys,zipfile,json,struct,re,numpy as np
z=zipfile.ZipFile(sys.argv[1]);d=z.read('visual.glb');n=struct.unpack('<I',d[12:16])[0];j=json.loads(d[20:20+n]);b=d[28+n:]
def acc(i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t={5126:'f4',5125:'u4',5123:'u2',5122:'i2',5121:'u1',5120:'i1'}[a['componentType']];s={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']];w=np.dtype(t).itemsize*s;st=v.get('byteStride',w)
    x=np.lib.stride_tricks.as_strided(np.frombuffer(b,t,(st*(a['count']-1)+w)//np.dtype(t).itemsize,o),(a['count'],s),(st,np.dtype(t).itemsize)).astype(float)
    return x/np.iinfo(t).max if a.get('normalized') else x
def mat(q):
    if 'matrix' in q:return np.array(q['matrix']).reshape(4,4).T
    M=np.eye(4);x,y,zz,w=q.get('rotation',[0,0,0,1]);s=q.get('scale',[1,1,1])
    M[:3,:3]=np.array([[1-2*(y*y+zz*zz),2*(x*y-zz*w),2*(x*zz+y*w)],[2*(x*y+zz*w),1-2*(x*x+zz*zz),2*(y*zz-x*w)],[2*(x*zz-y*w),2*(y*zz+x*w),1-2*(x*x+y*y)]])*np.array(s);M[:3,3]=q.get('translation',[0,0,0]);return M
O=[];S={}
def walk(i,M):
    q=j['nodes'][i];M=M@mat(q)
    if 'mesh' in q:
        for p in j['meshes'][q['mesh']]['primitives']:
            if p.get('mode',4)!=4:continue
            m=j['materials'][p['material']];v=acc(p['attributes']['POSITION'])@M[:3,:3].T+M[:3,3];f=acc(p['indices']).astype(int).reshape(-1,3) if 'indices' in p else np.arange(len(v)).reshape(-1,3)
            if m['name'].startswith('CarraceBanner_'):S.setdefault(m['name'][14:],[]).append(v[f])
            elif m.get('alphaMode','OPAQUE')=='OPAQUE' or 'LEAF' in m['name'] or 'TREE' in m['name']:O.append(v[f])
    for c in q.get('children',[]):walk(c,M)
for i in j['scenes'][j.get('scene',0)]['nodes']:walk(i,np.eye(4))
T=np.concatenate(O).astype('f4');lo,hi=T.min(1),T.max(1);print(len(T),'triangles',len(S),'boards')
L=z.read('fast_lane.ai');c=struct.unpack('<4i',L[:16])[1];A=np.array([struct.unpack('<3f',L[16+20*i:28+20*i]) for i in range(c)]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]
ahead=np.roll(A,-3,0)-np.roll(A,3,0);ahead/=np.linalg.norm(ahead,axis=1)[:,None]
def hit(e,q):
    D=q-e;a,z_=np.minimum(e,q),np.maximum(e,q);k=((lo<=z_)&(hi>=a)).all(1);t=T[k]
    if not len(t):return False
    u,v=t[:,1]-t[:,0],t[:,2]-t[:,0];h=np.cross(D,v);det=(u*h).sum(1);ok=np.abs(det)>1e-9;det=np.where(ok,det,1);s=e-t[:,0];U=(s*h).sum(1)/det;w=np.cross(s,u);V=(w@D)/det;R=(v*w).sum(1)/det
    return bool((ok&(U>=0)&(V>=0)&(U+V<=1)&(R>.01)&(R<.985)).any())
for name,parts in sorted(S.items()):
    best=0;where=None;size=0
    tri=np.concatenate(parts);cs=[];ns=[]
    pick=tri[::max(1,len(tri)//16)]
    for t in pick:
        nn=np.cross(t[1]-t[0],t[2]-t[0]);nn/=max(np.linalg.norm(nn),1e-9);r=t.mean(0)-A;r[:,1]-=1;dist=np.linalg.norm(r,axis=1);u=r/dist[:,None]
        # in front of the driver, board turned to them, close enough to read
        k=np.flatnonzero((dist>12)&(dist<200)&((u*ahead).sum(1)>.8)&(-(u@nn)>(.004 if nn[1]>.8 else .2)))
        for i in k[::max(1,len(k)//10)]:cs.append((i,t.mean(0),-(u[i]@nn)/dist[i]))
    seen=[(i,q) for i,p,q in cs if not hit(A[i]+[0,1.0,0],p)]
    m=max((q for _,q in seen),default=0);w=[round(st[i]) for i,q in seen if q==m][:1]
    print(f"{name:12s} tried {len(cs):3d} seen {len(seen):3d}  size {m*100:4.1f}  best at {w}",'  <-- HIDDEN' if len(seen)<3 else '')
