"""Checks finished circuits: nothing may stand on the road below 4.3 m, and the ground beside it may not step.

Usage: python tools/check_circuits.py package.zip ...
Prints what was found with the metres of the lap where it is.
"""
import collections
import json
import struct
import sys
import zipfile

import numpy as np
from scipy.spatial import cKDTree


def things_on_the_road(packages):
    for k in packages:
        z=zipfile.ZipFile(k);d=z.read('visual.glb');n=struct.unpack('<I',d[12:16])[0];j=json.loads(d[20:20+n]);b=d[28+n:]
        L=z.read('fast_lane.ai');c=struct.unpack('<i',L[4:8])[0];P=np.array([struct.unpack('<ffff',L[16+20*i:32+20*i]) for i in range(c)])
        m=np.arange(0,P[-1,3],1.0);Q=np.stack([np.interp(m,P[:,3],P[:,q]) for q in range(3)],1);T=cKDTree(Q[:,[0,2]])
        p=z.read('physics.glb');n2=struct.unpack('<I',p[12:16])[0];j2=json.loads(p[20:20+n2]);b2=p[28+n2:]
        def ac(i):
            a=j2['accessors'][i];v=j2['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t={5126:'f4',5125:'u4',5123:'u2'}[a['componentType']];c={'SCALAR':1,'VEC3':3}[a['type']]
            return np.frombuffer(b2,t,a['count']*c,o).reshape(-1,c)
        tri=np.concatenate([ac(pr['attributes']['POSITION'])[ac(pr['indices']).reshape(-1,3)] for nd in j2['nodes'] if nd.get('name')=='COL_asphalt_road' for pr in j2['meshes'][nd['mesh']]['primitives']])
        ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2;rng=np.random.default_rng(1);rep=np.repeat(np.arange(len(tri)),np.maximum(3,(ar*1.5).astype(int)));u=rng.random((len(rep),2));fl=u.sum(1)>1;u[fl]=1-u[fl]
        Q=tri[rep,0]+(tri[rep,1]-tri[rep,0])*u[:,:1]+(tri[rep,2]-tri[rep,0])*u[:,1:];T=cKDTree(Q[:,[0,2]]);LT=cKDTree(P[:,[0,2]])
        out=collections.Counter();where={}
        def acc(i):
            a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0)
            t={5126:'f4',5125:'u4',5123:'u2',5122:'i2',5121:'u1',5120:'i1'}[a['componentType']];s={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']];w=np.dtype(t).itemsize*s;st=v.get('byteStride',w)
            x=np.lib.stride_tricks.as_strided(np.frombuffer(b,t,(st*(a['count']-1)+w)//np.dtype(t).itemsize,o),(a['count'],s),(st,np.dtype(t).itemsize)).astype(float)
            if a.get('normalized'): x=x/np.iinfo(t).max
            return x
        def mat(nd):
            if 'matrix' in nd: return np.array(nd['matrix']).reshape(4,4).T
            M=np.eye(4);x,y,zz,w=nd.get('rotation',[0,0,0,1]);R=np.array([[1-2*(y*y+zz*zz),2*(x*y-zz*w),2*(x*zz+y*w)],[2*(x*y+zz*w),1-2*(x*x+zz*zz),2*(y*zz-x*w)],[2*(x*zz-y*w),2*(y*zz+x*w),1-2*(x*x+y*y)]])
            M[:3,:3]=R*np.array(nd.get('scale',[1,1,1]));M[:3,3]=nd.get('translation',[0,0,0]);return M
        for nd in j['nodes']:
            if 'mesh' not in nd: continue
            M=mat(nd)
            for pr in j['meshes'][nd['mesh']]['primitives']:
                V=acc(pr['attributes']['POSITION'])@M[:3,:3].T+M[:3,3];F=acc(pr['indices']).astype(int).reshape(-1,3)
                A=V[F];pts=np.concatenate([A.mean(1),V[np.unique(F)],(A[:,0]+A[:,1])/2,(A[:,1]+A[:,2])/2])
                dd,i=T.query(pts[:,[0,2]],distance_upper_bound=0.6);ok=np.isfinite(dd);q=pts[ok];h=q[:,1]-Q[i[ok],1];bad=(h>0.12)&(h<4.3)
                if bad.any():
                    name=j['materials'][pr['material']]['name'] if 'material' in pr else '?'
                    out[name]+=int(bad.sum());where.setdefault(name,set()).update((P[LT.query(Q[i[ok][bad]][:,[0,2]])[1],3]//20*20).astype(int).tolist())
        print(k,'on the road:',[(a,c,sorted(where[a])[:8]) for a,c in out.most_common()])


def steps_beside_the_road(packages):
    for k in packages:
        z=zipfile.ZipFile(k);p=z.read('physics.glb');n=struct.unpack('<I',p[12:16])[0];j=json.loads(p[20:20+n]);b=p[28+n:]
        L=z.read('fast_lane.ai');c=struct.unpack('<i',L[4:8])[0];P=np.array([struct.unpack('<ffff',L[16+20*i:32+20*i]) for i in range(c)])
        def ac(i):
            a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t={5126:'f4',5125:'u4',5123:'u2'}[a['componentType']];q={'SCALAR':1,'VEC3':3}[a['type']]
            return np.frombuffer(b,t,a['count']*q,o).reshape(-1,q)
        rng=np.random.default_rng(1);R=[];G=[]
        for nd in j['nodes']:
            nm=nd.get('name','')
            if 'mesh' not in nd or 'barrier' in nm: continue
            for pr in j['meshes'][nd['mesh']]['primitives']:
                t=ac(pr['attributes']['POSITION'])[ac(pr['indices']).reshape(-1,3)]
                if nm!='COL_asphalt_road':
                    pass
                ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
                rep=np.repeat(np.arange(len(t)),np.clip((ar*2).astype(int),2,4000));u=rng.random((len(rep),2));f=u.sum(1)>1;u[f]=1-u[f]
                q=t[rep,0]+(t[rep,1]-t[rep,0])*u[:,:1]+(t[rep,2]-t[rep,0])*u[:,1:]
                (R if nm=='COL_asphalt_road' else G).append(q)
        R=np.concatenate(R);G=np.concatenate(G);T=cKDTree(R[:,[0,2]]);d,i=T.query(G[:,[0,2]],distance_upper_bound=2.0);ok=np.isfinite(d);h=G[ok,1]-R[i[ok],1];bad=(abs(h)>0.3+0.12*d[ok])&(abs(h)<3)
        m=P[cKDTree(P[:,[0,2]]).query(G[ok][bad][:,[0,2]])[1],3]//20*20;u,cn=np.unique(m,return_counts=True)
        print(k,'steps beside the road:',ok.sum(),bad.sum(),[(int(a),int(b),round(float(np.abs(h[bad][m==a]).max()),2)) for a,b in zip(u,cn)][:25])


if __name__ == "__main__":
    things_on_the_road(sys.argv[1:])
    steps_beside_the_road(sys.argv[1:])
