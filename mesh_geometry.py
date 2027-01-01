"""Mesh and scoring operations used by the refinement benchmark."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import tifffile as tif
from tifffile import imread

ANCHOR = np.full(3, 192)
C, R = 192., float("inf")

def samples(P,F,step=1.5):
    # uniform barycentric samples with equal area weight per triangle split
    T=P[F]; e=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2; L=np.maximum(np.linalg.norm(T-np.roll(T,1,1),axis=2).max(1),1e-6); n=np.clip(np.ceil(L/step).astype(int),1,40)
    S=[];W=[]
    for k in np.unique(n):
        i=np.flatnonzero(n==k); b=[((a+1/3)/k,(c+1/3)/k) for a in range(k) for c in range(k-a)]+[((a+2/3)/k,(c+2/3)/k) for a in range(k-1) for c in range(k-1-a)]
        b=np.array(b); w=np.c_[1-b.sum(1),b]; S.append(np.einsum('pi,tij->tpj',w,T[i]).reshape(-1,3)); W.append(np.repeat(e[i]/len(b),len(b)))
    return np.concatenate(S),np.concatenate(W)

def comps(P,F,link=None):
    F=F[(P[F].min((1,2))>=0)];
    if len(F): F=F[(np.linalg.norm(P[F]-C,axis=2)<=R).all(1)]
    if not len(F): return []
    # merge coincident vertices so seams that share positions count as connected
    _,inv=np.unique(np.round(P,2),axis=0,return_inverse=True); f=inv.reshape(-1)[F]
    n=inv.max()+1; e=np.r_[f[:,:2],f[:,1:]]
    if link is not None and len(link):
        used=np.zeros(n,bool); used[f]=1; k=inv.reshape(-1)[link]; e=np.r_[e,k[used[k].all(1)]]
    g=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(n,n)); _,l=connected_components(g,False); lf=l[f[:,0]]
    return [F[lf==k] for k in np.unique(lf)]

def mesh_faces(mesh):
    valid = (mesh >= 0).all(-1)
    i = np.arange(valid.size).reshape(valid.shape)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]
    va, vb, vc, vd = valid[:-1, :-1], valid[1:, :-1], valid[:-1, 1:], valid[1:, 1:]
    faces = np.concatenate([np.stack([a, b, d], -1)[va & vb & vd],
                            np.stack([a, d, c], -1)[va & vd & vc]])
    return np.where(valid[..., None], mesh, -1).reshape(-1, 3).astype("f4"), faces

def ct_seed_plane(ct,anchor):
    roi=tuple(slice(a-8,a+9) for a in anchor)
    crop=ct[roi].astype(np.float32)
    gradient=np.stack(np.gradient(gaussian_filter(crop,1.1)),axis=-1)
    axes=np.arange(-8,9)
    a,b,c=np.meshgrid(axes,axes,axes,indexing="ij")
    weight=np.exp(-(a*a+b*b+c*c)/(2*3.25**2))
    weighted=gradient.reshape(-1,3)*np.sqrt(weight.reshape(-1,1))
    _,basis=np.linalg.eigh(weighted.T@weighted)
    uv=np.stack(np.meshgrid([-4,0,4],[-4,0,4],indexing="ij"),axis=-1)
    flat=anchor+uv@basis[:,:2].T
    return flat

def write_mesh(directory, coordinates, scale):
    directory.mkdir(parents=True, exist_ok=True)
    valid = coordinates[..., 0] != -1
    for index, axis in enumerate("xyz"):
        tif.imwrite(directory / f"{axis}.tif", coordinates[..., index].astype("float32"))
    tif.imwrite(directory / "generations.tif", valid.astype("uint16"))
    values = coordinates[valid]
    meta = {"format":"tifxyz","type":"seg","scale":[scale,scale],"max_gen":1,
            "bbox":[values.min(axis=0).tolist(),values.max(axis=0).tolist()]}
    (directory / "meta.json").write_text(json.dumps(meta))

def read_mesh(path):
    return np.stack([imread(path/f"{axis}.tif") for axis in "zyx"],axis=-1)
