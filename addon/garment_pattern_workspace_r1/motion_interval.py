"""One linearly interpolated pair of actual evaluated skin poses for a material substep."""
import numpy as np
from mathutils.bvhtree import BVHTree
from . import numeric as sparse
from .avatar_surface import ContactError, _barycentric


class Interval:
    def __init__(self, crossing, old, new, triangles, clearance, owners):
        self.crossing = crossing
        self.old, self.new, self.triangles = old, new, triangles
        self.clearance, self.owners = clearance, owners
        self.bvh = BVHTree.FromPolygons(old.tolist(), triangles.tolist(), all_triangles=True)
        self.reach = max(.015, float(np.linalg.norm(new-old, axis=1).max()) + clearance)
        self.driven = False
        self.cached = None
        self.rows = None

    def vertex_rows(self, x, prediction=None):
        if prediction is None and self.rows is not None and np.array_equal(self.rows[0], x):
            return self.rows[1:]
        ids, normals, bounds = [], [], []
        for i, p in enumerate(x):
            site, face_n, fid, distance = self.bvh.find_nearest(p, self.reach)
            if site is None:
                continue
            site = np.asarray(site)
            tri = self.triangles[fid]
            weights, det = _barycentric(self.old[tri], site)
            if det <= 1e-30:
                continue
            normal = (p-site)/max(np.linalg.norm(p-site),1e-16) if distance>1e-8 else np.asarray(face_n)
            motion = weights @ (self.new[tri]-self.old[tri])
            bound = float(motion @ normal) - max(0., distance-self.clearance)
            if prediction is not None:
                speed = motion - (prediction[i] - p)
                normal_step = float(speed @ normal)
                load = max(0., normal_step - max(0., distance-self.clearance))
                tangent = speed - normal_step*normal
                length = np.linalg.norm(tangent)
                if length>1e-12 and load>0.:
                    prediction[i] += tangent*min(1., .45*load/length)
            ids.append(i)
            normals.append(normal)
            bounds.append(bound)
        ids=np.array(ids,dtype=int)
        bounds=np.asarray(bounds)
        self.driven = bool(np.any(bounds>1e-9))
        cols = (3*ids[:,None]+np.arange(3)).ravel()
        rows = np.repeat(np.arange(len(ids)),3)
        matrix=sparse.csr_matrix((np.asarray(normals).ravel(),(rows,cols)),shape=(len(ids),3*len(x)))
        self.rows=x.copy(),matrix,bounds
        return matrix,bounds

    def events(self,x,q):
        if self.cached is not None:
            old, end, found = self.cached
            if np.array_equal(x,old) and np.array_equal(q,end):
                return found
        batches, _ = self.crossing.events(x,q,self.old,self.new)
        self.cached = x.copy(),q.copy(),batches
        return batches

    def cuts(self,x,q):
        result={}
        for nodes, weights, normals, times in self.events(x,q):
            for ids,w,n,t in zip(nodes,weights,normals,times):
                mask=ids<len(x)
                free=ids[mask]
                skin=ids[~mask]-len(x)
                coeff=(w[mask,None]*n).ravel()
                ind=(free[:,None]*3+np.arange(3)).ravel()
                fixed=(w[~mask]@self.new[skin])@n
                # Preserve incoming separation up to the requested gap.
                gap=(w[mask]@x[free]+w[~mask]@self.old[skin])@n
                bound=min(max(float(gap), 2e-6),max(self.clearance,2e-6))-float(fixed)
                key=('moving',tuple(map(int,ids)),tuple(np.round(n,6)))
                prior=result.get(key)
                if prior is None or prior[2]<bound: result[key]=(ind,coeff,bound,float(t))
        return result

    def verify(self, q, x):
        events = self.events(x,q)
        if events:
            row=events[0][0][0];node=int(row[row<len(x)][0])
            raise ContactError('衣片与运动人台在本时间段相交。',self.owners[node],q[node])
        hits=self.crossing.cross._intersections(np.vstack((q,self.new)))
        if len(hits):
            node=int(hits[0,0,0])
            raise ContactError('衣片与动作终点人台相交。',self.owners[node],q[node])

