"""Recognize a large point displacement carried by a verified nearby skin material site."""
import numpy as np
from mathutils.bvhtree import BVHTree
from .avatar_surface import _barycentric


class SupportedTravel:
    def __init__(self,run,old_skin,new_skin,triangles):
        self.run=run
        self.old=old_skin
        self.end=new_skin
        self.triangles=triangles
        self.tree=None
        self.witnesses=[]

    def permits(self,pid,coords,old,lateral,vertical):
        old=np.asarray(old)
        coords=np.asarray(coords)
        delta=coords-old
        if np.any(abs(delta[:,2])>vertical):
            return False
        suspect=np.flatnonzero(np.linalg.norm(delta[:,:2],axis=1)>lateral)
        if not len(suspect):
            return False
        if self.tree is None:
            self.tree=BVHTree.FromPolygons(self.old.tolist(),self.triangles.tolist(),all_triangles=True)
        chart=np.asarray(self.run.material_charts[pid])*.001
        faces=np.asarray(self.run.surfaces[pid][1])
        witnesses=[]
        for i in suspect:
            ring=np.unique(faces[(faces==i).any(axis=1)])
            adjacent=ring[ring!=i]
            if not len(adjacent):return False
            # The same skin material point must remain within half a local mesh edge
            # at both ends. Cap the band at the material model's 15 mm near field.
            local_edge=float(np.median(np.linalg.norm(chart[adjacent]-chart[i],axis=1)))
            radius=min(.015,max(2*self.run.avatar.surface.clearance,.5*local_edge))
            site,_,fid,distance=self.tree.find_nearest(old[i],radius)
            if site is None:return False
            face=self.triangles[fid]
            w,det=_barycentric(self.old[face],np.asarray(site))
            if det<=1e-30:return False
            skin_delta=w@(self.end[face]-self.old[face])
            end_distance=float(np.linalg.norm(coords[i]-w@self.end[face]))
            relative=float(np.linalg.norm(delta[i]-skin_delta))
            if end_distance>radius or relative>min(radius,lateral):return False
            witnesses.append(dict(piece=pid,vertex=int(i),face=int(fid),
                absolute_xy_mm=float(1000*np.linalg.norm(delta[i,:2])),
                ordinary_limit_mm=1000*lateral,skin_start_distance_mm=1000*distance,
                skin_end_distance_mm=1000*end_distance,local_band_mm=1000*radius,
                relative_travel_mm=1000*relative))
        self.witnesses.extend(witnesses)
        return True

