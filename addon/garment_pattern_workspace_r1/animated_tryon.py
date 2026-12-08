"""Attach evaluated Blender animation to an already fitted free sewn material group."""
from dataclasses import dataclass
from contextlib import contextmanager
from hashlib import sha256
import math
import numpy as np

from . import avatar_reference, live_cloth as cloth, live_handoff
from .moving_skin import MovingSkin
from .motion_interval import Interval


def _pose(scene, source, frame, *, motion_topology=None):
    integer = math.floor(frame)
    scene.frame_set(integer, subframe=frame-integer)
    matrix, points, triangles, _ = avatar_reference.evaluated_mesh(scene, source, motion_topology=motion_topology)
    world = points @ matrix[:3,:3].T + matrix[:3,3]
    if not np.isfinite(world).all():
        raise ValueError('求值人台坐标无效。')
    return world, triangles


def _hash(*arrays):
    digest=sha256()
    for array in arrays: digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def pose_segments(begin, sample, clearance):
    """Inspect interior poses before using endpoint travel to choose linear CCD intervals."""
    end=begin+1
    a,b=sample(begin),sample(end)
    times={begin,end}
    count=max(1,min(12,math.ceil(float(np.linalg.norm(b-a,axis=1).max())/.025)))
    times.update(begin+i/count for i in range(1,count))
    # A key or a changing modifier can sweep in and out within one exported frame.
    # Include the inspected pose whenever the motion leaves the endpoint envelope.
    ordered=sorted(times)
    for u in (.25,.5,.75):
        at=begin+u
        if at in times:
            continue
        segment=int(np.searchsorted(ordered,at))-1
        left,right=sample(ordered[segment]),sample(ordered[segment+1])
        p=sample(at)
        excursion=np.maximum(np.maximum(np.minimum(left,right)-p,p-np.maximum(left,right)),0.)
        if np.linalg.norm(excursion,axis=1).max()>max(clearance,.00025):
            times.add(at)
    ordered=sorted(times)
    return zip(ordered,ordered[1:])


@contextmanager
def at_frame(scene, target):
    old, sub = scene.frame_current, scene.frame_subframe
    try:
        if target is not None:
            scene.frame_set(target)
        yield
    finally:
        if scene.frame_current!=old or scene.frame_subframe!=sub:
            scene.frame_set(old,subframe=sub)


@dataclass
class Motion:
    scene: object
    source: object
    neutral_frame: int
    frame: int
    end: int
    points: object
    triangles: object
    crossing: object
    latest: object = None

    def record(self):
        return dict(source=self.source.name,frame=self.frame,end=self.end,neutral=self.neutral_frame,geometry=_hash(self.points,self.triangles))

    def authoring_reference_matches(self,scene,snapshot):
        ref=scene.gpw_place.reference
        if ref!=self.source:
            return avatar_reference.unchanged(scene,snapshot)
        if (not scene.gpw_place.avatar_collision_enabled or snapshot is None or
                snapshot.signature[:2]!=(ref.session_uid,scene.gpw_place.avatar_clearance_mm)):
            return False
        with at_frame(scene,self.frame):
            points,tri=_pose(scene,ref,self.frame)
            return np.array_equal(points,self.points) and np.array_equal(tri,self.triangles)

    def advance(self,scene,run,following):
        h=run.material_handoff
        if self.frame>=self.end:
            raise ValueError('已到动作最后一帧。')
        why=live_handoff.reason(run)
        if why or h is None or h.committed_frame!=run.frame:
            raise ValueError(why or '运动试衣的材料状态与布帧不一致。')
        if (run.solvers.get(h.obj) is not h.sol or tuple(h.sol.native_sewing)!=h.seams
                or len(h.sol.thread_lengths)!=len(h.targets)
                or any(not np.array_equal(t,s) for t,s in zip(h.sol.thread_lengths,h.targets))):
            raise ValueError('运动试衣所用材料组、缝结构或目标线长已改变。')
        if h.sol.grab is not None:
            raise ValueError('运动试衣需先放开拉布控制。')
        model=h.model
        x=h.sol.x.copy()
        velocity=h.sol.velocity.copy()
        reactions=model.lambda_s.copy()
        contacts=model.contacts.copy()
        logs=[]
        samples={}

        def sample(time):
            if time not in samples:
                p,t=_pose(scene,self.source,time)
                if p.shape!=self.points.shape or not np.array_equal(t,self.triangles):
                    raise ValueError('动画人台拓扑在动作中改变。')
                samples[time]=p
            return samples[time]

        def advance_segment(x,v,begin,end,depth):
            start=sample(begin)
            target=sample(end)
            interval=Interval(self.crossing,start,target,self.triangles,run.avatar.surface.clearance,h.sol.avatar.owners)
            dt=(end-begin)/cloth.FPS
            old_cuts=model.contacts.copy()
            old_reactions=model.lambda_s.copy()
            model.motion_interval=interval
            model.handle=None
            model.prepare(x,v,dt)
            interval.vertex_rows(x,model.prediction)
            q,step=model.step(x)
            logs.append(dict(begin=begin,end=end,alpha=step['alpha'],lines=step['lines'][:1],driven=interval.driven))
            if step['alpha']==1.:
                interval.verify(q,x)
                events,_=model.cross._contacts(x,q)
                if any(len(e[0]) for e in events):raise ValueError('运动子步中布布相交。')
                if np.any(q[:,2]<.0018-1e-9):raise ValueError('运动试衣子步触地。')
                model.contacts={k:r for k,r in model.contacts.items() if k[0]!='moving'}
                return q,(q-x)/dt
            model.contacts=old_cuts
            model.lambda_s[:]=old_reactions
            if depth>=5:
                raise ValueError(f'动作 {begin:g} 至 {end:g} 拒步：{step["lines"][0][1]}')
            mid=(begin+end)/2
            p,v=advance_segment(x,v,begin,mid,depth+1)
            return advance_segment(p,v,mid,end,depth+1)
        try:
            if not np.array_equal(sample(self.frame),self.points):
                raise ValueError('当前动作姿态已编辑，停在上一布帧。')
            target=sample(self.frame+1)
            q,v=x,velocity
            for begin,end in pose_segments(self.frame,sample,run.avatar.surface.clearance):
                q,v=advance_segment(q,v,begin,end,0)
            scene.frame_set(self.frame+1)
            h.sol.x=q
            h.sol.velocity=v
            cloth._set_points(h.obj,q)
            from .body_relative_guard import SupportedTravel
            support=SupportedTravel(run,self.points,target,self.triangles)
            updated=cloth._checked_surfaces(run,following,supported_travel=support)
            self.frame+=1
            self.points=target
            self.latest=dict(frame=following,action_frame=self.frame,steps=logs,accepted=sum(a['alpha']==1. for a in logs))
            self.latest['samples']=[(time,_hash(points,self.triangles)) for time,points in sorted(samples.items())]
            self.latest['supported_travel']=support.witnesses
            h.latest=self.latest
            h.committed_frame=following
            h.failure=None
            return updated
        except Exception as exc:
            scene.frame_set(self.frame)
            h.sol.x=x
            h.sol.velocity=velocity
            model.contacts=contacts
            model.lambda_s[:]=reactions
            cloth._set_points(h.obj,x)
            h.failure=dict(frame=following,error=str(exc),attempted=logs)
            raise
        finally:
            model.motion_interval=None


def attach(scene,source,first=None,last=None,*,run=None,expected_geometry=None,neutral_frame=None):
    run=run if run is not None else cloth._session(scene)
    why=live_handoff.reason(run)
    if why:raise ValueError(why)
    if getattr(run,'animated_tryon',None) is not None:raise ValueError('此布面已接入动作。')
    if abs(scene.render.fps/scene.render.fps_base-cloth.FPS)>1e-8:
        raise ValueError(f'动作需与试衣时间步一致（{cloth.FPS} fps）。')
    if first is None:first=scene.frame_current
    if last is None:last=scene.frame_end
    if type(first) is not int or type(last) is not int or first>last:
        raise ValueError('动作开始/结束帧无效。')
    old=scene.frame_current
    old_sub=scene.frame_subframe
    try:
        current,tri=_pose(scene,source,first)
        if expected_geometry is None:
            ref=scene.gpw_place.reference
            mat,pts,baseline,_=avatar_reference.evaluated_mesh(scene,ref)
            neutral=pts@mat[:3,:3].T+mat[:3,3]
            if (not np.array_equal(baseline,tri) or current.shape!=neutral.shape
                    or np.linalg.norm(current-neutral,axis=1).max()>1e-6):
                raise ValueError('动作起姿和已穿人台的拓扑或世界坐标不匹配。')
        elif _hash(current,tri)!=expected_geometry:
            raise ValueError('重新打开的动作人台与所存布帧不匹配。')
        if run.material_handoff is None:live_handoff.attach(run)
        h=run.material_handoff
        cross=MovingSkin(h.sol.avatar.faces,tri,len(h.sol.x),len(current))
        run.animated_tryon=Motion(scene,source,first if neutral_frame is None else neutral_frame,first,last,current,tri,cross)
        return run.animated_tryon
    except Exception:
        scene.frame_set(old,subframe=old_sub)
        raise

