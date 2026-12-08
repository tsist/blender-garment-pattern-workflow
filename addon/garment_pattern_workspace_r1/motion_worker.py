"""Transport a fitted pose together with its cloth through the existing cancellable worker."""
import bpy
import math
from . import animated_tryon, async_state, live_cloth


def quick(run):
    motion=run.animated_tryon
    return (*async_state.quick(run)[:-1], motion.source.session_uid, motion.frame, motion.end, None)


def digest(run):
    return async_state.digest(run),run.animated_tryon.record()


def capture(run,include_latest=True):
    state=async_state.capture(run,include_latest)
    motion=run.animated_tryon
    state['animated_pose']=motion.record()
    state['pose_path']=(motion.latest or {}).get('samples',[]) if include_latest else []
    return state


def install(run,state,child=False):
    motion=getattr(run,'animated_tryon',None)
    scene=motion.scene if motion is not None else bpy.context.scene
    pose=state['animated_pose']
    source=scene.objects.get(pose['source'])
    if source is None:
        raise ValueError('动作试衣的人台已被移除。')
    if not child and motion is not None and state['frame']==run.frame+1:
        times=[pair[0] for pair in state['pose_path']]
        if (source!=motion.source or pose['frame']!=motion.frame+1 or pose['end']!=motion.end
                or pose.get('neutral')!=motion.neutral_frame or not times or times[0]!=motion.frame
                or times[-1]!=pose['frame'] or any(not math.isfinite(t) for t in times)
                or any(a>=b for a,b in zip(times,times[1:]))):
            raise ValueError('动作工作进程回执的人台、动作帧域或子帧序列不符。')
    original=scene.frame_current
    sub=scene.frame_subframe
    try:
        # Check the actual subframes the worker used, including retry subdivisions.
        for at,expected in state['pose_path']:
            p,t=animated_tryon._pose(scene,source,at)
            if animated_tryon._hash(p,t)!=expected:
                raise ValueError('动作子帧已修改，本轮试衣未提交。')
        points,tri=animated_tryon._pose(scene,source,pose['frame'])
        if animated_tryon._hash(points,tri)!=pose['geometry']:
            raise ValueError('当前动作姿态与工作进程不一致。')
        async_state.install(run,state,child)
        if motion is None:
            animated_tryon.attach(scene,source,pose['frame'],pose['end'],run=run,expected_geometry=pose['geometry'],neutral_frame=pose.get('neutral'))
        else:
            motion.frame=pose['frame']
            motion.end=pose['end']
            motion.points=points
            motion.latest=run.material_handoff.latest
            if motion.frame==motion.end:
                run.state=live_cloth.PAUSED
    except Exception:
        scene.frame_set(original,subframe=sub)
        raise

