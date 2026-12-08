"""Attach to eligible in-memory cloth state. No file reads, fixture names or scene flags."""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from . import live_cloth as cloth
from .area_limit import AreaLimited


@dataclass
class Handoff:
    obj: object
    sol: object
    model: object
    seams: tuple
    targets: tuple
    committed_frame: int
    latest: dict = field(default_factory=dict)
    failure: dict | None = None


class GroundContactRequired(ValueError):
    """The last committed position and velocity are intact; native floor response may take over."""


def reason(run):
    """Return None for supported active state, a user-readable reason for a normal out-of-domain state.

    Corrupt numeric inputs raise ValueError. A valid grab on this solver remains supported.
    """
    if run is None or run.state not in (cloth.RUNNING,cloth.PAUSED):
        return '需要运行或暂停的布料会话'
    if len(run.groups)!=1:return '需要单一联立缝合组'
    obj,group=run.groups[0];sol=run.solvers.get(obj)
    if sol is None or sol is run.native.get(obj):return '需要已准备的材料求解组'
    x=np.asarray(sol.x);v=np.asarray(sol.velocity)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)!=sum(n for _,_,n in group.pieces) or v.shape!=x.shape:
        raise ValueError('位置或速度维度与联立组不一致')
    if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('活动位置或速度含非有限值')
    if not np.isfinite(sol.mass).all() or np.any(np.asarray(sol.mass)<=0):raise ValueError('质量必须为有限正数')
    grab=sol.grab
    if grab is not None:
        ids=np.asarray(grab.support);bary=np.asarray(grab.bary);target=np.asarray(grab.target)
        if (ids.ndim!=1 or ids.size==0 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(x))
            or bary.shape!=ids.shape or not np.isfinite(bary).all() or np.any(bary< -1e-10)
            or abs(float(bary.sum())-1)>1e-8 or target.shape!=(3,) or not np.isfinite(target).all()):
            raise ValueError('活动抓点的节点、重心或目标数值无效')
    if run.grab_solver is not None and run.grab_solver is not sol:return '抓取属于另一求解组'
    if run.frozen or len(sol.fixed):return '布面含冻结或固定节点'
    if sol.pins is not None and len(sol.pins.rows):return '仍有活动挂针'
    if run.fasteners or group.fasteners or sol.fasteners:return '组中存在扣件'
    if group.darts or sol.folds:return '组中存在省道'
    if group.pleats or sol.hinges is not None:return '组中存在褶裥'
    if run.layer_enabled and run.layer_levels:return '已启用显式裁片层序'
    if not group.lanes or not sol.native_sewing:return '没有适用的有向配缝'
    if group.stitches or sol.sewing or any(not lane.bindings for lane in group.lanes):
        return '存在非材料插值配缝或额外的缝线约束'
    if sol.avatar is None or sol._effective_crossing() is None:return '缺少静态人台或布布碰撞结构'
    if [(s.segment.start,s.segment.stop,s.count) for s in sol.materials]!=[(o,o+n,n) for _,o,n in group.pieces]:
        return '各片需要完整且对应其节点的材料坐标与面料'
    if len(sol.thread_lengths)!=len(sol.native_sewing):raise ValueError('收线块和线长数组数量不一致')
    for block,t in zip(sol.native_sewing,sol.thread_lengths):
        if np.shape(t)!=np.shape(block.rest) or not np.isfinite(t).all() or np.any(t<0):
            raise ValueError('目标线长形状或数值无效')
    if any(np.any(t>.0000501) for t in sol.thread_lengths):return '承力缝尚在收线'
    return None


def attach(run):
    """Accept current positions, velocities and closed thread targets without moving the garment."""
    why=reason(run)
    if why is not None:raise ValueError(why)
    obj,group=run.groups[0];sol=run.solvers[obj]
    if getattr(run,'material_handoff',None) is not None:raise ValueError('此会话已接入连续动力')
    model=AreaLimited(sol)
    if not np.isfinite(model.rest_area).all() or model.rest_area.min()<=0:
        raise ValueError('材料静止三角的参考面积无效')
    h=Handoff(obj,sol,model,tuple(sol.native_sewing),tuple(t.copy() for t in sol.thread_lengths),run.frame)
    run.material_handoff=h
    return h


def advance(run,following):
    """Return normal checked cloth surfaces; the existing cloth.step publishes them and advances time."""
    h=run.material_handoff
    sol=h.sol;m=h.model
    why=reason(run)
    if why is not None:raise ValueError(why)
    if run.solvers.get(h.obj) is not sol:raise ValueError('接续会话的材料求解器已改变')
    if following!=run.frame+1 or run.frame!=h.committed_frame:raise ValueError('接续帧序与当前布面不符')
    if tuple(sol.native_sewing)!=h.seams or len(sol.thread_lengths)!=len(h.targets) or any(
            not np.array_equal(t,saved) for t,saved in zip(sol.thread_lengths,h.targets)):
        raise ValueError('缝结构或目标线长已改，需重新起算')
    x=sol.x.copy();v=sol.velocity.copy();cuts=m.contacts.copy();lambdas=m.lambda_s.copy()
    start=perf_counter();logs=[]
    try:
        m.handle=sol.grab;m.accepted_trace=[]
        q,next_v=m.advance(x,v,1/cloth.FPS,logs,sol.grab)
        actual=x
        for accepted in m.accepted_trace:
            if np.any(accepted[:,2]<.0018-1e-9):raise GroundContactRequired('当前子步需要原生地面接触')
            events,_=m.cross._contacts(actual,accepted)
            if any(len(branch[0]) for branch in events):raise ValueError('实际子步含布布连续碰撞')
            sol.avatar.verify(accepted,actual)
            actual=accepted
        duration=sum(row['dt'] for row in logs if row['alpha']==1.)
        if abs(duration-1/cloth.FPS)>1e-12:raise ValueError('未完成整帧时间')
        sol.x=q;sol.velocity=next_v
        cloth._set_points(h.obj,q)
        updated=cloth._checked_surfaces(run,following)
        ratio=m.area_ratio(q)
        h.latest=dict(frame=following,seconds=perf_counter()-start,integrated_dt=duration,steps=logs,
            actual_min_ratio=float(ratio.min()),smallest_margin=float((ratio-m.floor).min()),accepted_substeps=len(m.accepted_trace))
        h.committed_frame=following;h.failure=None
        return updated
    except Exception as err:
        sol.x=x;sol.velocity=v;m.contacts=cuts;m.lambda_s=lambdas
        cloth._set_points(h.obj,x)
        h.failure=dict(frame=following,seconds=perf_counter()-start,error=str(err),attempted=logs)
        if isinstance(err,MemoryError):raise ValueError('稀疏分解超出内存预算，上一帧已恢复') from err
        raise
