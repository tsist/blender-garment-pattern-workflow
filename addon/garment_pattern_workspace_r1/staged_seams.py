"""Stage already prepared seams on the paused cloth, then publish at document commit."""
from dataclasses import replace
from uuid import uuid4
import math

import bpy
import numpy as np

from . import avatar_reference, live_cloth as cloth, panel_contacts, piece_mesh, seam_assembly, seam_physics


def _vertices(group):
    return [(pid, local) for pid, _, count in group.pieces for local in range(count)]


def _thread_key(block, index, vertices):
    # Opposite direction, endpoint aliases and connecting two previously separate
    # meshes must all identify the same physical row on the original pieces.
    coefficients = [(vertices[int(block.nodes[i])], float(value))
                    for i, value in enumerate(block.jac[index]) if value]
    coefficients.sort()
    sign = 1 if coefficients[0][1] > 0 else -1
    return tuple((key, round(value * sign, 15)) for key, value in coefficients)


def _transfer(run, group, solver, predecessors):
    old_threads, old_darts, watches = {}, {}, set()
    contraction = max((getattr(old, 'contraction', 0.) for _, old in predecessors), default=0.)
    for prev_group, old in predecessors:
        keys = _vertices(prev_group)
        for block, lengths in zip(getattr(old, 'native_sewing', ()), getattr(old, 'thread_lengths', ())):
            for i, length in enumerate(lengths):
                old_threads[_thread_key(block, i, keys)] = length, block.rest[i] + (contraction - old.contraction)
        for row in getattr(old, 'sewing', ()):
            for (a,b), rest in zip(row.indices.T, row.rest):
                old_darts[tuple(sorted((keys[a], keys[b])))] = rest + (contraction - old.contraction)
        crossing = old.internal_crossing
        if crossing:
            watches.update(a for a,b in crossing.pairs if a==b)
    previous = {pid:(old, slice(start,start+count)) for g,old in predecessors for pid,start,count in g.pieces}
    # Assign fresh arrays. PinConstraints.rest retains the original material positions.
    solver.x = np.concatenate([previous[pid][0].x[previous[pid][1]] for pid,_,_ in group.pieces])
    solver.velocity = np.concatenate([previous[pid][0].velocity[previous[pid][1]] for pid,_,_ in group.pieces])
    solver.contraction = contraction
    solver.draw_elapsed = max(getattr(old,'draw_elapsed',0.) for _,old in predecessors)
    keys = _vertices(group)
    lengths = []
    for row in solver.sewing:
        for i,(a,b) in enumerate(row.indices.T):
            row.rest[i] = old_darts[tuple(sorted((keys[a],keys[b])))]
    for block in solver.native_sewing:
        current = block.distances(solver.x)
        for i,distance in enumerate(current):
            key = _thread_key(block, i, keys)
            current[i], block.rest[i] = old_threads.pop(key, (max(distance,.00005), distance+contraction))
        lengths.append(current)
    if old_threads:
        raise ValueError('已有缝的材料测站已变化，无法保留当前收线量。')
    solver.staged_sewing = True
    solver.thread_lengths = tuple(lengths)
    solver.maximum_gap = max((float(row.rest.max()) for row in solver.stitch_constraints),default=0.)
    if solver.pins:
        solver.pins.release(run.released_pins)
    if solver.hinges:
        times={old.hinges.time for _,old in predecessors if getattr(old,'hinges',None)}
        if len(times)>1:
            raise ValueError('两组褶线的时间不同，请从原摆位重算。')
        if times:
            solver.hinges.time = times.pop()
    for key,link in solver.fasteners.items():
        link.closed = run.fasteners[key].closed
        link.target = run.fasteners[key].target
    for pid in watches:
        cloth._watch_moving_piece(solver, group, pid)


class _Prepared:
    def __init__(self, previous, next_run):
        self.previous = previous
        self.next_run = next_run
        self.scratch = uuid4().hex
        self.collection = None
        self.new_objects = []

    def new_mesh(self, group):
        if self.collection is None:
            self.collection = bpy.data.collections.new(cloth._NAME)
            self.collection[cloth._OWNER] = self.scratch
        label = '、'.join(self.next_run.document['pieces'][pid]['name'] for pid,_,_ in group.pieces)
        obj = cloth._object(self.collection,self.scratch,cloth._NAME+' · '+label,group.points,group.triangles,group.stitches)
        self.new_objects.append(obj)
        return obj

    def discard(self):
        if self.collection is not None:
            cloth._dispose(self.scratch)
            self.collection = None
        self.next_run = None

    def commit(self, scene, *, record_history=None):
        run = self.next_run
        if run is None or cloth._session(scene) is not self.previous or self.previous.state!=cloth.PAUSED:
            raise ValueError('布面状态已变化，请暂停后重新启缝。')
        run.token = cloth.input_token(scene)
        # Link only genuinely new meshes. Unrelated native modifiers keep their
        # original object, scene, frame and point cache throughout this operation.
        linked = []
        try:
            for obj in self.new_objects:
                run.scene.collection.objects.link(obj)
                linked.append(obj)
            cloth._sessions[scene.as_pointer()] = run
            if record_history is not None:
                # The following native undo step must contain the new cloth state.
                # Keep the previous live meshes until serialization succeeds.
                record_history(scene)
        except Exception:
            cloth._sessions[scene.as_pointer()] = self.previous
            for obj in linked:
                run.scene.collection.objects.unlink(obj)
            raise
        for obj in linked:
            obj[cloth._OWNER] = obj.data[cloth._OWNER] = run.owner
        retired = set(self.previous.solvers)-set(run.solvers)
        if retired:
            bpy.data.batch_remove(ids=[*retired,*(obj.data for obj in retired)])
        self.discard()


def prepare(scene, evaluated):
    """Prepare replacement groups without modifying the paused solver or saved garment."""
    prev = cloth._session(scene)
    if prev is None or prev.state!=cloth.PAUSED or prev.grab_solver is not None:
        raise ValueError('请结束抓布并暂停试衣，再启用已准备的缝。')
    if prev.blocked is not None:
        raise ValueError('上一帧求解受阻，请先处理已有诊断。')
    cloth.require_material_unchanged(scene)
    if cloth.inputs_changed(scene) or not avatar_reference.unchanged(scene,prev.avatar):
        raise ValueError('试衣输入已有改变，请从原摆位重算。')
    active = [row for row in evaluated['seams'].values() if row['enabled']]
    added = {row['id'] for row in active}-prev.seam_paths.keys()
    if not added or any(not row['valid'] for row in active):
        raise ValueError('请选择已准备且有效的停用缝。')
    initial = {pid:(g.points[start:start+count],prev.surfaces[pid][1])
               for _,g in prev.groups for pid,start,count in g.pieces}
    sources = {pid:piece_mesh.object_for(scene,pid) for pid in initial}
    if any(obj is None for obj in sources.values()):
        raise ValueError('找不到本轮裁片的原始模拟网格。')
    spacings = {pid:r['spacing'] for pid,r in piece_mesh._records(scene).items()}
    initial, groups, boundary, paths, materials, _ = cloth._sewing_components(
        evaluated,sources,initial,active,spacings,prev.material_charts)
    run = replace(prev, document=evaluated,fastener_document=evaluated,groups=(),objects={},solvers={},native={},
                  solver_substeps={},boundary=boundary,seam_paths=paths,lookup={},bindings={})
    pending = _Prepared(prev,run)
    pairs, changed = [], []
    old_groups = dict(prev.groups)
    try:
        for group in groups:
            pieces = [pid for pid,_,_ in group.pieces]
            olds = list(dict.fromkeys(prev.objects[pid] for pid in pieces))
            obj = olds[0]
            if any(lane.seam_id in added for lane in group.lanes):
                pins = {key:(tuple(start+i for i in vertices), weights)
                        for pid,start,_ in group.pieces for key,(side,vertices,weights) in prev.pin_bindings.items() if side==pid}
                assigned = {pid:materials[pid] for pid in pieces if pid in materials}
                solver = seam_physics.Solver(group,pins,prev.avatar.surface if prev.avatar else None,
                                             materials=assigned,material_charts=prev.material_charts)
                _transfer(prev,group,solver,[(old_groups[o],prev.solvers[o]) for o in olds])
                if len(olds)>1 or obj in prev.native or old_groups[obj].pieces!=group.pieces:
                    obj = pending.new_mesh(group)
                    cloth._set_points(obj,solver.x)
                changed.append(obj)
                if pins and len(assigned)<len(pieces):
                    spacing=max(min(spacings[pid] for pid in pieces),piece_mesh.FINE_SPACING_MM/2)
                    run.solver_substeps[obj]=max(4,math.ceil(8*piece_mesh.FINE_SPACING_MM/spacing))
            else:
                group,solver = old_groups[obj],prev.solvers[obj]
                if obj in prev.native:
                    run.native[obj]=prev.native[obj]
                if obj in prev.solver_substeps:
                    run.solver_substeps[obj]=prev.solver_substeps[obj]
            pairs.append((obj,group))
            run.solvers[obj]=solver
            run.objects.update((pid,obj) for pid in pieces)
        run.groups=tuple(pairs)
        for obj in changed:
            cloth._apply_frozen(run,only=obj)
        run.fasteners={key:link for solver in run.solvers.values() for key,link in getattr(solver,'fasteners',{}).items()}
        supported=cloth._supported_pieces(run.groups,run.solvers) if run.pin_bindings else ()
        run.trust=seam_assembly.Trust(initial,groups,supported)
        run.layer_contacts=panel_contacts.Contacts(run)
        return pending
    except Exception:
        pending.discard()
        raise
