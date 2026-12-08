"""Headless worker entry. The private parent pipe closes when the owning Blender exits."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback


def main():
    sys.dont_write_bytecode = True
    import bpy
    root_arg, package_arg, name = sys.argv[sys.argv.index('--')+1:]
    root, package = Path(root_arg), Path(package_arg)
    sys.path.insert(0, str(package.parent))
    import garment_pattern_workspace_r1 as addon
    from garment_pattern_workspace_r1 import async_state, coupled_step, live_cloth as cloth
    try:
        bpy.ops.wm.open_mainfile(filepath=str(root/'scene.blend'), load_ui=False, use_scripts=False)
        scene = bpy.data.scenes[name]
        bpy.context.window.scene = scene
        addon.register()
        for line in sys.stdin.buffer:
            ticket = line.strip().decode('ascii')
            if len(ticket) != 32 or not all(c in '0123456789abcdef' for c in ticket):
                raise ValueError('工作进程收到无效请求')
            begin = perf_counter()
            receipt = dict(ticket=ticket)
            try:
                state = async_state.read(root/'request.npz')
                run = cloth._session(scene)
                if run is None:
                    pose=state.get('animated_pose',{})
                    neutral=pose.get('neutral') if scene.gpw_place.reference and pose.get('source')==scene.gpw_place.reference.name else None
                    from garment_pattern_workspace_r1.animated_tryon import at_frame
                    with at_frame(scene,neutral):
                        cloth.start(scene, engine='cpu_reference')
                    run=cloth._session(scene)
                released = set(state['released'])
                if not run.released_pins.issubset(released):
                    cloth.start(scene, engine='cpu_reference')
                    run = cloth._session(scene)
                protocol = coupled_step if 'groups' in state else async_state
                if 'animated_pose' in state:
                    from garment_pattern_workspace_r1 import motion_worker
                    protocol=motion_worker
                if protocol is not coupled_step and released != run.released_pins:
                    cloth.pause(scene)
                    cloth.release_pins(scene, released-run.released_pins)
                    cloth.resume(scene)
                protocol.install(run, state, child=True)
                cloth.step(scene)
                if run.frame != state['frame'] + 1:
                    raise ValueError('独立进程未提交完整的连续帧')
                async_state.write(root/'answer.npz', protocol.capture(run))
                receipt['seconds'] = perf_counter()-begin
            except Exception as exc:
                receipt.update(error=str(exc), code=getattr(exc, 'code', 'SOLVER'),
                               retry_frame=getattr(exc, 'retry_frame', None),
                               seams=getattr(exc, 'seam_ids', ()), avatar_issue=cloth.avatar_issue(scene))
                traceback.print_exc()
            temp = root/'receipt.part'
            temp.write_text(json.dumps(receipt, ensure_ascii=False), 'utf8')
            os.replace(temp, root/'receipt.json')
    except Exception as exc:
        (root/'startup-error.txt').write_text(str(exc), 'utf8')
        raise


if __name__ == '__main__':
    main()
