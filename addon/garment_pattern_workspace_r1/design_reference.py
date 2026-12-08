"""Packed design references. Image coordinates start at upper left; region pixels at lower left."""

from array import array
import hashlib
import json
import math
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector

from . import api, workspace


KEY = 'gpw_design_references_v1'
OWNER = 'gpw_design_image_v1'


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}须为非空文字。')
    return value.strip()


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('请使用有限的数值。')
    return float(value)


def _point(value, n=2):
    if not isinstance(value, (list, tuple, Vector, Quaternion)) or len(value) != n:
        raise ValueError(f'需要 {n} 个有限坐标。')
    return [_number(v) for v in value]


def read(scene):
    """Detached, serializable authoring records. Old scenes default to an empty library."""
    data = scene.get(KEY)
    if data is None:
        return {'schema': 1, 'revision': 0, 'active_id': None, 'references': {}}
    result = json.loads(data)
    if result.get('schema') != 1 or not isinstance(result.get('references'), dict):
        raise ValueError('此设计参照数据版本不受支持。')
    return result


def _guard(scene, actor, expected_revision=None):
    if actor not in ('ui','agent') or (actor == 'agent' and api.is_edit_locked(scene)):
        raise ValueError('请先结束人工编辑，再由代理修改设计参照。')
    doc = read(scene)
    if expected_revision is not None and expected_revision != doc['revision']:
        raise ValueError('设计参照已更新，请重新读取后再修改。')
    return doc


def _record(doc, ref_id):
    if not isinstance(ref_id, str) or ref_id not in doc['references']:
        raise ValueError('找不到指定的设计参照，请重新选择。')
    return doc['references'][ref_id]


def _write(scene, doc, label):
    if doc == read(scene):
        return
    doc['revision'] += 1
    scene[KEY] = _json(doc)
    scene.update_tag()
    if bpy.context.preferences.edit.use_global_undo and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · ' + label)
    if not bpy.app.background:
        api._redraw(scene)


def _pixels(image):
    buffer = array('f', [0.]) * len(image.pixels)
    image.pixels.foreach_get(buffer)
    return _sha(memoryview(buffer))


def _validate_image(image, record, *, verify=False):
    if image is None or image.get(OWNER) != record['sha256'] or image.packed_file is None:
        raise ValueError('设计图的打包图像已丢失或被替换，请重新导入。')
    if (list(image.size) != [record['width'],record['height']] or image.is_dirty
            or image.colorspace_settings.name != record['color_space'] or image.alpha_mode != record['alpha_mode']):
        raise ValueError('原图的像素、尺寸或颜色设置已变更，请另建参照。')
    if verify and (_sha(image.packed_file.data) != record['sha256'] or _pixels(image) != record['pixel_sha256']):
        raise ValueError('原图的打包内容或像素指纹不一致，请重新检查。')
    return image


def _image(record, *, verify=False):
    image = bpy.data.images.get(record['image_name'])
    if image is not None and image.get(OWNER) == record['sha256']:
        return _validate_image(image, record, verify=verify)
    for candidate in bpy.data.images:
        if candidate.get(OWNER) == record['sha256'] and candidate.packed_file:
            try:
                return _validate_image(candidate,record,verify=verify)
            except ValueError:
                continue
    raise ValueError('找不到匹配原始像素和颜色设置的已打包设计图。')


def get_image(scene, ref_id, *, verify=False):
    return _image(_record(read(scene),ref_id), verify=verify)


def import_image(scene, path, *, ref_id=None, name=None, actor='agent', expected_revision=None):
    """Repeated imports with the same identity are idempotent. Explicit IDs may share one image."""
    doc = _guard(scene,actor,expected_revision)
    if not isinstance(path,(Path,str)):
        raise ValueError('请选择一个本地设计图文件。')
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError('找不到本地设计图文件。')
    title = _text(source.stem if name is None else name,'设计图名称')
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    key = _text(ref_id,'参照 ID') if ref_id is not None else 'ref-' + uuid5(NAMESPACE_URL,digest+'|'+title).hex
    previous = doc['references'].get(key)
    if previous:
        if previous['sha256'] != digest or previous['name'] != title:
            raise ValueError('此参照 ID 已用于其他图像或名称，请另用 ID。')
        _image(previous,verify=True)
        doc['active_id'] = key
        _write(scene,doc,'选择设计参照')
        return previous
    image = next((im for im in bpy.data.images if im.get(OWNER) == digest and im.packed_file and not im.is_dirty
                  and im.colorspace_settings.name==im.get('gpw_design_color_space')
                  and im.alpha_mode==im.get('gpw_design_alpha_mode')),None)
    created = image is None
    try:
        if created:
            image = bpy.data.images.load(str(source),check_existing=False)
            if image.source != 'FILE' or not all(image.size):
                raise ValueError('请选择可解码的单帧静态图像。')
            image.pack()
            image.name = '打板参照 · ' + title
            image[OWNER] = digest
            image['gpw_design_color_space'] = image.colorspace_settings.name
            image['gpw_design_alpha_mode'] = image.alpha_mode
            image.use_fake_user = True
            image.filepath_raw = '//' + source.name
        if not image.packed_file or _sha(image.packed_file.data) != digest:
            raise ValueError('所选文件在导入中改变或打包失败，请重试。')
        width,height = image.size
        record = dict(id=key,name=title,image_name=image.name,source_filename=source.name,
                      width=width,height=height,sha256=digest,pixel_sha256=_pixels(image),
                      color_space=image.colorspace_settings.name,alpha_mode=image.alpha_mode,
                      view=None,transform=None,alignment=None,measurements={},mode='OVERLAY',opacity=.5)
        doc['references'][key] = record
        doc['active_id'] = key
        _write(scene,doc,'导入设计参照')
    except Exception as error:
        if created and image is not None:
            bpy.data.images.remove(image)
        if isinstance(error,RuntimeError):
            raise ValueError('无法解码或打包所选设计图。') from error
        raise
    return record


def select(scene, ref_id, *, actor='agent', expected_revision=None):
    doc = _guard(scene,actor,expected_revision)
    record = _record(doc,ref_id)
    doc['active_id'] = ref_id
    _write(scene,doc,'选择设计参照')
    return record


def set_display(scene, ref_id, *, mode=None, opacity=None, actor='agent', expected_revision=None):
    doc = _guard(scene,actor,expected_revision)
    record = _record(doc,ref_id)
    if mode is not None:
        if mode not in ('ORIGINAL','CURRENT','OVERLAY'):
            raise ValueError('请选择原图、当前或叠看。')
        record['mode'] = mode
    if opacity is not None:
        value = _number(opacity)
        if not 0 <= value <= 1:
            raise ValueError('叠看透明度须在 0 至 1 之间。')
        record['opacity'] = value
    _write(scene,doc,'设计图显示')
    return record


def _view(context):
    if workspace.role(context) != '3D':
        raise ValueError('请在服装打板的右侧三维视图操作。')
    area = context.area
    region = next((r for r in area.regions if r.type == 'WINDOW'),None)
    if region is None or region.width < 2 or region.height < 2:
        raise ValueError('右窗尚未就绪，请展开视图后重试。')
    return area.spaces.active, area.spaces.active.region_3d, region


def _camera(context, space):
    return space.camera if space.use_local_camera else context.scene.camera


def _camera_state(context, camera):
    if camera is None or camera.type != 'CAMERA':
        raise ValueError('此相机视图没有有效相机，请恢复普通视图后重试。')
    obj = camera.evaluated_get(context.evaluated_depsgraph_get())
    data = obj.data
    if data.type not in ('PERSP','ORTHO'):
        raise ValueError('请使用透视或正交相机。')
    render = context.scene.render
    return dict(name=camera.name, matrix=[list(row) for row in obj.matrix_world], type=data.type,
                lens=data.lens, shift=[data.shift_x,data.shift_y], scale=data.ortho_scale,
                sensor=[data.sensor_width,data.sensor_height], sensor_fit=data.sensor_fit,
                aspect=[render.resolution_x*render.pixel_aspect_x,render.resolution_y*render.pixel_aspect_y])


def capture_view(context):
    space, view, _ = _view(context)
    scene = context.scene
    return dict(projection=view.view_perspective,rotation=list(view.view_rotation),
                target=list(view.view_location),distance=view.view_distance,lens=space.lens,
                clip=[space.clip_start,space.clip_end], frame=scene.frame_current,subframe=scene.frame_subframe,
                camera=_camera_state(context,_camera(context,space)) if view.view_perspective == 'CAMERA' else None,
                camera_zoom=view.view_camera_zoom,camera_offset=list(view.view_camera_offset),
                camera_roll=view.view_camera_roll,flip_x=view.use_view_flip_x)


def _close(a,b):
    if isinstance(a,(float,int)) and isinstance(b,(float,int)):
        return math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-6)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(_close(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_close(a[k],b[k]) for k in a)
    return a == b


def view_matches(context, view):
    if not view:
        return False
    current = capture_view(context)
    if view['projection'] != 'CAMERA':
        for key in ('camera_zoom','camera_offset','camera_roll'):
            current[key] = view[key]
    else:
        for key in ('rotation','target','distance'):
            current[key] = view[key]
    # q and -q describe exactly the same orientation.
    if Quaternion(current['rotation']).dot(Quaternion(view['rotation'])) < 0:
        current['rotation'] = [-x for x in current['rotation']]
    return _close(current,view)


def restore_view(context, view, *, actor='agent'):
    _guard(context.scene,actor)
    space, rv, _ = _view(context)
    if not isinstance(view,dict) or view.get('projection') not in ('PERSP','ORTHO','CAMERA'):
        raise ValueError('此参照还没有可恢复的有效视角。')
    rotation, target = _point(view['rotation'],4),_point(view['target'],3)
    distance,lens = _number(view['distance']),_number(view['lens'])
    near,far = _point(view['clip'])
    frame, subframe = view['frame'], _number(view['subframe'])
    zoom, offset = _number(view['camera_zoom']), _point(view['camera_offset'])
    roll = _number(view['camera_roll'])
    if (abs(sum(x*x for x in rotation)-1.) > 1e-4 or distance<=0 or lens<=0 or not 0 < near < far
            or not isinstance(frame,int) or isinstance(frame,bool) or not 0 <= subframe < 1.):
        raise ValueError('保存的视角参数无效。')
    scene = context.scene
    camera = None
    if view['projection'] == 'CAMERA':
        camera = scene.objects.get(view['camera']['name'])
        if camera is None or camera.type != 'CAMERA':
            raise ValueError('保存的取景相机已移除，请重新记录视角。')
    prior_frame = (scene.frame_current,scene.frame_subframe)
    if prior_frame != (frame,subframe):
        scene.frame_set(frame,subframe=subframe)
    if camera:
        try:
            if not _close(_camera_state(context,camera),view['camera']):
                raise ValueError('取景相机或画幅已改变，请重新记录视角。')
        except Exception:
            if prior_frame != (frame,subframe):
                scene.frame_set(prior_frame[0],subframe=prior_frame[1])
            raise
        if _camera(context,space) != camera:
            space.use_local_camera = True
            space.camera = camera
    space.lens = lens
    space.clip_end,space.clip_start = far,near
    rv.view_rotation,rv.view_location,rv.view_distance = rotation,target,distance
    rv.view_camera_offset,rv.view_camera_zoom = offset,zoom
    rv.view_camera_roll,rv.use_view_flip_x = roll,bool(view['flip_x'])
    rv.view_perspective = view['projection']
    if not bpy.app.background:
        rv.update()
    context.area.tag_redraw()


def _origin(context,view):
    if view['projection'] != 'CAMERA':
        return list(view['target'])
    space, _, _ = _view(context)
    camera = _camera(context,space).evaluated_get(context.evaluated_depsgraph_get())
    return list(camera.matrix_world @ Vector((0.,0.,-max(.1,view['distance']))))


def _basis(context, transform):
    space, rv, region = _view(context)
    if rv.use_view_flip_x:
        raise ValueError('当前视图已水平翻转，请先解除视图翻转再进行设计图对齐。')
    origin = Vector(transform['plane_origin_world'])
    if bpy.app.background and rv.view_perspective != 'CAMERA':
        # Blender has no GL draw context in -b; calling RegionView3D.update()
        # here causes a native crash. The free viewport uses a 36 mm sensor and
        # 2x viewport zoom. Its longest region dimension fixes the projection.
        camera_local = rv.view_rotation.inverted() @ (origin-rv.view_location)
        depth = rv.view_distance-camera_local.z if rv.view_perspective=='PERSP' else rv.view_distance
        if depth <= 1e-8:
            raise ValueError('参照平面在当前视角不可见，请恢复已存视角。')
        scale=max(region.width,region.height)*space.lens/(72.*depth)
        return Vector((region.width/2+scale*camera_local.x,region.height/2+scale*camera_local.y)),scale
    if bpy.app.background:
        # The same zoom, sensor fit and viewport frame as
        # BKE_camera_params_from_view3d / BKE_camera_params_compute_viewplane in Blender 5.3.
        obj = _camera(context,space)
        if obj is None or obj.type!='CAMERA':
            raise ValueError('未找到取景相机。')
        camera=obj.evaluated_get(context.evaluated_depsgraph_get())
        data=camera.data
        local=camera.matrix_world.normalized().inverted_safe() @ origin
        render=context.scene.render
        aspect=(render.resolution_y*render.pixel_aspect_y)/(render.resolution_x*render.pixel_aspect_x)
        w,h=region.width,region.height
        frame_width=min(w,h/aspect)
        vertical=data.sensor_fit=='VERTICAL' or (data.sensor_fit=='AUTO' and aspect>1.)
        frame_size=frame_width*aspect if vertical else frame_width
        zoom=(math.sqrt(2)+rv.view_camera_zoom/50.)**2/4.
        scale=frame_size*zoom
        if data.type=='ORTHO':
            scale/=data.ortho_scale
        elif data.type=='PERSP' and local.z < -1e-8:
            sensor=data.sensor_height if data.sensor_fit=='VERTICAL' else data.sensor_width
            scale*=data.lens/(sensor*-local.z)
        else:
            raise ValueError('参照平面不在有效的正交或透视相机取景范围内。')
        off=rv.view_camera_offset
        shift=complex(frame_size*data.shift_x+2*w*off[0],frame_size*data.shift_y+2*h*off[1])*zoom
        roll=complex(math.cos(rv.view_camera_roll),math.sin(rv.view_camera_roll))
        xy=roll*(scale*complex(local.x,local.y)-shift)
        return Vector((w/2+xy.real,h/2+xy.imag)),scale
    right = rv.view_matrix.inverted_safe().to_3x3().col[0].normalized()
    pixel = location_3d_to_region_2d(region,rv,origin)
    end = location_3d_to_region_2d(region,rv,origin + right)
    if pixel is None or end is None or (end-pixel).length < 1e-7:
        raise ValueError('参照平面在当前视角不可见，请恢复已存视角。')
    return pixel,(end-pixel).length


def _xy(transform, image_px):
    x,y = _point(image_px)
    a,b = transform['x_axis']
    u,v = transform['origin']
    return [u+a*x+b*y,v+b*x-a*y]


def _screen(context,transform,image_px):
    anchor,scale = _basis(context,transform)
    u,v = _xy(transform,image_px)
    return [anchor.x+u*scale,anchor.y+v*scale]


def _inverse(context,transform,pixel):
    anchor,scale = _basis(context,transform)
    x,y = _point(pixel)
    ox,oy = transform['origin']
    du,dv = (x-anchor.x)/scale-ox,(y-anchor.y)/scale-oy
    a,b = transform['x_axis']
    den = a*a+b*b
    return [(du*a+dv*b)/den,(du*b-dv*a)/den]


def _mapping(record):
    if record['transform'] is None:
        raise ValueError('请先在右窗放置此设计图。')
    return record['transform']


def image_to_screen(context,ref_id,image_xy):
    return _screen(context,_mapping(_record(read(context.scene),ref_id)),image_xy)


def screen_to_image(context,ref_id,screen_xy):
    return _inverse(context,_mapping(_record(read(context.scene),ref_id)),screen_xy)


def _source(record,point):
    x,y = _point(point)
    if not (0 <= x <= record['width'] and 0 <= y <= record['height']):
        raise ValueError('设计标点超出原图像素范围。')
    return [x,y]


def _solve(context,record,source,target,view):
    if not isinstance(source,(list,tuple)) or not isinstance(target,(list,tuple)) or len(source)!=2 or len(target)!=2:
        raise ValueError('请各给出两个有序对应点。')
    ia,ib = (_source(record,p) for p in source)
    sa,sb = (_point(p) for p in target)
    vec = complex(ib[0]-ia[0],ia[1]-ib[1])
    dest = complex(sb[0]-sa[0],sb[1]-sa[1])
    if abs(vec)<1e-7 or abs(dest)<1e-7:
        raise ValueError('两点距离为零或过小，请重选相隔清楚的两个点。')
    transform = dict(plane_origin_world=_origin(context,view))
    anchor,scale = _basis(context,transform)
    axis = dest / vec / scale
    start = complex(sa[0]-anchor.x,sa[1]-anchor.y)/scale - axis*complex(ia[0],-ia[1])
    transform.update(origin=[start.real,start.imag], x_axis=[axis.real,axis.imag])
    _json(transform)
    return transform


def initialize(context,ref_id,*,actor='agent',expected_revision=None):
    doc = _guard(context.scene,actor,expected_revision)
    rec = _record(doc,ref_id)
    _image(rec)
    if rec['transform'] is not None:
        return rec
    _,_,region = _view(context)
    w,h = rec['width'],rec['height']
    s = .8*min(region.width/w,region.height/h)
    x,y = (region.width-w*s)/2,(region.height+h*s)/2
    rec['view'] = capture_view(context)
    rec['transform'] = _solve(context,rec,[(0,0),(w,0)],[(x,y),(x+w*s,y)],rec['view'])
    _write(context.scene,doc,'放置设计图')
    return rec


def align(context,ref_id,image_points,screen_points,*,actor='agent',expected_revision=None):
    doc = _guard(context.scene,actor,expected_revision)
    rec = _record(doc,ref_id)
    _image(rec)
    view = capture_view(context)
    transform = _solve(context,rec,image_points,screen_points,view)
    rec.update(view=view,transform=transform,alignment={'image_px':[_point(p) for p in image_points],
                                                        'plane_points':[_xy(transform,p) for p in image_points]})
    _write(context.scene,doc,'双点对齐设计参照')
    return rec


def save_view(context,ref_id,*,actor='agent',expected_revision=None):
    doc = _guard(context.scene,actor,expected_revision)
    rec = _record(doc,ref_id)
    prior = _mapping(rec)
    if view_matches(context,rec['view']):
        return rec
    src = [(0,0),(rec['width'],0)]
    dst = [_screen(context,prior,p) for p in src]
    view = capture_view(context)
    transform = _solve(context,rec,src,dst,view)
    rec.update(view=view,transform=transform)
    if rec['alignment']:
        rec['alignment']['plane_points'] = [_xy(transform,p) for p in rec['alignment']['image_px']]
    _write(context.scene,doc,'保存设计对照视角')
    return rec


def set_transform(context,ref_id,*,offset_px=(0,0),scale=1.,rotation_deg=0.,pivot_px=None,
                  operation_id=None,actor='agent',expected_revision=None):
    """Apply a relative edit. Supplying an operation ID permits safe command retries."""
    doc = _guard(context.scene,actor)
    rec = _record(doc,ref_id)
    _image(rec)
    prior = _mapping(rec)
    shift,ratio,angle = _point(offset_px),_number(scale),math.radians(_number(rotation_deg))
    if ratio <= 0:
        raise ValueError('缩放须大于零，不能翻转或压扁设计图。')
    supplied_pivot = _point(pivot_px) if pivot_px is not None else None
    if operation_id is not None:
        key = _text(operation_id,'调整操作 ID')
        intent = _sha(_json([shift,ratio,angle,supplied_pivot]).encode())
        receipts = rec.setdefault('transform_receipts',{})
        if key in receipts:
            if receipts[key]!=intent:
                raise ValueError('此调整 ID 已用于另一项操作，请另用 ID。')
            return rec
        receipts[key] = intent
    if expected_revision is not None and doc['revision']!=expected_revision:
        raise ValueError('设计参照已更新，请重新读取后再修改。')
    if not view_matches(context,rec['view']):
        raise ValueError('视角已改变，请先恢复或保存当前视角，再调整原图。')
    pivot = supplied_pivot if supplied_pivot is not None else _screen(context,prior,[rec['width']/2,rec['height']/2])
    if ratio==1 and angle==0 and shift==[0.,0.]:
        _write(context.scene,doc,'记录设计图调整')
        return rec
    spin = ratio*complex(math.cos(angle),math.sin(angle))
    center = complex(*pivot)
    src = [(0,0),(rec['width'],0)]
    dst = []
    for p in src:
        moved = (complex(*_screen(context,prior,p))-center)*spin + center + complex(*shift)
        dst.append([moved.real,moved.imag])
    rec.update(transform=_solve(context,rec,src,dst,rec['view']),alignment=None)
    _write(context.scene,doc,'调整设计图位置与比例')
    return rec


def measure(context,ref_id,image_xy,screen_xy,*,name=None,replace=False,actor='agent',expected_revision=None):
    doc = read(context.scene) if name is None else _guard(context.scene,actor,expected_revision)
    rec = _record(doc,ref_id)
    _image(rec)
    transform = _mapping(rec)
    if not view_matches(context,rec['view']):
        raise ValueError('视角已改变，请先恢复已存视角或重新对齐。')
    point = _source(rec,image_xy)
    observed = _inverse(context,transform,screen_xy)
    delta = [o-p for o,p in zip(observed,point)]
    distance = math.hypot(*delta)
    result = dict(image_px=point,observed_image_px=observed,delta_px=delta,distance_px=distance,
                  height_fraction=distance/rec['height'],height_percent=100*distance/rec['height'],
                  frame=rec['view']['frame'],registration_sha256=_sha(_json([rec['view'],transform]).encode()))
    if name is not None:
        name = _text(name,'量测名称')
        before = rec['measurements'].get(name)
        if before is not None and before!=result and not replace:
            raise ValueError('已有同名复量，请另取名称或明确替换。')
        rec['measurements'][name] = result
        _write(context.scene,doc,'保存原图像素复量')
    return result
