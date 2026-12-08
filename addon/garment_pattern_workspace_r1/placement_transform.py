"""Viewport math and typed numbers for three-dimensional placement."""

from math import atan2, degrees, isfinite, radians

from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_location_3d
from mathutils import Euler, Quaternion, Vector


WORLD_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def typed_number(event, current, selected=False):
    """Return the changed numeric buffer or None for a nonnumeric event."""
    kind = event.type
    if kind == "BACK_SPACE":
        return "" if selected else current[:-1]
    if event.ctrl or event.alt or event.oskey:
        return None
    char = event.unicode
    if not char:
        if kind.startswith("NUMPAD_") and kind[-1:] in "0123456789":
            char = kind[-1]
        else:
            char = {"ZERO": "0", "ONE": "1", "TWO": "2", "THREE": "3", "FOUR": "4",
                    "FIVE": "5", "SIX": "6", "SEVEN": "7", "EIGHT": "8", "NINE": "9",
                    "PERIOD": ".", "NUMPAD_PERIOD": ".", "MINUS": "-", "NUMPAD_MINUS": "-",
                    "EQUAL": "+", "NUMPAD_PLUS": "+"}.get(kind, "")
    if len(char) != 1 or char not in "0123456789.+-":
        return None
    base = "" if selected else current
    if char in "+-":
        return char + base.lstrip("+-")
    if len(base) >= 18 or (char == "." and "." in base):
        return base
    return base + char


def value_of(text):
    if text in {"", "+", "-", ".", "+.", "-."}:
        raise ValueError("请输入完整的数值。")
    value = float(text)
    if not isfinite(value):
        raise ValueError("输入必须是有限数值。")
    return value


def rotate_pose(rotation, axis, angle):
    original = Euler(tuple(radians(component) for component in rotation), "XYZ")
    transformed = (Quaternion(axis, angle) @ original.to_quaternion()).to_euler("XYZ", original)
    return [degrees(component) for component in transformed]


def axis_motion(region, view, start, current, origin, axis):
    """Project cursor travel onto a 50 mm world-axis segment."""
    end = location_3d_to_region_2d(region, view, origin + 0.05 * axis)
    start_projection = location_3d_to_region_2d(region, view, origin)
    screen_axis = end - start_projection if end is not None and start_projection is not None else Vector((0, 0))
    delta = current - start
    if screen_axis.length_squared > 4:
        return 50.0 * delta.dot(screen_axis) / screen_axis.length_squared
    # An axis viewed end-on is driven vertically, at the local viewport scale.
    vertical = region_2d_to_location_3d(region, view, start + Vector((0, delta.y)), origin)
    initial = region_2d_to_location_3d(region, view, start, origin)
    distance = (vertical - initial).length * 1000
    return distance if delta.y >= 0 else -distance


def mouse_angle(start, current, center, axis, normal):
    a, b = start - center, current - center
    facing = axis.dot(normal)
    if a.length > 8 and abs(facing) >= 0.25:
        angle = atan2(a.x * b.y - a.y * b.x, a.dot(b))
        return angle if facing >= 0 else -angle
    return radians(current.x - start.x)
