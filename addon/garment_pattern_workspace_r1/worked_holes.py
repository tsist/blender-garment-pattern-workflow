"""Material-space boundary and paired shores of an explicitly cut buttonhole."""
from math import ceil, cos, hypot, pi, radians, sin

TIP_RADIUS = .030  # Relative to the full length of the paper opening.

def _local(center, angle, u, v):
    a = radians(angle)
    return (center[0]+u*cos(a)-v*sin(a), center[1]+u*sin(a)+v*cos(a))

def shores(record):
    if not record.get('worked'):
        return (tuple(record['xy']),)
    # The center is air. Sample outside the two embroidered lips, on cloth.
    return tuple(_local(record['xy'],record['angle_deg'],0.,s*record['size_mm']*.047)
                 for s in (-1,1))

def polygon(center, angle, length, spacing):
    radius = length*TIP_RADIUS
    half = length/2.-radius
    steps = max(2,2*ceil(half/spacing))
    local = [(-half+2*half*i/steps,-radius) for i in range(steps)]
    local += [(half+radius*cos(-pi/2+pi*i/4),radius*sin(-pi/2+pi*i/4)) for i in range(4)]
    local += [(half-2*half*i/steps,radius) for i in range(steps)]
    local += [(-half+radius*cos(pi/2+pi*i/4),radius*sin(pi/2+pi*i/4)) for i in range(4)]
    return [_local(center,angle,u,v) for u,v in local]

def inside(p, poly):
    return all((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])>=-1e-9
               for a,b in zip(poly,poly[1:]+poly[:1]))


def opening_at(piece, xy, *, exclude=None):
    """Return the opening under a paper point. The cut edge still carries material."""
    for key, center, angle, length in piece.get('worked_holes', ()):
        if key == exclude:
            continue
        if abs(xy[0] - center[0]) > length / 2 or abs(xy[1] - center[1]) > length / 2:
            continue
        # Subdividing the straight lips at finer mesh settings does not change this boundary.
        outline = polygon(center, angle, length, length)
        for a, b in zip(outline, outline[1:] + outline[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if dx * (xy[1] - a[1]) - dy * (xy[0] - a[0]) <= 1e-6 * hypot(dx, dy):
                break
        else:
            return key
    return None

