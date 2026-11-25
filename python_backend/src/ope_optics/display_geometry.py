"""Display-only envelopes between declared optical interfaces.

The optical surface vertices are evaluated by the existing surface operator.
Connecting their clear-aperture rims describes an optical envelope, not an
unknown mechanical barrel, bevel or a new ray-intersection boundary.
"""
import numpy as np


def outer_ring(mesh):
    """Use mesh metadata, rather than assuming a particular tessellation size."""
    count = int(mesh.get('segments', 0)) + 1
    positions = mesh.get('positions_mm', [])
    if count < 4 or len(positions) < count:
        return None
    ring = np.asarray(positions[-count:], dtype=float)
    if ring.shape != (count, 3) or not np.all(np.isfinite(ring)):
        return None
    return ring


def native_medium_envelopes(model, stages):
    """Connect successive material-changing faces with the same intervening ID.

    Cemented interfaces terminate one material and begin the next. A passive
    reference/phase/stop inside one medium does not turn it into two glasses.
    Open-ended, interrupted or inconsistent material regions are left open.
    """
    enabled = [e for e in model['elements'] if e['enabled']]
    by_id = {s['id']: s for s in stages}
    ambient = model['environment']['medium_id']
    bodies = []
    for index, front in enumerate(enabled):
        if front['type'] != 'interface':
            continue
        action = front['parameters']['interaction']
        medium = action['medium_after']
        if action['kind'] != 'refract' or medium == ambient or medium == action['medium_before']:
            continue
        back = None
        for candidate in enabled[index + 1:]:
            if candidate['type'] != 'interface':
                break
            next_action = candidate['parameters']['interaction']
            if next_action['medium_before'] != medium:
                break
            if (next_action['kind'] == 'refract' and next_action['medium_after'] != medium) or (
                    next_action['kind'] == 'mirror' and not next_action.get('virtual_propagation')):
                back = candidate
                break
            if next_action['medium_after'] != medium or next_action['kind'] not in ('plane', 'reference', 'phase', 'stop', 'refract'):
                break
        if back is None:
            continue
        separation = np.dot(np.asarray(back['position_mm']) - np.asarray(front['position_mm']), by_id[front['id']]['f']['n'])
        if separation <= 0:
            # A virtual/negative thickness is not evidence of a glass volume.
            continue
        a = by_id[front['id']].get('mesh')
        b = by_id[back['id']].get('mesh')
        if not a or not b:
            continue
        ring_a, ring_b = outer_ring(a), outer_ring(b)
        if ring_a is None or ring_b is None or ring_a.shape != ring_b.shape:
            continue
        triangles = []
        for p, q, r, s in zip(ring_a[:-1], ring_b[:-1], ring_b[1:], ring_a[1:]):
            triangles.extend((p.tolist(), q.tolist(), r.tolist(), p.tolist(), r.tolist(), s.tolist()))
        # Four generatrices make the optical envelope legible from oblique views.
        n = len(ring_a) - 1
        edges = [[ring_a[i].tolist(), ring_b[i].tolist()] for i in sorted({round(k * n / 4) % n for k in range(4)})]
        bodies.append(dict(id=front['id'] + '__' + back['id'], front_id=front['id'], back_id=back['id'],
                           medium_id=medium, material_name=model['media'][medium]['name'],
                           triangles_mm=triangles, outlines_mm=edges, display_only=True,
                           boundary_definition='clear-aperture-envelope; side connections are display-only, not mechanical or tracing surfaces'))
    return bodies
