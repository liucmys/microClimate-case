#!/usr/bin/env python3
"""
Fix buildings polyMesh face vertex ordering after voxel split.
Ensures geometric face normal points from owner to neighbor for all internal faces.

Usage:
    python3 fix_buildings_face_orientation.py [case_dir]
"""

import os, gzip, re, sys, shutil
import numpy as np


def read_any(path):
    if not path:
        return None
    if path.endswith('.gz'):
        with gzip.open(path, 'rt') as f:
            return f.read()
    else:
        with open(path, 'r') as f:
            return f.read()


def _find_foam_divider(content):
    """Find the FoamFile divider line '// * ... * //' with flexible star count."""
    m = re.search(r'^//\s*(\*\s*)+\*+\s*//', content, re.MULTILINE)
    if not m:
        return -1, -1
    start = m.start()
    end = content.find('\n', m.end())
    if end < 0:
        end = len(content)
    return start, end


def strip_header(content):
    start, end = _find_foam_divider(content)
    if start < 0:
        return content
    return content[end:].strip()


def get_header(content):
    start, end = _find_foam_divider(content)
    if start < 0:
        return ''
    return content[:end + 1]


def parse_points(content):
    body = strip_header(content)
    pts = []
    for line in body.split('\n'):
        line = line.strip()
        if line in ('(', ')', '') or re.match(r'^\d+$', line):
            continue
        if line.startswith('(') and line.endswith(')'):
            parts = line[1:-1].strip().split()
            if len(parts) == 3:
                pts.append(np.array([float(x) for x in parts]))
    return pts


def parse_faces_raw(content):
    body = strip_header(content)
    faces = []
    for line in body.split('\n'):
        line = line.strip()
        if line in ('(', ')', '') or re.match(r'^\d+$', line):
            continue
        m = re.match(r'^(\d+)\(([^)]*)\)$', line)
        if m:
            s = m.group(2).strip()
            faces.append([int(x) for x in s.split()] if s else [])
    return faces


def parse_owner(content):
    body = strip_header(content)
    tokens = body.replace('(', '').replace(')', '').split()
    owners = [int(t) for t in tokens if t.lstrip('-').isdigit()]
    return owners[1:]


def face_center(face_indices, points):
    c = np.array([0., 0., 0.])
    for i in face_indices:
        c += points[i]
    return c / len(face_indices)


def geometric_normal(face_indices, points):
    verts = [points[i] for i in face_indices]
    nv = len(verts)
    if nv < 3:
        return np.array([0., 0., 0.])
    normal = np.array([0., 0., 0.])
    for i in range(nv):
        j = (i + 1) % nv
        normal[0] += (verts[i][1] - verts[j][1]) * (verts[i][2] + verts[j][2])
        normal[1] += (verts[i][2] - verts[j][2]) * (verts[i][0] + verts[j][0])
        normal[2] += (verts[i][0] - verts[j][0]) * (verts[i][1] + verts[j][1])
    return normal


def find_file(base_dir, name):
    for ext in ['', '.gz']:
        p = os.path.join(base_dir, name + ext)
        if os.path.exists(p):
            return p
    return None


def format_face_line(indices):
    return f"{len(indices)}({' '.join(str(i) for i in indices)})"


def write_gz(path, header, body):
    """Write OpenFOAM file with gzip compression."""
    content = header + "\n\n" + body + "\n"
    with gzip.open(path, 'wt') as f:
        f.write(content)


def main():
    case_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    region = 'buildings'

    mesh_dir = os.path.join(case_dir, 'constant', region, 'polyMesh')
    if not os.path.isdir(mesh_dir):
        print(f"ERROR: {mesh_dir} not found")
        sys.exit(1)

    faces_path = find_file(mesh_dir, 'faces')
    if not faces_path:
        print("ERROR: faces file not found")
        sys.exit(1)

    points = parse_points(read_any(find_file(mesh_dir, 'points')))
    faces = parse_faces_raw(read_any(faces_path))
    header = get_header(read_any(faces_path))
    boundary_content = read_any(find_file(mesh_dir, 'boundary'))
    owner = parse_owner(read_any(find_file(mesh_dir, 'owner')))
    neighbour = parse_owner(read_any(find_file(mesh_dir, 'neighbour')))

    print(f"  buildings mesh: {len(points)} pts, {len(faces)} faces, "
          f"{max(max(owner), max(neighbour)) + 1} cells")

    sfs = [int(m.group(1)) for m in re.finditer(r'startFace\s+(\d+)', boundary_content)]
    n_internal = min(sfs) if sfs else len(faces)

    # Compute cell centers
    ncells = max(max(owner), max(neighbour)) + 1
    cell_face_centers = [[] for _ in range(ncells)]
    for fi in range(len(faces)):
        fc = face_center(faces[fi], points)
        cell_face_centers[owner[fi]].append(fc)
        if fi < len(neighbour):
            cell_face_centers[neighbour[fi]].append(fc)
    cell_centers = np.array([
        np.mean(pts, axis=0) if pts else np.array([0., 0., 0.])
        for pts in cell_face_centers
    ])

    # Fix flipped internal faces
    fixed_count = 0
    for fi in range(n_internal):
        o = owner[fi]
        n = neighbour[fi]
        gn = geometric_normal(faces[fi], points)
        d = cell_centers[n] - cell_centers[o]
        if np.dot(gn, d) < -1e-12:
            faces[fi] = list(reversed(faces[fi]))
            fixed_count += 1

    print(f"  flipped faces fixed: {fixed_count}/{n_internal} "
          f"({fixed_count / n_internal * 100:.1f}%)")

    # Write fixed faces (always gzipped)
    nfaces = len(faces)
    body = "\n".join([str(nfaces), "("] + [format_face_line(f) for f in faces] + [")"])
    out_path = os.path.join(mesh_dir, 'faces.gz')

    # Backup
    if not os.path.exists(faces_path + '.bak'):
        shutil.copy2(faces_path, faces_path + '.bak')

    write_gz(out_path, header, body)
    print(f"  written: {out_path}")

    # Remove uncompressed version if it exists (avoid conflicts)
    uncompressed = os.path.join(mesh_dir, 'faces')
    if os.path.exists(uncompressed):
        os.remove(uncompressed)


if __name__ == '__main__':
    main()
