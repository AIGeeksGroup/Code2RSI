from pathlib import Path


def prepare_surface(path, mode):
    path = Path(path)
    if path.suffix.lower() != '.obj' or not path.is_file():
        return path, None
    lines = path.read_text().splitlines()
    vertices, faces = [], {}
    for index, line in enumerate(lines):
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append(index)
        elif fields[0] == 'f':
            face = []
            for token in fields[1:]:
                number = int(token.split('/')[0])
                face.append(number - 1 if number > 0 else len(vertices) + number)
            if len(face) != 3:
                raise ValueError(f'{path.name}: cloth faces must be triangles')
            faces[index] = face
    used = set(node for face in faces.values() for node in face)
    if not used or min(used) < 0 or max(used) >= len(vertices):
        raise ValueError(f'{path.name}: missing faces or invalid vertex indices')
    neighbours = {node: set() for node in used}
    for face in faces.values():
        for node in face:
            neighbours[node].update(face)
    seen, pending = set(), [next(iter(used))]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(neighbours[node] - seen)
    if seen != used:
        raise ValueError(f'{path.name}: cloth has disconnected surface components; generate one connected mesh')
    unused = len(vertices) - len(used)
    if not unused:
        return path, None
    if mode != 'compact':
        raise ValueError(f'{path.name}: {unused} vertices are unused by faces; remove them and remap face indices before loadSoftBody (Bullet bending springs can hang on isolated vertices)')
    mapping = {old: new + 1 for new, old in enumerate(sorted(used))}
    vertex_lines = {line: node for node, line in enumerate(vertices)}
    result = []
    for index, line in enumerate(lines):
        if index in vertex_lines and vertex_lines[index] not in used:
            continue
        if index in faces:
            tokens = line.split('#', 1)[0].split()[1:]
            result.append('f ' + ' '.join(str(mapping[node]) + ('/' + token.split('/', 1)[1] if '/' in token else '')
                                         for node, token in zip(faces[index], tokens)))
        else:
            result.append(line)
    destination = path.with_name(path.stem + '.compact.obj')
    destination.write_text('\n'.join(result) + '\n')
    return destination, dict(source=str(path), prepared=str(destination), removed_unused_vertices=unused,
                             surface_vertices=len(used), triangles=len(faces), geometry_changed=False)
