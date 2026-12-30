"""Extract named STEP subassemblies with their original root placements."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# Standalone tool: preserve project imports after directory organization.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_PROJECT_ROOT / "tools" / "model"))
_sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path
import re

import numpy as np


def references(record):
    return [int(value) for value in re.findall(r"#(\d+)", record)]


def decode_name(text):
    return re.sub(r"\\X2\\(.*?)\\X0\\",
                  lambda match: bytes.fromhex(match[1]).decode("utf-16-be"), text)


def extract(source, destination):
    destination.mkdir(exist_ok=True)
    print("Reading STEP assembly records", flush=True)
    text = source.read_text(encoding="utf-8", errors="replace")
    records = {int(match[1]): match[2] for match in
               re.finditer(r"#(\d+)\s*=\s*(.*?);", text, re.DOTALL)}
    del text
    products = {key: decode_name(value).split("'")[1] for key, value in records.items()
                if value.startswith("PRODUCT(")}
    names = {}
    for key, value in records.items():
        if value.startswith("PRODUCT_DEFINITION("):
            formation = references(value)[0]
            names[key] = products[references(records[formation])[-1]]
    occurrences = {}
    for key, value in records.items():
        if value.startswith("NEXT_ASSEMBLY_USAGE_OCCURRENCE("):
            refs = references(value)
            occurrences[key] = refs[:2]
    shapes = {key: references(value)[-1] for key, value in records.items()
              if value.startswith("PRODUCT_DEFINITION_SHAPE(")}
    transforms = {}
    for value in records.values():
        if not value.startswith("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION("):
            continue
        relationship, shape = references(value)
        if shape not in shapes or shapes[shape] not in occurrences:
            continue
        match = re.search(r"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION\(#(\d+)\)",
                          records[relationship])
        transforms[shapes[shape]] = references(records[int(match[1])])

    def frame(tag):
        refs = references(records[tag])
        origin = np.array([float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?",
                           records[refs[0]].split(",(", 1)[1])])
        def direction(ref):
            return np.array([float(v) for v in records[ref].split(",(", 1)[1]
                             .split(")", 1)[0].split(",")])
        z = direction(refs[1]) if len(refs) > 1 else np.array([0., 0., 1.])
        x = direction(refs[2]) if len(refs) > 2 else np.array([1., 0., 0.])
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack((x, np.cross(z, x), z))
        matrix[:3, 3] = origin
        return matrix

    placement = {}
    for key, (first, second) in transforms.items():
        placement[key] = frame(second) @ np.linalg.inv(frame(first))
    roots = set(names) - {child for _, child in occurrences.values()}
    root = next(pd for pd in roots if names[pd] == "总装配")
    paths = []
    def visit(pd, matrix, path):
        paths.append((pd, matrix, path + [names[pd]]))
        for occurrence, (parent, child) in occurrences.items():
            if parent == pd:
                visit(child, matrix @ placement[occurrence], path + [names[pd]])
    visit(root, np.eye(4), [])

    def write_part(pd, filename, omit_ships=False):
        descendants = {pd}
        pending = [pd]
        while pending:
            parent = pending.pop()
            for _, (a, b) in occurrences.items():
                if omit_ships and names[b] == "有控镖总装":
                    continue
                if a == parent and b not in descendants:
                    descendants.add(b)
                    pending.append(b)
        selected_occurrences = {key for key, (a, b) in occurrences.items()
                                if a in descendants and b in descendants}
        selected_shapes = {key for key, value in shapes.items()
                           if value in descendants or value in selected_occurrences}
        seeds = descendants | selected_occurrences | selected_shapes
        for key, value in records.items():
            if value.startswith("SHAPE_DEFINITION_REPRESENTATION("):
                if references(value)[0] in selected_shapes:
                    seeds.add(key)
            elif value.startswith("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION("):
                if references(value)[1] in selected_shapes:
                    seeds.add(key)
        selected = set()
        pending = list(seeds)
        relationships = {key: references(value) for key, value in records.items()
                         if value.startswith("SHAPE_REPRESENTATION_RELATIONSHIP(")}
        while pending:
            while pending:
                key = pending.pop()
                if key in selected:
                    continue
                selected.add(key)
                pending.extend(references(records[key]))
            for key, refs in relationships.items():
                if key not in selected and any(ref in selected for ref in refs):
                    pending.append(key)
        output = destination / filename
        with output.open("w", encoding="utf-8") as stream:
            stream.write("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Subassembly'),'2;1');\n"
                         "FILE_NAME('subassembly.step','',(''),(''),'','','');\n"
                         "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n")
            for key in sorted(selected):
                stream.write(f"#{key}={records[key]};\n")
            stream.write("ENDSEC;\nEND-ISO-10303-21;\n")
        print(f"Wrote {filename}: {len(selected)} records", flush=True)

    targets = ["镖体转配", "减震装配部分", "固定轴", "行程主铝管", "有控镖总装", "脚垫", "餐盘轴承"]
    result = []
    written = {}
    for pd, matrix, path in paths:
        if names[pd] not in targets:
            continue
        if pd not in written:
            written[pd] = f"part_{pd}.step"
            write_part(pd, written[pd])
        result.append({"name": names[pd], "path": path, "file": written[pd],
                       "transform": matrix.tolist()})
    (destination / "placements.json").write_text(json.dumps(result, ensure_ascii=False),
                                                  encoding="utf-8")
    write_part(root, "rack_only.step", omit_ships=True)
    return result


if __name__ == "__main__":
    project = _PROJECT_ROOT
    extract(project / "mod" / "Arrow rack model.stp",
            project / "runs" / "rail_step_inspection" / "parts")
