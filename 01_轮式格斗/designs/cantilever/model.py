"""Build the CAD assembly and GLB from the competition geometry, in millimetres."""

import json
import math
from pathlib import Path
import struct
import sys

import cadquery as cq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arena.design import MODULE_SIZE


DIR = Path(__file__).resolve().parent
COLORS = {"aluminum": (.66, .73, .75), "steel": (.30, .35, .38), "polymer": (.14, .32, .30)}


def mm(values):
    return tuple(float(v)*1000 for v in values)


def placement(point, yaw=0):
    return cq.Location(cq.Vector(*mm(point)), cq.Vector(0, 0, 1), math.degrees(yaw))


def build_part(part):
    size = mm(part["size"])
    if part["shape"] == "profile":
        body = cq.Workplane("XZ", origin=(0, size[0]/2, 0))
        return body.polyline([mm(point) for point in part["outline"]]).close().extrude(size[0])
    if part["shape"] == "cylinder":
        radius, height = size
        return cq.Workplane("XY", origin=(0, 0, -height/2)).circle(radius).extrude(height)
    box = cq.Workplane("XY").box(*size).edges("|Z").fillet(min(3, min(size[:2])/4))
    if size[0] > 140 and size[1] > 140:
        x, y, _ = size
        holes = [(i*(x/2-9), j*(y/2-9)) for i in (-1, 1) for j in (-1, 1)]
        box = box.faces(">Z").workplane().pushPoints(holes).hole(4.2)
        if part["material"] == "polymer":
            box = box.faces(">Z").workplane().pushPoints([(-28, 0), (28, 0)]).slot2D(39, 13, 90).cutThruAll()
    return box


def wheel(radius, width):
    tire = (cq.Workplane("XY").circle(radius).circle(radius*.63)
            .extrude(width).translate((0, 0, -width/2)).edges().fillet(1.6))
    hub = cq.Workplane("XY").circle(radius*.64).extrude(width-2).translate((0, 0, 1-width/2))
    holes = [(radius*.42*math.cos(i*math.tau/7), radius*.42*math.sin(i*math.tau/7)) for i in range(7)]
    hub = hub.faces(">Z").workplane().pushPoints(holes).hole(6.5).faces(">Z").workplane().hole(5.)
    return [part.rotate((0,0,0), (1,0,0), 90) for part in (tire, hub)]


def normalize_units(path):
    source = path.read_bytes()
    size = struct.unpack_from("<I", source, 12)[0]
    document = json.loads(source[20:20+size])
    for scene in document["scenes"]:
        roots = scene["nodes"]
        scene["nodes"] = [len(document["nodes"])]
        document["nodes"].append({"name": "Metres", "scale": [.001]*3, "children": roots})
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" "*((-len(encoded)) % 4)
    chunks = struct.pack("<I4s", len(encoded), b"JSON") + encoded + source[20+size:]
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12+len(chunks)) + chunks)


def main():
    config = json.loads((DIR / "robot.json").read_text(encoding="utf-8"))
    design = config["design"]
    car = cq.Assembly(name="cantilever")
    blade = cq.Assembly(name="shovel")
    for i, part in enumerate(design["parts"]):
        frame = blade if part["frame"] == "shovel" else car
        frame.add(build_part(part), name=f"plate-{i}", loc=placement(part["pos"], part.get("yaw", 0)),
                  color=cq.Color(*COLORS[part["material"]]))
    for name, color in (("drive", (.11,.13,.15)), ("battery", (.26,.29,.35))):
        module = cq.Workplane("XY").box(*mm(MODULE_SIZE[name])).edges("|Z").fillet(3.)
        modules = design["modules"]
        car.add(module, name=name, loc=placement(modules[name], modules.get(name+"_yaw", 0)), color=cq.Color(*color))
    w = design["wheels"]
    tire, hub = wheel(w["diameter"]*500, w["width"]*1000)
    for axle, x in (("front",w["wheelbase"]*500),("rear",-w["wheelbase"]*500)):
        for side, y in (("left",w["track"]*500),("right",-w["track"]*500)):
            assembly = cq.Assembly(name=f"wheel_{axle}_{side}")
            assembly.add(tire, name="tire", color=cq.Color(.055,.064,.067))
            assembly.add(hub, name="hub", color=cq.Color(.50,.57,.59))
            car.add(assembly, name=assembly.name, loc=cq.Location(cq.Vector(x,y,-25)))
    for si, sensor in enumerate(config["sensors"]):
        frame = blade if sensor.get("mount") == "shovel" else car
        rays = [sensor["ray"]] if "ray" in sensor else sensor.get("rays", [])
        for i, ray in enumerate(rays):
            probe = cq.Workplane("XY").box(8, 11, 7).edges("|Z").fillet(1.5)
            frame.add(probe, name=f'{sensor["kind"]}-{si}-{i}',
                      loc=cq.Location(cq.Vector(*mm(ray["pos"]))), color=cq.Color(.14,.15,.17))
    car.add(blade, name="shovel", loc=cq.Location(cq.Vector(*mm(design["hinge"]["pos"]))))
    car.export(str(DIR / "cantilever.glb"), tolerance=.10, angularTolerance=.16)
    (ROOT / "build").mkdir(exist_ok=True)
    car.export(str(ROOT / "build/cantilever.step"))
    # The OCCT writer preserves CadQuery's millimetre coordinates. glTF uses metres.
    normalize_units(DIR / "cantilever.glb")


if __name__ == "__main__":
    main()
