"""CAD meshes in metres, registered to the housing frame used for replay and debris."""
from pathlib import Path
from functools import cache
import json
import xml.etree.ElementTree as ET


CAMERA_CONTACTS = {
    "maixcam-pro": "maixcam-contact.json",
    **{name: f"{name}-contacts.json" for name in
       ("maixcam-pro-battery", "maixcam-lite", "luckfox", "starship-pro-camera")},
}
MESHES = {"adc-2025", "starship-black-edge", "stl-06nbj", "maixcam-2025", *CAMERA_CONTACTS}
ASSETS = Path(__file__).with_name("assets")


def mesh_shape(assets, model):
    name = "sensor-" + model
    if assets.find(f"mesh[@name='{name}']") is None:
        ET.SubElement(assets, "mesh", name=name, file=model + ".msh", inertia="exact" if model == "maixcam-pro" else "convex")
    return {"type": "mesh", "mesh": name}


@cache
def mesh_file(name):
    return (ASSETS / name).read_bytes()


def mesh_files(xml):
    return {name: mesh_file(name) for node in xml.iter("mesh") if (name := node.get("file"))}


@cache
def camera_contact_vertices(model):
    return json.loads((ASSETS / CAMERA_CONTACTS[model]).read_bytes())


def add_camera_contacts(assets, link, name, position, orientation, collision, model):
    for index, points in enumerate(camera_contact_vertices(model)):
        mesh = f"{model}-contact-{index}"
        if assets.find(f"mesh[@name='{mesh}']") is None:
            vertices = " ".join(str(v) for point in points for v in point)
            ET.SubElement(assets, "mesh", name=mesh, vertex=vertices, inertia="convex")
        ET.SubElement(link, "geom", name=f"{name}_case_{index}", type="mesh", mesh=mesh,
                      pos=position, quat=orientation, mass="0", **(collision | {"group": "5"}))
