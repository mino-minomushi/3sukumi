"""Shared Cycles node vocabulary from the sea turtle film."""

import bpy
lin = lambda h: (
    *[
        x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        for x in [((h >> k) & 255) / 255 for k in (16, 8, 0)]
    ],
    1,
)


class Mat:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name)
        s.nt = s.m.node_tree
        s.N, s.L = s.nt.nodes, s.nt.links
        s.N.clear()
        s.m.displacement_method = "BUMP"

    def nd(s, t, **k):
        n = s.N.new(t)
        for a, b in k.items():
            setattr(n, a, b)
        return n

    def put(s, i, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.L.new(v, i)
        else:
            i.default_value = v

    def ma(s, op, a, b=0.0, c=None):
        n = s.nd("ShaderNodeMath", operation=op)
        s.put(n.inputs[0], a)
        s.put(n.inputs[1], b)
        if c is not None:
            s.put(n.inputs[2], c)
        return n.outputs[0]

    def ss(s, a, b, x):
        n = s.nd("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        lo, hi = min(a, b), max(a, b)
        s.put(n.inputs[1], lo)
        s.put(n.inputs[2], hi)
        s.put(n.inputs[3], 0.0 if a < b else 1.0)
        s.put(n.inputs[4], 1.0 if a < b else 0.0)
        s.put(n.inputs[0], x)
        return n.outputs[0]

    def mix(s, f, a, b):
        n = s.nd("ShaderNodeMix", data_type="RGBA")
        s.put(n.inputs[0], f)
        s.put(n.inputs[6], a)
        s.put(n.inputs[7], b)
        return n.outputs[2]

    def att(s, n):
        return s.nd("ShaderNodeAttribute", attribute_name=n)

    def tex(s, n):
        t = s.nd("ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
        p = SKIN / f"{n}.exr"
        im = bpy.data.images.get(p.name) or bpy.data.images.load(str(p))
        im.colorspace_settings.name = "Non-Color"
        im.alpha_mode = "CHANNEL_PACKED"
        t.image = im
        s.L.new(s.att("uvf").outputs["Vector"], t.inputs[0])
        return t

    def picture(s, name, at=None):
        """Colour and alpha of a picture of the skin that comes with the creature, by the corners of its faces."""
        t = s.nd("ShaderNodeTexImage", interpolation="Linear", extension="EXTEND")
        t.image = bpy.data.images[name]
        s.put(t.inputs[0], at or s.nd("ShaderNodeUVMap", uv_map="skin").outputs[0])
        return t.outputs["Color"], t.outputs["Alpha"]

    def sep(s, v):
        n = s.nd("ShaderNodeSeparateXYZ")
        s.L.new(v, n.inputs[0])
        return n.outputs

    def aov(s):
        g = s.nd("ShaderNodeNewGeometry")
        # Cycles evaluates every transparent layer. Store only the first hit,
        # otherwise five down shells would add five positions at the same pixel.
        depth = s.nd("ShaderNodeLightPath").outputs["Transparent Depth"]
        first = s.ma("LESS_THAN", depth, 0.5)
        for name, channel in (("wpos", "Position"), ("wnrm", "Normal")):
            a = s.nd("ShaderNodeOutputAOV")
            a.aov_name = name
            scale = s.nd("ShaderNodeVectorMath", operation="SCALE")
            s.L.new(g.outputs[channel], scale.inputs[0])
            s.L.new(first, scale.inputs["Scale"])
            s.L.new(scale.outputs[0], a.inputs[0])
        if bpy.context.scene.view_layers[0].aovs.get("hit"):
            a = s.nd("ShaderNodeOutputAOV")
            a.aov_name = "hit"
            s.L.new(first, a.inputs["Value"])
        return g

    def out(s, sh, disp=None):
        o = s.nd("ShaderNodeOutputMaterial")
        s.L.new(sh, o.inputs[0])
        if disp is not None:
            d = s.nd("ShaderNodeDisplacement")
            d.inputs["Midlevel"].default_value = 0.0
            d.inputs["Scale"].default_value = 1.0
            s.L.new(disp, d.inputs["Height"])
            s.L.new(d.outputs[0], o.inputs["Displacement"])
        return s.m

    def noise(s, point, scale, detail=3.0, rough=0.54):
        n = s.nd("ShaderNodeTexNoise")
        for key, value in (("Vector", point), ("Scale", scale), ("Detail", detail), ("Roughness", rough)):
            s.put(n.inputs[key], value)
        return n.outputs["Fac"]

    def point(s, name="rp"):
        return s.att(name).outputs["Vector"]

    def uv(s):
        return s.sep(s.point("uvf"))[:2]

    def vec(s, *coords):
        n = s.nd("ShaderNodeCombineXYZ")
        for socket, value in zip(n.inputs, coords):
            s.put(socket, value)
        return n.outputs[0]

    def shader(s, kind, **params):
        node = s.nd("ShaderNodeBsdf" + kind)
        for key, value in params.items():
            s.put(node.inputs[key.replace("_", " ")], value)
        return node.outputs[0]

    def blend(s, factor, a, b):
        node = s.nd("ShaderNodeMixShader")
        for socket, value in zip(node.inputs, (factor, a, b)):
            s.put(socket, value)
        return node.outputs[0]

    def bump(s, height, depth, strength=0.3):
        node = s.nd("ShaderNodeBump")
        s.put(node.inputs["Height"], height)
        s.put(node.inputs["Distance"], depth)
        s.put(node.inputs["Strength"], strength)
        return node.outputs["Normal"]


def curves(name, material, first):
    """Hair from a frame: the points `P` and radii `w` of each, and what `fur` gives per hair. The result moves it."""
    hair = bpy.data.hair_curves.new(name)
    count, steps = first["P"].shape[:2]
    hair.add_curves([steps] * count)
    hair.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, hair))
    if "radius" not in hair.attributes:
        hair.attributes.new("radius", "FLOAT", "POINT")
    hair.attributes["radius"].data.foreach_set("value", first["w"].ravel())
    hair.attributes.new("tint", "FLOAT_VECTOR", "CURVE").data.foreach_set("vector", first["tint"].ravel())
    for key in ("rand", "guard"):
        hair.attributes.new(key, "FLOAT", "CURVE").data.foreach_set("value", first[key].ravel())
    if "flow" in first:
        hair.attributes.new("velocity", "FLOAT_VECTOR", "POINT")

    def update(frame):
        hair.attributes["position"].data.foreach_set("vector", frame["P"].ravel())
        hair.attributes["radius"].data.foreach_set("value", frame["w"].ravel())
        if "flow" in frame:
            hair.attributes["velocity"].data.foreach_set("vector", frame["flow"].ravel())
        hair.update_tag()

    return update
