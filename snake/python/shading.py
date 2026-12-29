"""Dry keratin, chromatophores and ocular optics of Elaphe climacophora.

All grain and pigment live in the straight animal. Pigment fields are metric,
with separate coordinates for longitudinal striae and the two ocular caps.
"""

from materials import Mat, lin


def field(m, name):
    return m.att(name).outputs["Fac"]


def tint(m, colour, gain):
    node = m.nd("ShaderNodeVectorMath", operation="SCALE")
    m.put(node.inputs[0], colour)
    m.put(node.inputs["Scale"], gain)
    return node.outputs[0]


def facing(m, geometry):
    dot = m.nd("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    m.put(dot.inputs[0], geometry.outputs["Normal"])
    m.put(dot.inputs[1], geometry.outputs["Incoming"])
    return m.ma("ABSOLUTE", dot.outputs["Value"])


def stipple(m, p, scale):
    cells = m.nd("ShaderNodeTexVoronoi", feature="F1")
    m.put(cells.inputs["Vector"], p)
    m.put(cells.inputs["Scale"], scale)
    return cells.outputs["Distance"]


def scales():
    """One continuous mantle through the dorsal and lateral files."""
    m = Mat("Rat snake | imbricate keratin")
    geo = m.aov()
    f, p = m.ma, m.point()
    u, _ = m.uv()
    seed = field(m, "seed")
    age = m.noise(m.vec(seed, 0.37, 0.64), 83, 1)
    edge = field(m, "edge")
    keel = field(m, "keel")
    station = field(m, "station")
    broad = m.noise(p, 46, 4)
    mottling = m.noise(p, 386, 4.2)
    grain = m.noise(p, 2340, 2.8)
    wax = f("MULTIPLY_ADD", broad, 0.57, f("MULTIPLY", mottling, 0.43))
    wax = f("MULTIPLY_ADD", seed, 0.086, f("SUBTRACT", wax, 0.043))
    warmth = m.ss(0.30, 0.72, wax)
    crown = m.mix(warmth, lin(0x304941), lin(0x707441))
    side = m.mix(warmth, lin(0x6E8256), lin(0x9EA269))
    latitude = field(m, "latitude")
    colour = m.mix(m.ss(0.45, 2.47, latitude), crown, side)
    # The four distances cross the joints without resetting at a plate.
    d = field(m, "stripe0")
    for i in (1, 2, 3):
        d = f("MINIMUM", d, field(m, f"stripe{i}"))
    d = f("MULTIPLY_ADD", f("SUBTRACT", mottling, 0.5), 0.0052, d)
    d = f("MULTIPLY_ADD", f("SUBTRACT", grain, 0.5), 0.0017, d)
    band = m.ss(0.0034, -0.0028, d)
    fade = f("MULTIPLY", m.ss(0.031, 0.111, station), m.ss(1.49, 1.19, station))
    var = f("MULTIPLY_ADD", seed, 0.218, f("MULTIPLY_ADD", broad, 0.47, 0.322))
    band = f("MULTIPLY", band, f("MULTIPLY", var, fade))
    colour = m.mix(band, colour, m.mix(warmth, lin(0x232823), lin(0x483C2B)))
    # Each plate emerges blue-grey at its bearing, then warms as it thins.
    root = m.ss(0.724, 0.22, u)
    colour = m.mix(f("MULTIPLY", root, 0.37), colour, lin(0x273C40))
    colour = m.mix(f("MULTIPLY", m.ss(0.50, 0.96, u), 0.065), colour, lin(0xACA364))
    rim = f("MULTIPLY", m.ss(0.00031, 0.000050, edge), m.ss(0.50, 0.90, u))
    colour = m.mix(f("MULTIPLY", rim, 0.225), colour, m.mix(mottling, lin(0x948750), lin(0xD1BF82)))
    wear = f("MULTIPLY", m.ss(0.919, 0.995, seed), m.ss(0.41, 0.73, mottling))
    colour = m.mix(f("MULTIPLY", wear, 0.214), colour, lin(0xBCA874))
    gain = f("MULTIPLY_ADD", seed, 0.208, f("MULTIPLY_ADD", grain, 0.36, 0.717))
    gain = f("MULTIPLY_ADD", age, 0.155, f("SUBTRACT", gain, 0.0775))
    colour = tint(m, colour, gain)
    # 0.14 mm grooves drawn out to 1.75 mm along the spine. A few worn
    # margins scatter the glint across the grain.
    fibre = m.noise(m.point("fibre"), 7060, 2.3)
    cut = m.ss(0.25, 0.73, fibre)
    relief = f("MULTIPLY_ADD", cut, 0.66, f("MULTIPLY_ADD", mottling, 0.29, f("MULTIPLY", grain, 0.24)))
    rough = f("MULTIPLY_ADD", age, 0.076, f("MULTIPLY_ADD", cut, 0.071, 0.356))
    rough = f("MULTIPLY_ADD", wear, 0.095, f("MULTIPLY_ADD", keel, -0.031, rough))
    grazing = m.ss(0.60, 0.12, facing(m, geo))
    film = f("MULTIPLY", grazing, f("MULTIPLY_ADD", mottling, 127, 276))
    shell = m.shader(
        "Principled",
        Base_Color=colour,
        Normal=m.bump(relief, 0.000015, 0.48),
        Roughness=rough,
        IOR=1.454,
        Specular_IOR_Level=0.186,
        Thin_Film_IOR=1.32,
        Thin_Film_Thickness=film,
        Subsurface_Weight=0.055,
        Subsurface_Radius=(1, 0.71, 0.42),
        Subsurface_Scale=0.00016,
    )
    return m.out(m.blend(f("MULTIPLY", rim, 0.15), shell, m.shader("Translucent", Color=colour)))


def belly():
    m = Mat("Rat snake | ventrals and paired caudal scutes")
    m.aov()
    f, p = m.ma, m.point()
    u, _ = m.uv()
    edge = field(m, "edge")
    seed = field(m, "seed")
    rear = m.ss(0.45, 1.38, field(m, "station"))
    angle = field(m, "latitude")
    warm = m.noise(p, 182, 3)
    dust = m.noise(p, 1150, 3.5)
    pin = m.noise(p, 4600, 2.1)
    belly = m.mix(warm, lin(0xC3CB8E), lin(0xF0EACE))
    fold = m.ss(2.45, 2.046, angle)
    belly = m.mix(fold, belly, m.mix(warm, lin(0x83925B), lin(0xB8BF81)))
    islands = f("MULTIPLY_ADD", dust, 0.49, f("MULTIPLY_ADD", pin, 0.18, f("MULTIPLY", warm, 0.33)))
    grey = m.ss(0.522, 0.674, islands)
    grey = f("MULTIPLY", grey, f("MULTIPLY_ADD", fold, 0.27, 0.69))
    belly = m.mix(f("MULTIPLY", rear, grey), belly, lin(0x596955))
    shadow = m.ss(0.59, 0.16, u)
    lip = f("MULTIPLY", m.ss(0.00028, 0, edge), m.ss(0.66, 1, u))
    gain = f("MULTIPLY_ADD", seed, 0.074, f("MULTIPLY_ADD", shadow, -0.294, 0.964))
    belly = tint(m, belly, f("MULTIPLY_ADD", lip, 0.064, gain))
    coating = m.shader(
        "Principled",
        Base_Color=belly,
        IOR=1.43,
        Specular_IOR_Level=0.27,
        Roughness=f("MULTIPLY_ADD", warm, 0.123, 0.284),
        Normal=m.bump(pin, 0.000005, 0.235),
        Subsurface_Weight=0.14,
        Subsurface_Scale=0.00021,
        Subsurface_Radius=(1, 0.84, 0.53),
    )
    return m.out(m.blend(f("MULTIPLY", lip, 0.105), coating, m.shader("Translucent", Color=belly)))


def shields():
    m = Mat("Rat snake | cranial shields, lips and milk-white chin")
    m.aov()
    f, p = m.ma, m.point()
    station, edge = field(m, "station"), field(m, "edge")
    z = m.sep(p)[2]
    height = field(m, "lip")
    part = field(m, "part")
    seed = field(m, "seed")
    cloud = m.noise(p, 215, 4)
    freckles = m.noise(p, 1360, 3.3)
    fines = m.noise(p, 5240, 2.6)
    gold = f("MULTIPLY_ADD", seed, 0.092, f("MULTIPLY_ADD", cloud, 0.68, f("MULTIPLY", freckles, 0.228)))
    crown = m.mix(m.ss(0.25, 0.72, gold), lin(0x4F603D), lin(0x88884E))
    # A tapering postocular streak ends ahead of the jaw joint.
    line = f("MULTIPLY_ADD", f("SUBTRACT", cloud, 0.5), 0.00158, f("SUBTRACT", z, 0.00198))
    band = f("MULTIPLY", m.ss(0.010, 0.014, station), m.ss(0.0315, 0.0218, station))
    band = f("MULTIPLY", band, m.ss(0.00235, 0.00075, f("ABSOLUTE", line)))
    crown = m.mix(f("MULTIPLY", band, 0.84), crown, lin(0x2D2F24))
    palette = m.mix(gold, lin(0xCBC494), lin(0xF9EDD0))
    white = m.mix(m.ss(7, 8.5, part), palette, m.mix(cloud, lin(0xDAD6B5), lin(0xF1E9D1)))
    boundary = f("MULTIPLY_ADD", f("SUBTRACT", freckles, 0.5), 0.00082, height)
    fade = f("MULTIPLY", m.ss(6.35, 6.72, part), m.ss(0.00367, 0.00132, boundary))
    snout = f("MULTIPLY", m.ss(0.00286, 0.00051, station), m.ss(0.00233, -0.00045, height))
    cream = f("MAXIMUM", f("MAXIMUM", fade, m.ss(7.1, 7.93, part)), f("MULTIPLY", snout, 0.51))
    colour = m.mix(cream, crown, white)
    shade = m.ss(0.00312, 0.00218, field(m, "orbit"))
    colour = m.mix(f("MULTIPLY", shade, 0.66), colour, lin(0x302922))
    seam = m.ss(0.000145, 0.000012, edge)
    shadow = f("MULTIPLY_ADD", seam, -0.276, f("MULTIPLY_ADD", seed, 0.09, 0.955))
    colour = tint(m, colour, f("MULTIPLY_ADD", f("SUBTRACT", fines, 0.5), 0.27, shadow))
    pore = m.ss(0.135, 0.045, stipple(m, p, 2080))
    colour = m.mix(f("MULTIPLY", pore, 0.19), colour, lin(0x433C21))
    normal = m.bump(f("MULTIPLY_ADD", pore, -0.6, fines), 0.000012, 0.33)
    return m.out(
        m.shader(
            "Principled",
            Base_Color=colour,
            Normal=normal,
            Roughness=f("MULTIPLY_ADD", cloud, 0.112, 0.345),
            IOR=1.45,
            Specular_IOR_Level=0.255,
            Subsurface_Weight=f("MULTIPLY_ADD", cream, 0.109, 0.073),
            Subsurface_Radius=(1, 0.82, 0.55),
            Subsurface_Scale=0.00025,
        )
    )


def eye():
    m = Mat("Rat snake | amber iris beneath a clear spectacle")
    geo = m.aov()
    f = m.ma
    x, y, rim = m.sep(m.point("iris"))
    r = f("SQRT", f("MULTIPLY_ADD", x, x, f("MULTIPLY", y, y)))
    denom = f("MAXIMUM", r, 1e-7)
    radial = m.vec(f("DIVIDE", x, denom), f("DIVIDE", y, denom), f("MULTIPLY", r, 266))
    strand = m.noise(radial, 27.5, 3.6)
    fleck = m.noise(m.point(), 5890, 3.5)
    iris = m.mix(m.ss(0.305, 0.684, strand), lin(0x302915), lin(0xA17F40))
    iris = m.mix(m.ss(0.62, 0.78, fleck), iris, lin(0x32200C))
    iris = m.mix(m.ss(0.00204, 0.00234, r), iris, lin(0x322916))
    iris = m.mix(m.ss(0.00224, 0.00243, r), iris, lin(0x100F0A))
    boundary = f("MULTIPLY_ADD", f("SUBTRACT", strand, 0.5), 0.000068, r)
    iris = m.mix(m.ss(0.001431, 0.001327, boundary), iris, lin(0xD7AE5B))
    shade = f("MULTIPLY_ADD", m.ss(-0.0014, 0.00212, y), -0.768, 1.092)
    iris = tint(m, iris, shade)
    iris = m.mix(m.ss(0.001285, 0.001318, boundary), lin(0x040307), iris)
    orbit = m.mix(m.ss(0.08, 0.46, m.uv()[0]), lin(0x281D14), lin(0x687044))
    iris = m.mix(rim, iris, orbit)
    globe = m.shader(
        "Principled",
        Base_Color=iris,
        Roughness=0.46,
        Specular_IOR_Level=0.044,
        Normal=m.bump(strand, 0.000006, 0.21),
    )
    # The upper dome is clear keratin. A single front-surface reflection
    # sits above the recessed pupil, while the iris remains visible below.
    incidence = facing(m, geo)
    reflection = f("MULTIPLY_ADD", m.ss(0.67, 0.015, incidence), 0.38, 0.053)
    # The lower field is shaded by the jaw and catches a dark reflection.
    # Keep only the high key legible over the pupil.
    reflection = f("MULTIPLY", reflection, f("MULTIPLY_ADD", m.ss(-0.00028, 0.00051, y), 0.96, 0.034))
    polish = m.shader("Principled", Base_Color=(1, 1, 1, 1), Metallic=1.0, Roughness=0.079)
    cover = m.blend(reflection, m.shader("Transparent"), polish)
    return m.out(m.blend(field(m, "spectacle"), globe, cover))


def skin():
    m = Mat("Rat snake | interstitial skin, oral cleft and nares")
    m.aov()
    f, p = m.ma, m.point()
    grain = m.noise(p, 3320, 2)
    pores = m.ss(0.20, 0.065, stipple(m, p, 3450))
    # Shadowed tissue: pale flecks between the scales would read as holes.
    skin = m.mix(grain, lin(0x2F3B3B), lin(0x55645E))
    skin = m.mix(f("MULTIPLY", pores, 0.84), skin, lin(0x121C1C))
    jaw = m.ss(0.037, 0.022, field(m, "station"))
    nape = f("MULTIPLY", m.ss(0.018, 0.025, field(m, "station")), m.ss(0.053, 0.036, field(m, "station")))
    skin = m.mix(nape, skin, lin(0x3B4836))
    skin = m.mix(jaw, skin, m.mix(grain, lin(0x1A140F), lin(0x473821)))
    naris = field(m, "naris")
    nose = m.mix(m.ss(0.52, 0.674, naris), lin(0x120E09), lin(0x72703D))
    skin = m.mix(m.ss(-0.1, 0, naris), skin, nose)
    return m.out(
        m.shader(
            "Principled",
            Base_Color=skin,
            Roughness=0.551,
            Specular_IOR_Level=0.16,
            Normal=m.bump(grain, 0.000009, 0.3),
        )
    )


def tongue():
    m = Mat("Rat snake | wet split tongue")
    geo = m.aov()
    f = m.ma
    u, _ = m.uv()
    shade = m.noise(m.point(), 1470, 3)
    pigment = m.mix(shade, lin(0x270D12), lin(0x5D1F24))
    pigment = m.mix(m.ss(0.54, 1, u), pigment, lin(0x190E13))
    wet = m.shader(
        "Principled",
        Base_Color=pigment,
        Roughness=0.244,
        Specular_IOR_Level=0.23,
        IOR=1.43,
        Coat_Weight=0.68,
        Coat_IOR=1.332,
        Coat_Roughness=0.152,
        Subsurface_Weight=0.084,
        Subsurface_Radius=(1, 0.38, 0.27),
        Subsurface_Scale=0.000118,
    )
    degree = f("MULTIPLY", 0.18, m.ss(0.66, 0.1, facing(m, geo)))
    return m.out(m.blend(degree, wet, m.shader("Translucent", Color=lin(0x77272A))))


def spine():
    m = Mat("Rat snake | tapering terminal horn")
    m.aov()
    u, _ = m.uv()
    colour = m.mix(m.ss(0.08, 0.93, u), lin(0x7C7145), lin(0x3C2C1D))
    return m.out(m.shader("Principled", Base_Color=colour, Roughness=0.42, Specular_IOR_Level=0.24))


def materials():
    groups = [
        (scales(), (1, 2)),
        (belly(), (3, 4, 5)),
        (shields(), (6, 7, 8, 9)),
        (eye(), (10,)),
        (tongue(), (11,)),
        (skin(), (12,)),
        (spine(), (13,)),
    ]
    return [item for item, _ in groups], {p: i for i, (_, parts) in enumerate(groups) for p in parts}
