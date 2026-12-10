#version 330 core
// One sprite on the play plane, drawn from straight above into the plane texture.
// Each instance is 15 floats (see infall/render/scene.py):
//   pos.xz, half size (along heading, across), heading angle, shape,
//   colour rgb (linear, may exceed 1 to glow) + opacity, glow strength, glow radius,
//   the tide's stretch (render/tides.py): its line's angle, how much longer the sprite is drawn
//   along that line, how much narrower across it. All zero: no stretch.

layout(location = 0) in vec2 aCorner;       // quad corner, -1..1
layout(location = 1) in vec4 iPosSize;      // pos.x, pos.z, half length, half width (world units)
layout(location = 2) in vec2 iAngleShape;   // heading (radians, 0 = +x, pi/2 = +z), shape id
layout(location = 3) in vec4 iColor;
layout(location = 4) in vec2 iGlow;         // halo strength, halo radius (world units)
layout(location = 5) in vec3 iTide;         // the tide's line (radians), the stretch along it (0 = none), the squeeze across it

uniform float uPlaneHalf;   // the texture covers -uPlaneHalf..uPlaneHalf in x and z (world units)

out vec2 vLocal;            // this fragment in the sprite's own frame, world units
flat out vec2 vSize;
flat out int vShape;
flat out vec4 vColor;
flat out vec2 vGlow;

void main() {
    int shape = int(iAngleShape.y + 0.5);
    // The quad reaches past the shape by the halo's radius. A grid is a square of half size
    // iPosSize.z (its .w is the line spacing, its "glow" the line width). A ring's .z is its
    // radius and .w its half thickness, so its quad is a square around the whole ring.
    vec2 ext = shape == 5 ? vec2(iPosSize.z)
             : shape == 3 ? vec2(iPosSize.z + iPosSize.w + iGlow.y)
             : iPosSize.zw + vec2(iGlow.y);
    vec2 local = aCorner * ext;
    float c = cos(iAngleShape.x);
    float s = sin(iAngleShape.x);
    vec2 world = iPosSize.xy + vec2(local.x * c - local.y * s, local.x * s + local.y * c);
    // The tide's stretch, in the plane, after the turn to the heading: each corner moves out along
    // the tide's line and in across it. It is added to the place above, so that zeros add exactly
    // nothing. vLocal stays the place before the stretch, so every shape stretches as it is.
    vec2 d = world - iPosSize.xy;
    vec2 n = vec2(cos(iTide.x), sin(iTide.x));
    vec2 t = vec2(-n.y, n.x);
    world += iTide.y * dot(n, d) * n - iTide.z * dot(t, d) * t;
    vLocal = local;
    vSize = iPosSize.zw;
    vShape = shape;
    vColor = iColor;
    vGlow = iGlow;
    // Texture u follows x and v follows z, so the black-hole shader finds a point (x, z) at
    // (x, z) / (2 * half) + 0.5.
    gl_Position = vec4(world / uPlaneHalf, 0.0, 1.0);
}
