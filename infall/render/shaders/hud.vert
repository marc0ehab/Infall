#version 330 core
// One HUD stroke: a line segment in image pixels (origin top-left, y down), drawn as a
// capsule (a line with round ends). The quad around it reaches far enough for the glow and
// the shadow. Each instance is 12 floats (see infall/render/hud.py):
//   x0, y0, x1, y1 | radius, glow radius, glow strength, shadow radius | r, g, b, fade

layout(location = 0) in vec2 aCorner;     // quad corner, -1..1
layout(location = 1) in vec4 iSeg;
layout(location = 2) in vec4 iShape;
layout(location = 3) in vec4 iColor;

uniform vec2 uScreen;                     // image size in pixels

out vec2 vPix;                            // this fragment, in image pixels
flat out vec4 vSeg;
flat out vec4 vShape;
flat out vec4 vColor;

void main() {
    vec2 a = iSeg.xy;
    vec2 b = iSeg.zw;
    vec2 d = b - a;
    float len = length(d);
    vec2 along = len > 1e-4 ? d / len : vec2(1.0, 0.0);
    vec2 across = vec2(-along.y, along.x);
    float reach = iShape.x + max(iShape.y, iShape.w) + 1.0;
    vec2 p = 0.5 * (a + b) + along * aCorner.x * (0.5 * len + reach) + across * aCorner.y * reach;
    vPix = p;
    vSeg = iSeg;
    vShape = iShape;
    vColor = iColor;
    gl_Position = vec4(p.x / uScreen.x * 2.0 - 1.0, 1.0 - p.y / uScreen.y * 2.0, 0.0, 1.0);
}
