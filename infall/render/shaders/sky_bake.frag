#version 330 core
// Bakes the smooth sky into one face of the cube map: every texel gets skyColour() (sky.glsl)
// of the direction it stands for. infall/render/sky.py runs this once per face at start-up.
//
// A texel (s, t) of a face looks along uMajor + (2s - 1) uAxisS + (2t - 1) uAxisT, OpenGL's
// cube-map layout (sky.FACES).
out vec4 fragColor;

uniform vec3  uMajor;     // the face's axis
uniform vec3  uAxisS;     // the direction s grows in
uniform vec3  uAxisT;     // the direction t grows in
uniform float uFaceSize;  // texels across a face

#include "common.glsl"
#include "sky.glsl"

void main() {
    vec2 st = gl_FragCoord.xy / uFaceSize;
    vec3 dir = normalize(uMajor + (2.0 * st.x - 1.0) * uAxisS + (2.0 * st.y - 1.0) * uAxisT);
    fragColor = vec4(max(skyColour(dir), vec3(0.0)), 1.0);
}
