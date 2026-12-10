#version 330 core
// The whole sky as one picture (equirectangular: longitude across, latitude up), for judging
// it by eye and checking the bake (tools\sky_sheet.py). Longitude 0 is north (-z) and grows
// toward east (+x); latitude +90 degrees is straight up (+y), away from the play plane.
//
// uMode: 0 the baked sky and the stars, as the game shows them without the lens
//        1 skyColour() worked out here for every pixel, and the stars
//        2 the baked sky alone, at full detail
//        3 skyColour() alone, worked out here (2 and 3 must match: the check of the bake)
out vec4 fragColor;

uniform vec2  uResolution;
uniform int   uMode;
uniform float uStarBrightness;
uniform float uStarSize;
uniform samplerCube uSky;
uniform float uSkyBrightness;

#include "common.glsl"
#include "stars.glsl"
#include "sky.glsl"

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float lon = (uv.x * 2.0 - 1.0) * 3.14159265358979;
    float lat = (uv.y - 0.5) * 3.14159265358979;
    vec3 dir = vec3(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon));
    float pixelAngle = 2.0 * 3.14159265358979 / uResolution.x;
    vec3 baked = textureLod(uSky, dir, 0.0).rgb * uSkyBrightness;
    vec3 direct = max(skyColour(dir), vec3(0.0)) * uSkyBrightness;
    vec3 col = uMode == 0 ? baked + starField(dir, pixelAngle)
             : uMode == 1 ? direct + starField(dir, pixelAngle)
             : uMode == 2 ? baked : direct;
    fragColor = vec4(col, 1.0);
}
