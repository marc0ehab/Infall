#version 330 core
// Final image, the camera's finish: scene + bloom + anamorphic streaks, a vignette, exposure,
// ACES tone mapping (Narkowicz's fit), gamma, a filmic colour grade and fine film grain.
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform sampler2D uStreak;
uniform float uBloomStrength;
uniform float uStreakStrength;
uniform vec3 uStreakTint;     // a wide-screen lens's flares lean blue
uniform float uVignette;      // how much darker the corners are, 0..1
uniform float uAspect;
uniform float uExposure;
uniform float uGrade;         // 0 = no grade, 1 = the full grade below
uniform float uGrain;         // grain amplitude in display units (1/255 = one 8-bit step)
uniform float uFrame;         // changes every frame, so the grain moves like film's

vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// The grade, on display values: a touch more colour, the shadows cooled toward deep-space
// blue and the highlights warmed toward the disk's gold. Mid-greys hardly move.
vec3 grade(vec3 c) {
    float l = luma(c);
    vec3 g = mix(vec3(l), c, 1.08);
    vec3 shadows = vec3(0.93, 0.98, 1.08);
    vec3 highlights = vec3(1.04, 1.0, 0.95);
    g *= mix(shadows, highlights, smoothstep(0.05, 0.75, l));
    return clamp(mix(c, g, uGrade), 0.0, 1.0);
}

void main() {
    vec3 hdr = texture(uScene, vUV).rgb;
    vec3 col = mix(hdr, texture(uBloom, vUV).rgb, uBloomStrength);
    col += texture(uStreak, vUV).rgb * uStreakTint * uStreakStrength;
    vec2 d = (vUV - 0.5) * vec2(uAspect, 1.0);
    float r2 = dot(d, d) / (0.25 * (uAspect * uAspect + 1.0));   // 0 at the centre, 1 in the corners
    col *= 1.0 - uVignette * r2 * r2;
    col = pow(aces(col * uExposure), vec3(1.0 / 2.2));
    col = grade(col);
    float grain = hash12(gl_FragCoord.xy + vec2(fract(uFrame * 0.618034), fract(uFrame * 0.414214)) * 977.0) - 0.5;
    col += grain * uGrain * (1.0 - 0.7 * luma(col));                 // film shows its grain least in the highlights
    col += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;                 // dither against banding in dark skies
    fragColor = vec4(col, 1.0);
}
