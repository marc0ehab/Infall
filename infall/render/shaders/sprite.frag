#version 330 core
// Sprite shapes as signed distance functions (SDFs): d < 0 inside, d > 0 outside, in world
// units. One texel of smoothing (fwidth) gives clean edges at any size and angle with no
// image files, and the distance outside gives a halo for free.
// Output is premultiplied: rgb is light added, a is how much of what lies behind is covered.
// An opacity of 0 makes a purely additive glow.

in vec2 vLocal;
flat in vec2 vSize;
flat in int vShape;
flat in vec4 vColor;
flat in vec2 vGlow;
out vec4 fragColor;

const int CIRCLE = 0, SHIP = 1, DIAMOND = 2, RING = 3, CAPSULE = 4, GRID = 5, STROKE = 6, ROCK = 7;   // scene.py's ids

// Inigo Quilez's exact 2D distance functions (iquilezles.org/articles/distfunctions2d)
float sdTriangle(vec2 p, vec2 p0, vec2 p1, vec2 p2) {
    vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    vec2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
    vec2 pq0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    vec2 pq1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    vec2 pq2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    vec2 d = min(min(vec2(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
                     vec2(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))),
                     vec2(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
}

float ndot(vec2 a, vec2 b) { return a.x * b.x - a.y * b.y; }

float sdRhombus(vec2 p, vec2 b) {
    p = abs(p);
    float h = clamp(ndot(b - 2.0 * p, b) / dot(b, b), -1.0, 1.0);
    float d = length(p - 0.5 * b * vec2(1.0 - h, 1.0 + h));
    return d * sign(p.x * b.y + p.y * b.x - b.x * b.y);
}

#include "ships.glsl"

float shapeDistance(vec2 p, vec2 s) {
    if (vShape >= SHIP_PART) return shipPartDistance(vShape - SHIP_PART, p, s);
    if (vShape == SHIP) {           // an arrowhead pointing along +x, with a notch at the back
        float hull = sdTriangle(p, vec2(s.x, 0.0), vec2(-s.x, s.y), vec2(-s.x, -s.y));
        float notch = sdTriangle(p, vec2(-0.35 * s.x, 0.0), vec2(-1.3 * s.x, 1.2 * s.y), vec2(-1.3 * s.x, -1.2 * s.y));
        return max(hull, -notch);
    }
    if (vShape == DIAMOND) return sdRhombus(p, s);
    if (vShape == RING) return abs(length(p) - s.x) - s.y;
    if (vShape == CAPSULE) {        // a streak along +x: half length s.x, radius s.y
        float a = max(s.x - s.y, 0.0);
        return length(vec2(p.x - clamp(p.x, -a, a), p.y)) - s.y;
    }
    if (vShape == STROKE) return abs(p.y) - s.y;   // a piece of a ribbon: see main()
    if (vShape == ROCK) {           // a lumpy stone. vGlow.x is this rock's shape seed, not a halo.
        float a = atan(p.y, p.x);
        float seed = vGlow.x;
        float jag = clamp(min(s.x, s.y) * 0.9, 0.28, 1.0);   // pebbles stay rounder than boulders
        float dent = 0.06 + jag * (0.09 * sin(3.0 * a + seed)
                                 + 0.055 * sin(5.0 * a + seed * 2.17)
                                 + 0.035 * sin(8.0 * a + seed * 4.05)
                                 + 0.02 * sin(2.0 * a - seed));
        dent = clamp(dent, 0.0, 0.30);                       // always inside the half sizes
        return (length(p / s) - (1.0 - dent)) * min(s.x, s.y);
    }
    if (vShape == GRID) {           // lines every s.y, out to radius s.x; vGlow.x = half line width
        vec2 g = abs(fract(p / s.y + 0.5) - 0.5) * s.y;
        return min(g.x, g.y) - vGlow.x;
    }
    return (length(p / s) - 1.0) * min(s.x, s.y);   // CIRCLE (an ellipse if s.x != s.y)
}

void main() {
    float d = shapeDistance(vLocal, vSize);
    float aa = max(fwidth(d), 1e-5);
    float cover = clamp(0.5 - d / aa, 0.0, 1.0);
    vec3 rgb = vColor.rgb;
    float fade = 1.0;
    float halo = 0.0;
    if (vShape == GRID) {
        fade = 1.0 - smoothstep(vSize.x - 10.0, vSize.x, length(vLocal));
    } else if (vShape == STROKE) {
        // Flat ends at +-s.x that fade over one texel, so where two pieces of a ribbon meet
        // their fades add up to exactly one: no bright bead where they overlap, no gap.
        fade = clamp(0.5 + (vSize.x - abs(vLocal.x)) / max(fwidth(vLocal.x), 1e-5), 0.0, 1.0);
    }
    if (vShape != GRID && vGlow.y > 0.0) {
        // Falls to exactly zero at the halo's radius, which is where the quad ends.
        float x = clamp(d / vGlow.y, 0.0, 1.0);
        halo = vGlow.x * (1.0 - x) * (1.0 - x) * (1.0 - x);
    }
    if (vShape >= SHIP_PART) {
        rgb = shipPartShade(vShape - SHIP_PART, vLocal, vSize, d, rgb);
    } else if (vShape == SHIP || vShape == DIAMOND) {   // brighter rim, darker middle: reads at any size
        float rim = smoothstep(-0.28, 0.0, d);
        rgb *= mix(0.45, 1.35, rim);
    } else if (vShape == ROCK) {    // a solid body with a lit rim, on the bright disk and on the dark sky
        halo = 0.0;                  // vGlow.x is a shape seed; rocks keep a small vGlow.y only for smoothing
        // The rim is a share of this rock, not a fixed width, so a pebble keeps a body.
        float body = max(min(vSize.x, vSize.y), 0.2);
        float rim = smoothstep(-0.11 * body, -0.015 * body, d);
        float limb = smoothstep(-0.70 * body, -0.10 * body, d);
        float grain = 0.90 + 0.10 * sin(9.0 * vLocal.x + 7.0 * vLocal.y + vGlow.x);
        float facet = 0.84 + 0.16 * sin(vGlow.x * 2.4 + vLocal.x * 0.85 - vLocal.y * 0.55);
        float hot = smoothstep(1.2, 2.2, max(rgb.r, max(rgb.g, rgb.b)));   // a hit stays the flash colour
        float sun = clamp(0.55 + 0.45 * dot(normalize(vLocal + vec2(0.001)), vec2(0.45, 0.89)), 0.0, 1.0);
        vec3 stone = rgb * grain * facet * mix(0.80, 1.08, limb) * mix(0.86, 1.08, sun);
        vec3 edge = vec3(1.22, 0.86, 0.46);
        rgb = mix(mix(stone, edge, rim * rim), rgb, hot);
    }
    fragColor = vec4(rgb * (cover + halo * (1.0 - cover)) * fade, cover * vColor.a * fade);
}
