#version 330 core
// HUD strokes, drawn over the finished image (after tone mapping, so colours are display
// values from 0 to 1). The same strokes are drawn twice:
//   uPass 0, blend MIN: a soft dark backing, so text reads even over the bright disk.
//   uPass 1, blend MAX: the stroke, whiter in its core, and its glow. A black stroke has none,
//            so it only darkens.
// MIN and MAX give the same result however many strokes overlap, so the joints where a
// letter's segments meet don't bead the way added light would.

in vec2 vPix;
flat in vec4 vSeg;      // x0, y0, x1, y1 (px)
flat in vec4 vShape;    // radius, glow radius, glow strength, shadow radius (px)
flat in vec4 vColor;    // rgb, fade
out vec4 fragColor;

uniform int uPass;

const float SHADOW_FLOOR = 0.12;   // the darkest the backing makes what lies behind
const float CORE_WHITE = 0.35;     // how much whiter the core is than the glow

float segmentDistance(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

void main() {
    float d = segmentDistance(vPix, vSeg.xy, vSeg.zw) - vShape.x;   // px outside the stroke
    float fade = vColor.a;
    if (uPass == 0) {
        float shadow = 1.0 - smoothstep(0.0, max(vShape.w, 1e-3), d);
        fragColor = vec4(vec3(1.0 - (1.0 - SHADOW_FLOOR) * shadow * fade), 1.0);
    } else {
        // A black stroke is a backing only (the plates behind the pick cards and the win screen):
        // it has no light to add. Whitening its core would lift what lies behind to a grey.
        if (max(max(vColor.r, vColor.g), vColor.b) <= 0.0) discard;
        float core = clamp(0.5 - d, 0.0, 1.0);
        float x = clamp(d / max(vShape.y, 1e-3), 0.0, 1.0);
        float glow = vShape.z * (1.0 - x) * (1.0 - x);
        vec3 hot = mix(vColor.rgb, vec3(1.0), CORE_WHITE);
        fragColor = vec4((hot * core + vColor.rgb * glow * (1.0 - core)) * fade, 1.0);
    }
}
