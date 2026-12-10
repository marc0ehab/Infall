// The player's ship styles, drawn as parts. sprite.frag includes this file.
//
// Each part is one sprite instance whose shape id is SHIP_PART + part. infall/render/ships.py
// decides which parts a style uses, where each sits, its size and its colour; this file only
// says what each part looks like.
//
// p  the fragment in the part's own frame, in world units: +x is the part's forward, +y its right
// s  the part's half length (s.x, along +x) and half width (s.y)
// The sprite's quad covers |p.x| <= s.x + glow radius and |p.y| <= s.y + glow radius, so a part
// must stay inside its half size or it is cut off.
//
// Every outline point and every width below is a fraction of s, so a part drawn at any scale
// (the hangar shows the ship four times larger) is the same picture, only bigger.

const int SHIP_PART = 16;                   // ships.py's SHIP_PART must match
// One line each: tests/test_ships.py reads these and matches them to ships.py's part names.
const int PART_KESTREL_HULL = 0;
const int PART_MANTA_HULL = 1;
const int PART_LANCE_HULL = 2;
const int PART_LANCE_FINS = 3;
const int PART_HALO_HULL = 4;
const int PART_CORSAIR_HULL = 5;
const int PART_ELLIPSE = 6;
const int PART_KITE = 7;
const int PART_CAPSULE = 8;

// A hull outline is its right half (y >= 0): from a point on the centre line, round the right
// side, back to a point on the centre line. Padded to NV by repeating the last point.
const int NV = 10;
// The arrowhead: a long nose, a kink at the shoulder, swept wings, a short engine block.
const vec2 KESTREL_OUTLINE[NV] = vec2[NV](
    vec2(1.0, 0.0), vec2(0.19, 0.33), vec2(-0.78, 1.0), vec2(-0.5, 0.43), vec2(-0.625, 0.24),
    vec2(-0.59, 0.0), vec2(-0.59, 0.0), vec2(-0.59, 0.0), vec2(-0.59, 0.0), vec2(-0.59, 0.0));
// The ray: a blunt snout, a curved leading edge out to swept wing tips, a thin tail.
const vec2 MANTA_OUTLINE[NV] = vec2[NV](
    vec2(0.95, 0.0), vec2(0.84, 0.15), vec2(0.58, 0.38), vec2(0.14, 0.7), vec2(-0.55, 1.0),
    vec2(-0.36, 0.64), vec2(-0.26, 0.34), vec2(-0.55, 0.11), vec2(-1.0, 0.0), vec2(-1.0, 0.0));
// The needle: a fine point, a straight body, a tapered tail.
const vec2 LANCE_OUTLINE[NV] = vec2[NV](
    vec2(1.0, 0.0), vec2(0.55, 0.62), vec2(0.0, 1.0), vec2(-0.73, 1.0), vec2(-0.91, 0.55),
    vec2(-0.88, 0.0), vec2(-0.88, 0.0), vec2(-0.88, 0.0), vec2(-0.88, 0.0), vec2(-0.88, 0.0));
// Forward-swept blades at the middle and small swept-back fins at the tail (the body hides the root).
const vec2 LANCE_FINS_OUTLINE[NV] = vec2[NV](
    vec2(0.38, 0.0), vec2(0.38, 0.16), vec2(0.97, 0.91), vec2(0.74, 0.98), vec2(-0.29, 0.17),
    vec2(-0.6, 0.17), vec2(-0.97, 0.42), vec2(-0.9, 0.0), vec2(-0.9, 0.0), vec2(-0.9, 0.0));
// Two prongs forward with a fork between them, joined at the back.
const vec2 CORSAIR_OUTLINE[NV] = vec2[NV](
    vec2(-0.35, 0.0), vec2(0.78, 0.33), vec2(1.0, 0.62), vec2(0.6, 1.0), vec2(-0.52, 1.0),
    vec2(-0.75, 0.76), vec2(-0.75, 0.28), vec2(-0.62, 0.15), vec2(-0.66, 0.0), vec2(-0.66, 0.0));
// A canopy: a kite pointing forward, widest behind its middle.
const vec2 KITE_OUTLINE[NV] = vec2[NV](
    vec2(1.0, 0.0), vec2(-0.25, 1.0), vec2(-1.0, 0.0), vec2(-1.0, 0.0), vec2(-1.0, 0.0),
    vec2(-1.0, 0.0), vec2(-1.0, 0.0), vec2(-1.0, 0.0), vec2(-1.0, 0.0), vec2(-1.0, 0.0));

// Halo's disc, as fractions of s.x: the dark disc, the ring around it, the cut at the back.
const float HALO_DISC = 0.66, HALO_RING = 0.85, HALO_RING_HALF = 0.085;

// Signed distance to a shape symmetric about the x axis, given its right half as above.
// Exact: the distance to the right half's edges at (x, |y|), and inside by counting crossings
// of a ray along +x (the closing edge on the axis never crosses it, so it is left out).
float sdHalfOutline(vec2 p, vec2 s, vec2 v[NV]) {
    vec2 q = vec2(p.x, abs(p.y));
    float d2 = 1e20;
    bool inside = false;
    for (int i = 0; i < NV - 1; i++) {
        vec2 a = v[i] * s, b = v[i + 1] * s;
        vec2 e = b - a, w = q - a;
        vec2 h = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
        d2 = min(d2, dot(h, h));
        if ((a.y <= q.y) != (b.y <= q.y) && q.x < a.x + (q.y - a.y) * e.x / e.y) inside = !inside;
    }
    return inside ? -sqrt(d2) : sqrt(d2);
}

float haloDistance(vec2 p, vec2 s) {
    float r = length(p);
    float disc = r - HALO_DISC * s.x;
    float ring = abs(r - HALO_RING * s.x) - HALO_RING_HALF * s.x;
    // a wedge cut from the back of the ring, where the engines sit
    float cut = sdTriangle(p, vec2(-0.3, 0.0) * s, vec2(-1.2, 0.95) * s, vec2(-1.2, -0.95) * s);
    ring = max(ring, -cut);
    // a pointed prow on the front of the ring
    float prow = sdTriangle(p, vec2(1.0, 0.0) * s, vec2(0.66, 0.34) * s, vec2(0.66, -0.34) * s);
    return min(min(disc, ring), prow);
}

// Signed distance to the part: negative inside, positive outside, in world units.
float shipPartDistance(int part, vec2 p, vec2 s) {
    if (part == PART_KESTREL_HULL) return sdHalfOutline(p, s, KESTREL_OUTLINE);
    if (part == PART_MANTA_HULL) return sdHalfOutline(p, s, MANTA_OUTLINE);
    if (part == PART_LANCE_HULL) return sdHalfOutline(p, s, LANCE_OUTLINE);
    if (part == PART_LANCE_FINS) return sdHalfOutline(p, s, LANCE_FINS_OUTLINE);
    if (part == PART_HALO_HULL) return haloDistance(p, s);
    if (part == PART_CORSAIR_HULL) return sdHalfOutline(p, s, CORSAIR_OUTLINE);
    if (part == PART_KITE) return sdHalfOutline(p, s, KITE_OUTLINE);
    if (part == PART_CAPSULE) {             // a stripe along +x: half length s.x, radius s.y
        float a = max(s.x - s.y, 0.0);
        return length(vec2(p.x - clamp(p.x, -a, a), p.y)) - s.y;
    }
    return (length(p / s) - 1.0) * min(s.x, s.y);     // PART_ELLIPSE
}

// 1 where a line `width` wide spans at least two pixels, fading to 0 below one: fine detail
// shows when the ship is drawn large and steps aside at the game's size.
float detail(vec2 p, float width) {
    float px = max(fwidth(p.x), fwidth(p.y));
    return smoothstep(1.0, 2.0, width / max(px, 1e-6));
}

// A hull: a bright neon rim of width `rim`, a dim body, a faint ridge along the centre line and,
// when large, an inset panel line. Outside the hull (d > 0) it is the rim's colour, which tints the halo.
vec3 hullShade(vec2 p, vec2 s, float d, vec3 rgb, float rim, float panel) {
    float edge = smoothstep(-rim, 0.0, d);
    float k = mix(0.38, 1.4, edge);
    float line = 0.3 * rim;
    k += panel * (1.0 - smoothstep(0.0, line, abs(d + 2.2 * rim))) * detail(p, line);
    k += 0.25 * (1.0 - smoothstep(0.0, 0.35 * s.y, abs(p.y))) * (1.0 - edge);
    return rgb * k;
}

// The part's colour at p (d is its distance there): rgb is the instance's colour.
vec3 shipPartShade(int part, vec2 p, vec2 s, float d, vec3 rgb) {
    if (part == PART_KESTREL_HULL) return hullShade(p, s, d, rgb, 0.12 * s.x, 0.45);
    if (part == PART_MANTA_HULL) return hullShade(p, s, d, rgb, 0.12 * s.y, 0.45);
    if (part == PART_LANCE_HULL) return hullShade(p, s, d, rgb, 0.12 * s.x, 0.45);
    if (part == PART_LANCE_FINS) return hullShade(p, s, d, rgb, 0.14 * s.y, 0.45);
    if (part == PART_CORSAIR_HULL) return hullShade(p, s, d, rgb, 0.17 * s.y, 0.45);
    if (part == PART_HALO_HULL) {
        float r = length(p) / s.x;
        if (r > 0.5 * (HALO_DISC + HALO_RING - HALO_RING_HALF) || p.x > HALO_RING * s.x * 0.9) {
            // the ring and prow: bright, and whiter towards the front so the heading reads
            float front = smoothstep(0.2, 0.95, p.x / max(length(p), 1e-6));
            vec3 white = vec3(dot(rgb, vec3(0.2126, 0.7152, 0.0722)));
            return mix(rgb * 1.3, white * 1.8, 0.7 * front);
        }
        // the disc: dark, with a bright rim and a glow rising towards the core
        float glow = 1.0 - smoothstep(0.0, HALO_DISC * s.x, length(p));
        return hullShade(p, s, length(p) - HALO_DISC * s.x, rgb, 0.1 * s.x, 0.0) * (0.75 + 0.5 * glow);
    }
    // the small parts (canopies, stripes, cores): nearly flat, a little brighter at the edge
    float edge = smoothstep(-0.4 * min(s.x, s.y), 0.0, d);
    return rgb * mix(0.85, 1.2, edge);
}
