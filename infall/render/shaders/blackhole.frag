#version 330 core
// Infall: a non-spinning black hole, its accretion disk, the sky behind it, and the play
// plane with everything in the game on it.
//
// Units: Schwarzschild radius r_s = 1 (event horizon r = 1, photon sphere r = 1.5,
// innermost stable orbit r = 3). Every pixel follows its light ray backwards from the
// camera. The bending rule and the step sizes are the ones in infall/render/lens.py, which
// tests/test_blackhole_physics.py checks against textbook values; lens.first_plane_hit()
// repeats this ray on the CPU for aiming.
//
// The companion: in sector 4 a second, smaller hole circles the first (sim/companion.py), and
// each ray feels both holes' bends added together; lens.first_plane_hit_companion() repeats that
// ray for aiming. Its code sits in #if COMPANION blocks. With COMPANION 0 this is the one-hole
// shader as it was before, and while the companion is away (uCompanion.w = 0) the game's pass
// must draw exactly what that one draws, pixel for pixel (tools/check_companion.py).
#define COMPANION 1
//
// The shock wave: when the shove pulse bursts (sim/pulse.py), the plane's picture round it is pushed
// outward for a moment, where the ripple is done. Its code sits in #if SHOCK blocks. With SHOCK 0
// this is the shader as it was before, and while no pulse is live (uShockPush = 0) the game's pass
// must draw exactly what that one draws, pixel for pixel (tools/check_companion.py).
#define SHOCK 1

in vec2 vUV;
out vec4 fragColor;

uniform vec2  uResolution;
uniform vec3  uCamPos;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform vec3  uCamForward;
uniform float uTanHalfFov;
uniform float uTime;

uniform int   uMaxSteps;
uniform float uStepScale;
uniform float uMinStep;
uniform float uMaxStepFrac;
uniform float uBoundRadius;

uniform float uDiskInner;
uniform float uDiskOuter;
uniform float uTempPeak;        // largest value of the raw temperature profile
uniform float uDiskHeat;        // how hot the disk looks: at 1 its hottest gas is white-gold
uniform float uDiskBrightness;
uniform float uSpinSpeed;
uniform float uDoppler;         // 0 = no Doppler/gravity shift, 1 = full
uniform float uColourShift;     // how much of the shift reaches the colour (it always reaches the brightness)
uniform float uBeaming;         // the gas coming toward us is brighter by the shift to this power
uniform float uRingGlow;        // the photon ring's brightness
uniform float uRingFlash;       // extra brightness on the ring while gas falls in (moments.py)
const int FLARES = 4;
uniform vec4  uFlares[FLARES];  // gas lit up where something fell in (moments.py):
                                // angle at birth (rad), age (s, < 0: none), strength, radius (r_s)
uniform float uFlareLinger[FLARES]; // how much more slowly each one fades than a swallow's (1/s): 0 for what was
                                // swallowed, 1/0.8 - 1/its fade for an enemy the tides tore apart (moments.py)
uniform vec3  uRipple;          // the ripple when the hole grows (moments.py): its crest's radius
                                // (r_s, < 0: none), its strength (0 to 1) and its width (r_s)
uniform float uDiskFlash;       // the disk is brighter by this share while the hole grows
uniform float uInflowGlow;      // the faint gas spiralling in across the play area

uniform float uStarBrightness;
uniform float uStarSize;        // radians
uniform samplerCube uSky;       // the smooth sky, baked at start-up (sky.py, sky.glsl)
uniform float uSkyBrightness;
uniform float uSkyTexelAngle;   // radians one texel of uSky spans
uniform int   uDebug;           // 1 = which image of the disk each pixel sees; 2 = where the
                                // ray first crosses the plane (x, z, 1), for checking aiming
#if COMPANION
uniform vec4  uCompanion;       // the companion hole: its centre (r_s of the main hole), and its own
                                // r_s (w; 0: away, and the loop is the one hole's)
uniform float uCompanionFrac;   // its step far out, as a share of the distance to it
#endif
#if SHOCK
uniform vec4  uShock;           // the pulse's shock wave (moments.py): its centre (x, z), its front's
                                // radius and its width, all in r_s
uniform float uShockPush;       // how far the front pushes the plane's picture outward now (r_s; 0: none)
#endif

// hashes, value noise, fbm, blackbody()
#include "common.glsl"

// ------------------------------------------------------------------ sky
// starField(dir, pixelAngle): the stars, per pixel
#include "stars.glsl"

// The baked sky along dir. The detail level comes from how much sky the pixel covers, so where
// the lens squeezes a wide patch of sky into one pixel (near the shadow's edge) it is averaged,
// not sampled at random.
vec3 skyLight(vec3 dir, float pixelAngle) {
    float lod = log2(max(pixelAngle / uSkyTexelAngle, 1.0));
    return textureLod(uSky, dir, lod).rgb * uSkyBrightness;
}

// ------------------------------------------------------------------ disk
// Thin-disk temperature, scaled so the peak is 1 (lens.disk_temperature).
float diskTemperature(float r) {
    float x = uDiskInner / r;
    return pow(x, 0.75) * pow(max(1.0 - sqrt(x), 0.0), 0.25) / uTempPeak;
}

// How much light the disk blocks at radius r. A thin accretion disk is opaque (optically
// thick); only its fading rims let light through.
float diskAlpha(float r) {
    float edges = smoothstep(uDiskInner, uDiskInner + 0.7, r)
                * (1.0 - smoothstep(uDiskOuter * 0.75, uDiskOuter, r));
    return clamp(edges, 0.0, 1.0);
}

// The swirling gas. It orbits faster near the hole (Kepler), so a pattern carried along with
// it winds tighter for ever: after a minute or two it is finer than a pixel and shimmers.
// Instead two copies of the pattern take turns. Each winds for WIND_PERIOD seconds, then
// restarts as a fresh pattern while its weight is zero, and the two cross-fade (the flow-map
// trick from Vlachos, "Water Flow in Portal 2", SIGGRAPH 2010).
const float WIND_START = 4.0;    // seconds of winding a copy starts with
const float WIND_PERIOD = 12.0;

// Noise space is squeezed across the orbit (GAS_ALONG round it, GAS_ACROSS per r_s out), so the
// gas lies in long streaks along its orbit even before the winding draws them out.
const float GAS_ALONG = 2.2;
const float GAS_ACROSS = 4.5;

// Where a disk point is in noise space for copy 0 or 1, and how much that copy counts now.
vec3 gasCoord(vec3 hit, float copy, out float weight) {
    float cycle = uTime / WIND_PERIOD + 0.5 * copy;
    float phase = fract(cycle);
    weight = 1.0 - abs(2.0 * phase - 1.0);           // 0 at a restart, 1 halfway through
    float r = length(hit.xz);
    float omega = sqrt(0.5 / (r * r * r));            // how fast the gas at r goes round
    float phi = atan(hit.z, hit.x) - (WIND_START + phase * WIND_PERIOD) * uSpinSpeed * omega;
    vec3 fresh = 64.0 * hash33(vec3(floor(cycle), copy, 5.0));   // a new pattern each cycle
    return vec3(cos(phi) * GAS_ALONG, sin(phi) * GAS_ALONG, r * GAS_ACROSS) + fresh;
}

// fbm whose octaves fade to their average once their blobs get smaller than about two
// pixels, so they can't shimmer. footprint = how much noise space one pixel covers.
float fbmFiltered(vec3 p, int octaves, float footprint) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < octaves; ++i) {
        float keep = 1.0 - smoothstep(0.25, 0.5, footprint);
        sum += amp * mix(0.5, valueNoise(p), keep);
        p = p * 2.03 + vec3(17.1, 31.7, 7.3);
        footprint *= 2.03;
        amp *= 0.5;
    }
    return sum;
}

// The gas pattern, 0 to about 1: soft clumps, and over them thin bright filaments where the
// finer noise crosses its middle value. A filament is a line, so once the noise is too fine
// for the pixel its lines are replaced by their average brightness rather than left to flicker.
float gasDensity(vec3 q, float footprint) {
    float clumps = smoothstep(0.30, 0.72, fbmFiltered(q, 4, footprint));
    vec3 fq = q * vec3(1.7, 1.7, 3.1) + 11.0;
    float fine = fbmFiltered(fq, 3, footprint * 3.1);
    float line = pow(1.0 - abs(2.0 * fine - 1.0), 6.0);
    line = mix(0.18, line, 1.0 - smoothstep(0.12, 0.35, footprint * 3.1));
    return 0.62 * clumps + 0.75 * line * (0.4 + 0.6 * clumps);
}

// Rings in the disk, like the grooves of a record: brightness that varies with the radius
// alone, so the orbit carries them round unchanged. footprint = how much of GROOVE_SCALE's
// noise one pixel covers; the finest rings fade to their average first.
const float GROOVE_SCALE = 6.0;      // rings per r_s, roughly, in the coarsest layer
float diskNoise1(float x) {
    float i = floor(x);
    float f = fract(x);
    return mix(hash13(vec3(i, 3.7, 9.1)), hash13(vec3(i + 1.0, 3.7, 9.1)), f * f * (3.0 - 2.0 * f));
}
float diskGrooves(float r, float footprint) {
    float x = r * GROOVE_SCALE;
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        float keep = 1.0 - smoothstep(0.25, 0.5, footprint);
        sum += amp * mix(0.5, diskNoise1(x), keep);
        x = x * 2.31 + 5.7;
        footprint *= 2.31;
        amp *= 0.5;
    }
    return smoothstep(0.15, 0.85, sum / 0.9375);     // 0.9375: the four amplitudes' sum
}

// The disk's colour by how hot it looks: 1 is its hottest gas, seen at rest. Deep red at the
// cool rim, through orange and gold to white-gold, and blue-white where the inner gas rushes
// toward us. Hand-picked stops, brightest channel at 1; the brightness is set apart.
const int HEAT_STOPS = 7;
const float HEAT_AT[HEAT_STOPS] = float[](0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.40);
const vec3 HEAT_COLOUR[HEAT_STOPS] = vec3[](
    vec3(0.55, 0.05, 0.012),     // ember red
    vec3(1.00, 0.19, 0.035),     // red-orange
    vec3(1.00, 0.40, 0.09),      // orange
    vec3(1.00, 0.64, 0.24),      // gold
    vec3(1.00, 0.84, 0.54),      // pale gold
    vec3(1.00, 0.96, 0.88),      // white
    vec3(0.72, 0.84, 1.00));     // blue-white
vec3 diskColour(float heat) {
    vec3 c = HEAT_COLOUR[0];
    for (int i = 1; i < HEAT_STOPS; ++i)
        c = mix(c, HEAT_COLOUR[i], smoothstep(HEAT_AT[i - 1], HEAT_AT[i], heat));
    return c;
}

// How the light of gas orbiting at a point is shifted on its way to us, as a factor on its
// frequency (1: not at all). The gas orbits at v = sqrt(0.5 / (r - 1)) of light speed
// (r_s = 1). Gas moving toward us looks bluer and brighter, gas moving away redder and
// dimmer, and all of it is reddened by climbing out of the gravity well. rayDir is the ray's
// direction there, from the camera.
float orbitShift(vec3 hit, vec3 rayDir) {
    float r = max(length(hit.xz), 1.6);
    float v = min(sqrt(0.5 / (r - 1.0)), 0.9);
    vec3 orbitDir = normalize(vec3(-hit.z, 0.0, hit.x));
    float cosA = dot(orbitDir, -rayDir);              // the light travels against our ray
    float doppler = sqrt(1.0 - v * v) / (1.0 - v * cosA);
    float redshift = sqrt(1.0 - 1.0 / r);
    return mix(1.0, doppler * redshift, uDoppler);
}

// Light from the disk at a point. rayDir is the ray's direction there (from the camera
// towards the disk); density is the gas pattern there and grooves its rings.
vec3 diskEmission(vec3 hit, vec3 rayDir, float density, float grooves) {
    float temp = diskTemperature(length(hit.xz));
    float g = orbitShift(hit, rayDir);
    float structure = (0.30 + 0.95 * density) * (0.55 + 0.65 * grooves);
    float heat = uDiskHeat * pow(temp, 1.5) * mix(1.0, g, uColourShift) * (0.9 + 0.15 * density);
    float intensity = uDiskBrightness * pow(temp, 2.5) * pow(g, uBeaming) * structure;
    return diskColour(heat) * intensity;
}

// Gas lit up where something fell into the hole: a blue-white clump at the disk's inner
// edge, spilling into the dark gap inside it, that the orbit carries round and draws out into
// an arc as it cools and fades. The light it adds at a point.
const float PI = 3.14159265;
const float FLARE_GLOW = 5.0;
vec3 flareGlow(vec3 hit, vec3 rayDir) {
    float r = length(hit.xz);
    float phi = atan(hit.z, hit.x);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < FLARES; ++i) {
        vec4 f = uFlares[i];
        if (f.y < 0.0) continue;
        float omega = sqrt(0.5 / (f.w * f.w * f.w)) * uSpinSpeed;
        float along = mod(phi - f.x - omega * f.y + PI, 2.0 * PI) - PI;
        float arc = 0.12 + 0.5 * f.y;                   // radians: the shear draws it out
        float across = (r - f.w) / (0.45 + 0.15 * f.y);
        float life = smoothstep(0.0, 0.06, f.y) * exp(-f.y / 0.8);    // moments.flare_life()
        life *= exp(f.y * uFlareLinger[i]);             // a torn enemy's lasts longer; 0 leaves a swallow's as it is
        float light = f.z * life * (0.12 / arc) * exp(-0.5 * (along * along / (arc * arc) + across * across));
        sum += light * diskColour(1.3 - 0.45 * f.y);
    }
    return FLARE_GLOW * sum * pow(orbitShift(hit, rayDir), uBeaming);
}

// The photon ring: light that has gone round the hole close to the photon sphere (r = 1.5)
// before reaching us, seen as a thin bright line hugging the shadow. A ray's impact parameter
// (how far off the hole's centre it is aimed) stays the same all along it, and rays aimed
// within a hair of 3 sqrt(3) / 2 circle the hole before they leave.
const float CRITICAL_IMPACT = 2.5980762;
const float RING_WIDTH = 0.012;      // r_s, in impact parameter
vec3 photonRing(float impact, float impactPerPixel, float approaching) {
    float width = max(RING_WIDTH, 0.7 * impactPerPixel);     // never thinner than a pixel
    float d = (impact - CRITICAL_IMPACT) / width;
    float glow = uRingGlow * (1.0 + uRingFlash) * (RING_WIDTH / width) * exp(-0.5 * d * d);
    // The side where the ring's light goes round with the disk is brighter, as the disk is.
    glow *= mix(1.0, 1.0 + 0.7 * approaching, uDoppler);
    return glow * vec3(1.0, 0.86, 0.66);
}

// ------------------------------------------------------------------ the play plane
// Everything in the game lives on the plane y = 0, the disk's plane. It is drawn from above
// into uPlane (premultiplied colour, and coverage in alpha), and this shader looks it up
// wherever a ray crosses the plane, so ships and shots are seen through the bent light too.
uniform sampler2D uPlane;
uniform int   uPlaneOn;
uniform float uPlaneHalf;   // uPlane covers -uPlaneHalf..uPlaneHalf in x and z (r_s units)
uniform float uPlaneGain;   // brightness of what is on the plane

// The gas falling in from far away: two faint arms that wind in toward the disk across the
// play area, deep red near the disk and cool violet far out. The arms turn slowly together
// and the gas in them drifts inward along them. Its light is kept far under everything in the
// game's (ships, shots, enemies), so it never hides them.
const float INFLOW_START = 12.0;     // r_s: where it comes out from under the disk's rim
const float INFLOW_PEAK = 17.0;      // r_s: where it is brightest
const float INFLOW_PITCH = 2.7;      // how tightly the arms wind (the cotangent of their pitch angle)
const float INFLOW_TURN = 0.02;      // how fast the arms turn, rad/s before uSpinSpeed
const float INFLOW_DRIFT = 0.05;     // how fast the gas drifts in, log radius per second

// Where a plane point is in the inflow's noise space (turning with the arms, drifting in).
vec3 inflowCoord(vec3 hit) {
    float turn = atan(hit.z, hit.x) - INFLOW_TURN * uSpinSpeed * uTime;
    float lr = log(max(length(hit.xz), 1e-3));
    return vec3(cos(turn) * 3.0, sin(turn) * 3.0, (lr + INFLOW_DRIFT * uTime) * 9.0);
}

vec3 inflowLight(vec3 hit, float r, vec3 q, float footprint) {
    float phi = atan(hit.z, hit.x);
    float arm = 0.5 + 0.5 * cos(2.0 * (phi + INFLOW_PITCH * log(r) - INFLOW_TURN * uSpinSpeed * uTime));
    arm *= arm;
    arm *= arm;                                                  // narrow arms, dark between them
    float gas = fbmFiltered(q, 3, footprint);
    float wisp = pow(1.0 - abs(2.0 * gas - 1.0), 5.0);         // thin threads of gas along the arms
    wisp = mix(0.15, wisp, 1.0 - smoothstep(0.12, 0.35, footprint));
    float fall = smoothstep(INFLOW_START, INFLOW_PEAK, r) * pow(INFLOW_PEAK / max(r, INFLOW_PEAK), 1.5)
               * (1.0 - smoothstep(0.8 * uPlaneHalf, 0.97 * uPlaneHalf, r));     // gone before the plane's edge
    float far = smoothstep(INFLOW_PEAK, 3.0 * INFLOW_PEAK, r);
    vec3 colour = mix(mix(vec3(1.0, 0.14, 0.08), vec3(0.75, 0.16, 0.55), smoothstep(0.0, 0.5, far)),
                      vec3(0.28, 0.34, 0.90), smoothstep(0.5, 1.0, far));   // crimson, magenta, violet-blue
    return uInflowGlow * fall * (0.08 + 0.92 * arm) * (0.2 + 1.3 * wisp) * colour;
}

// The ripple: a ring of gravitational waves spreading out from the hole when it grows. Where its
// crest passes, what is on the plane (ships, shots, the gas, the disk) is pushed out and back,
// more on two opposite sides than between (a nod to the waves' squeeze). The starlight seen through
// the plane is bent the same way, and the thin crest brightens the gas and the stars behind it,
// with only a faint light of its own, so it reads as the view rippling, not a painted ring.
const vec3  RIPPLE_TINT = vec3(0.55, 0.75, 1.0);
const float RIPPLE_LIFT = 1.5;     // at the crest what is behind is (1 + this) times brighter
const float RIPPLE_GLOW = 0.05;    // the crest's own light, so it shows on empty sky too
const float RIPPLE_PUSH = 0.3;     // the push per unit of wave, as a share of the ripple's width: 0.9 u
                                   // at any hole size. In r_s it folded the plane over at bigger holes.
const float RIPPLE_BEND = 0.0108;  // radians the starlight through the plane turns per unit of wave
const float RIPPLE_CREST = 0.1;    // the crest's width (sigma) as a share of the ripple's: 0.3 u
// The wave where a plane point is: positive ahead of the crest (pushed out), negative behind it
// (pushed back), zero at the crest itself, and scaled by the ripple's strength.
float rippleWave(vec2 xz) {
    if (uRipple.x < 0.0) return 0.0;
    float r = length(xz);
    float d = (r - uRipple.x) / uRipple.z;
    float lobes = 0.6 + 0.4 * cos(2.0 * atan(xz.y, xz.x) - 0.12 * r);
    return uRipple.y * exp(-0.5 * d * d) * sin(2.4 * d) * lobes;
}
// How far out a plane point is pushed, r_s. Its steepest slope is 0.72 times the strength, under 1
// at every hole size, so the plane is never looked up backwards.
float rippleShift(vec2 xz) {
    return RIPPLE_PUSH * uRipple.z * rippleWave(xz);
}
// 0..1: how much of the crest is here. footprint: how much of the plane's radius one pixel
// covers (r_s). Where that is more than the crest's width, as far off at a small size, the
// crest is drawn that wide and dimmer by as much, so it never thins below a pixel and flickers.
float rippleCrest(vec2 xz, float footprint) {
    if (uRipple.x < 0.0) return 0.0;
    float sigma = RIPPLE_CREST * uRipple.z;
    float wide = max(sigma, footprint);
    float d = (length(xz) - uRipple.x) / wide;
    return uRipple.y * (sigma / wide) * exp(-0.5 * d * d);
}

#if SHOCK
// The shock wave: a second, movable slot beside the ripple's, centred on the pulse's burst (the
// ship) and not on the hole. Round its front the plane's picture is pushed straight out from that
// centre, most at the front and falling away either side of it, so the front reads as a lens
// sweeping outward: stretched behind it, squeezed ahead. moments.py repeats these numbers.
const float SHOCK_CORE = 1.6;      // inside this many widths of the centre the push eases to nothing,
                                   // so the ship that fired is not blown up with its own wave
const float SHOCK_BEND = 0.012;    // radians the starlight through the plane turns at the front, per
                                   // width the front pushes
// 0..1: how much of the front is at a plane point, and which way is outward from the centre there.
float shockWave(vec2 xz, out vec2 outward) {
    vec2 v = xz - uShock.xy;
    float rho = length(v);
    outward = v / max(rho, 1e-4);
    float d = (rho - uShock.z) / uShock.w;
    return exp(-0.5 * d * d) * smoothstep(0.0, SHOCK_CORE * uShock.w, rho);
}
// The plane point whose picture is seen at xz. The push's steepest slope is under 1 (moments.py
// keeps its push to 0.7 widths at most, which gives 0.9; tests/test_weapons_look.py checks), so the
// plane is never looked up backwards.
vec2 shockLookup(vec2 xz) {
    vec2 outward;
    return xz - uShockPush * shockWave(xz, outward) * outward;
}
#endif

// ------------------------------------------------------------------ main
// The first MAX_HITS crossings of the plane that can show something (the disk or the play
// area) are kept while the ray is traced, and shaded front to back afterwards.
const int MAX_HITS = 4;
vec3  gHitPos[MAX_HITS];
vec3  gHitDir[MAX_HITS];
int   gHitPass[MAX_HITS];   // which pass through the plane: 0 direct, 1 bent once round, ...
int   gHits = 0;
int   gPasses = 0;
float gDiskTransmit = 1.0;  // light the disk alone still lets through; near 0, nothing behind shows
vec3  gFirstCross = vec3(0.0);   // the first crossing of all, kept for the aiming check (uDebug 2)

bool inPlaneArea(vec3 p) { return uPlaneOn == 1 && max(abs(p.x), abs(p.z)) < uPlaneHalf; }

void crossPlane(vec3 hit, vec3 dir) {
    float r = length(hit.xz);
    bool disk = r > uDiskInner && r < uDiskOuter;
    if (gPasses == 0) gFirstCross = hit;
    if (gHits < MAX_HITS && gDiskTransmit > 0.005 && (disk || inPlaneArea(hit))) {
        gHitPos[gHits] = hit;
        gHitDir[gHits] = dir;
        gHitPass[gHits] = gPasses;
        gHits++;
        if (disk) gDiskTransmit *= 1.0 - diskAlpha(r);
    }
    gPasses++;
}

// How far along a straight ray from p in direction d the plane is (negative: never).
float planeT(vec3 p, vec3 d) { return abs(d.y) > 1e-7 ? -p.y / d.y : -1.0; }

#if COMPANION
float gNearR = 1e9;          // how close the ray came to the main hole, and to the companion
float gNearC = 1e9;
float gRingMain = 1e9;       // the ray's impact parameter about each hole, for its ring (set after the loop)
float gRingC = 1e9;

// Each ring is drawn from the ray's impact parameter about its hole, b = h / v_inf, as the one
// hole's is. With two holes neither h nor v stays the same along the ray, so b is read off the
// path, near the hole, where the other hole hardly bends it. A ray that got away turned round at
// its closest approach r, where for one hole b = r / sqrt(1 - size / r). That is at its least,
// the critical b, at the photon sphere (r = 1.5 size), which the rays at the shadow's edge skim,
// so the ring stays on the edge wherever the other hole has moved it.
float periImpact(float r, float size) { return r * inversesqrt(max(1.0 - size / r, 1e-6)); }
// A ray that fell in never turned round: its b comes from h^2 and v^2 where it ended. v_inf^2
// is v^2 less that hole's own share, size h^2 / r^3 (lens.py's energy); only their ratio
// counts, which leaves the shape of the path, so the other hole speeding the ray up drops out.
float ringImpact(float h2, float v2, float r, float size) {
    return sqrt(h2 / max(v2 - size * h2 / (r * r * r), 1e-6));
}

// The companion's photon ring, drawn as the main hole's is, from the ray's impact parameter
// about the companion.
vec3 companionRing() {
    float cm = max(uCompanion.w, 1e-6);
    float b = gRingC;
    float width = max(RING_WIDTH * cm, 0.7 * fwidth(b));
    float d = (b - CRITICAL_IMPACT * cm) / width;
    return uRingGlow * (RING_WIDTH * cm / width) * exp(-0.5 * d * d) * vec3(1.0, 0.86, 0.66);
}

#endif
void main() {
    vec2 ndc = (gl_FragCoord.xy / uResolution) * 2.0 - 1.0;
    float aspect = uResolution.x / uResolution.y;
    vec3 dir = normalize(uCamForward
                         + ndc.x * aspect * uTanHalfFov * uCamRight
                         + ndc.y * uTanHalfFov * uCamUp);
    // The ray's angular momentum about the hole: its length is the impact parameter, the same
    // all along the ray; its height says which way round the hole the ray goes.
    vec3 spin = cross(uCamPos, dir);
    float impact = length(spin);
    float impactPerPixel = fwidth(impact);
    float approaching = spin.y / max(impact, 1e-6);    // +1: its light goes round with the disk

    vec3 pos = uCamPos;
    vec3 vel = dir;
    bool captured = false;
    for (int k = 0; k < MAX_HITS; ++k) {
        gHitPos[k] = vec3(2.0 * uDiskInner, 0.0, 0.0);   // placeholders, never shaded
        gHitDir[k] = vec3(0.0, -1.0, 0.0);
        gHitPass[k] = 0;
    }

    // Outside the bound sphere light goes almost straight. It may cross the plane on its way
    // in; then it jumps to the sphere.
    bool enters = true;
    float camR2 = dot(pos, pos);
    float bound2 = uBoundRadius * uBoundRadius;
    if (camR2 > bound2) {
        float b = dot(pos, vel);
        float disc = b * b - (camR2 - bound2);
        enters = b < 0.0 && disc > 0.0;
        float tEnter = enters ? -b - sqrt(disc) : 1e30;
        float t = planeT(pos, vel);
        if (t > 0.0 && t < tEnter) crossPlane(pos + vel * t, vel);
        if (enters) pos += vel * tEnter;
    }

    if (enters) {
#if COMPANION
      if (uCompanion.w > 0.0) {
        // Two holes. The companion pulls by the main hole's rule, with its own size cm and the
        // ray's angular momentum about it: a = -1.5 cm hc^2 xc / |xc|^5. Neither h nor hc stays
        // the same along the ray now, so both are worked out again after each step, as
        // |x|^2 |v|^2 - (x.v)^2. The step is the smaller of the two holes' rules: near the
        // companion its rule is the main hole's scaled to its size, and far out it takes
        // uCompanionFrac of the distance to it, since its pull is cm times as strong.
        vec3 cc = uCompanion.xyz;
        float cm = uCompanion.w;
        float pullC = 1.5 * cm;
        float scaleC = uStepScale / cm;
        float minC = uMinStep * cm;
        vec3 xc = pos - cc;
        float r2 = dot(pos, pos);
        float c2 = dot(xc, xc);
        float v2 = dot(vel, vel);
        float pv = dot(pos, vel);
        float cv = dot(xc, vel);
        float h2 = max(r2 * v2 - pv * pv, 0.0);
        float hc2 = max(c2 * v2 - cv * cv, 0.0);
        float ir = inversesqrt(r2);
        float ic = inversesqrt(c2);
        vec3 acc = -(1.5 * h2 * (ir * ir) * (ir * ir) * ir) * pos - (pullC * hc2 * (ic * ic) * (ic * ic) * ic) * xc;
        captured = true;                           // unless it gets out within the step budget
        for (int i = 0; i < uMaxSteps; ++i) {
            float r = r2 * ir;
            float rc = c2 * ic;
            if (r < 1.0) break;                    // fell through the event horizon
            if (rc < cm) break;                    // fell through the companion's
            gNearR = min(gNearR, r);
            gNearC = min(gNearC, rc);
            if (r > uBoundRadius && pv > 0.0) { captured = false; break; }
            if (gDiskTransmit < 0.005) break;      // behind an opaque disk: nothing more to see
            float dt = min(min(max(uStepScale * r2, uMinStep), uMaxStepFrac * r),
                           min(max(scaleC * c2, minC), uCompanionFrac * rc));
            vec3 next = pos + vel * dt + 0.5 * acc * dt * dt;     // velocity Verlet
            vec3 nc = next - cc;
            r2 = dot(next, next);
            c2 = dot(nc, nc);
            ir = inversesqrt(r2);
            ic = inversesqrt(c2);
            vec3 nextAcc = -(1.5 * h2 * (ir * ir) * (ir * ir) * ir) * next
                           - (pullC * hc2 * (ic * ic) * (ic * ic) * ic) * nc;
            vel += 0.5 * (acc + nextAcc) * dt;
            if (pos.y * next.y < 0.0) crossPlane(mix(pos, next, pos.y / (pos.y - next.y)), normalize(vel));
            pos = next;
            acc = nextAcc;
            v2 = dot(vel, vel);
            pv = dot(pos, vel);
            cv = dot(nc, vel);
            h2 = max(r2 * v2 - pv * pv, 0.0);
            hc2 = max(c2 * v2 - cv * cv, 0.0);
        }
        float rEnd = r2 * ir;
        float rcEnd = c2 * ic;
        gRingMain = rEnd < 1.0 ? ringImpact(h2, v2, rEnd, 1.0) : periImpact(gNearR, 1.0);
        gRingC = rcEnd < cm ? ringImpact(hc2, v2, rcEnd, cm) : periImpact(gNearC, cm);
      } else {
#endif
        vec3 hv = cross(pos, vel);
        float h2 = dot(hv, hv);                    // stays constant along the ray
        float r2 = dot(pos, pos);
        vec3 acc = -1.5 * h2 * pos / (r2 * r2 * sqrt(r2));
        captured = true;                           // unless it gets out within the step budget
        for (int i = 0; i < uMaxSteps; ++i) {
            float r = length(pos);
            if (r < 1.0) break;                    // fell through the event horizon
            if (r > uBoundRadius && dot(pos, vel) > 0.0) { captured = false; break; }
            if (gDiskTransmit < 0.005) break;      // behind an opaque disk: nothing more to see
            float dt = min(max(uStepScale * r * r, uMinStep), uMaxStepFrac * r);
            vec3 next = pos + vel * dt + 0.5 * acc * dt * dt;     // velocity Verlet
            float n2 = dot(next, next);
            vec3 nextAcc = -1.5 * h2 * next / (n2 * n2 * sqrt(n2));
            vel += 0.5 * (acc + nextAcc) * dt;
            if (pos.y * next.y < 0.0) crossPlane(mix(pos, next, pos.y / (pos.y - next.y)), normalize(vel));
            pos = next;
            acc = nextAcc;
        }
#if COMPANION
      }
#endif
        // Out of the sphere again: straight on, and maybe across the plane once more.
        if (!captured) {
            float t = planeT(pos, vel);
            if (t > 0.0) crossPlane(pos + vel * t, normalize(vel));
        }
    }

    // Where the ray comes through the play area, the ripple bends and lifts the sky behind it.
    vec2 through = gHitPos[0].xz;
    float rippleOn = (gHits > 0 && inPlaneArea(gHitPos[0])) ? 1.0 : 0.0;
    vec2 outward = through / max(length(through), 1e-4);
    float wave = rippleOn * rippleWave(through);
    vec3 outDir = normalize(normalize(vel) - RIPPLE_BEND * wave * vec3(outward.x, 0.0, outward.y));
#if SHOCK
    if (uShockPush > 0.0) {                      // the shock wave turns the starlight behind its front too
        vec2 from;
        float front = rippleOn * shockWave(through, from) * uShockPush / uShock.w;
        outDir = normalize(outDir - SHOCK_BEND * front * vec3(from.x, 0.0, from.y));
    }
#endif
    float skyLift = 1.0 + RIPPLE_LIFT * rippleOn * rippleCrest(through, fwidth(length(through)));
    float pixelAngle = length(fwidth(outDir));   // how much sky one pixel covers after bending

    // Shade the crossings front to back. This happens here and not in the loop because the
    // plane lookups and the gas pattern need to know how much of the plane one pixel covers
    // (texture's automatic detail level, fwidth), and that only works outside the loop's
    // branches. Debug view: what reached us on the ray's 1st pass through the plane is red
    // (the direct image), 2nd pass green (bent under or over the hole), later passes blue.
    vec3 color = vec3(0.0);
    float transmit = 1.0;   // share of the light from further along the ray that still gets through
    vec3 debugColor = vec3(0.0);
    for (int k = 0; k < MAX_HITS; ++k) {
        vec3 h = gHitPos[k];
        float r0 = length(h.xz);
        h.xz *= max(r0 - rippleShift(h.xz), 0.0) / max(r0, 1e-4);   // what the ripple has pushed out to here
#if SHOCK
        if (uShockPush > 0.0) h.xz = shockLookup(h.xz);             // and what the pulse's shock wave has
#endif
        vec4 onPlane = texture(uPlane, h.xz / (2.0 * uPlaneHalf) + 0.5);
        float w0, w1;
        vec3 q0 = gasCoord(h, 0.0, w0);
        vec3 q1 = gasCoord(h, 1.0, w1);
        float f0 = length(fwidth(q0));
        float f1 = length(fwidth(q1));
        float rh = length(h.xz);
        float fr = fwidth(rh) * GROOVE_SCALE;
        float footprint = fwidth(length(gHitPos[k].xz));   // for the crest, which sits where the hit is
        vec3 qi = inflowCoord(h);
        float fi = length(fwidth(qi));
        if (k < gHits) {
            int pass = min(gHitPass[k], 2);
            if (inPlaneArea(h)) {                   // ships and shots sit on top of the gas
                color += transmit * onPlane.rgb * uPlaneGain;
                debugColor[pass] += transmit * onPlane.a;
                transmit *= 1.0 - onPlane.a;
                float crest = rippleCrest(gHitPos[k].xz, footprint);
                if (rh > INFLOW_START) color += transmit * (1.0 + RIPPLE_LIFT * crest) * inflowLight(h, rh, qi, fi);
                color += transmit * RIPPLE_GLOW * crest * RIPPLE_TINT;
            }
            if (rh > 1.0 && rh < 7.0) color += transmit * flareGlow(h, gHitDir[k]);
            if (rh > uDiskInner && rh < uDiskOuter) {
                float a = diskAlpha(rh);
                float density = w0 * gasDensity(q0, f0) + w1 * gasDensity(q1, f1);
                color += transmit * a * (1.0 + uDiskFlash) * diskEmission(h, gHitDir[k], density, diskGrooves(rh, fr));
                debugColor[pass] += transmit * a;
                transmit *= 1.0 - a;
            }
        }
    }

    vec3 sky = captured ? vec3(0.0) : starField(outDir, pixelAngle) + skyLight(outDir, pixelAngle);
#if COMPANION
    // With the companion in, the main hole's ring comes from the path too: the camera ray's
    // impact parameter would leave it where the shadow was before the companion bent the rays
    // on their way in. The derivative is taken out here, where every pixel runs it.
    float pathImpact = gRingMain;
    float pathPerPixel = fwidth(pathImpact);
    if (uCompanion.w > 0.0) { impact = pathImpact; impactPerPixel = pathPerPixel; }
#endif
    color += transmit * (sky * skyLift + photonRing(impact, impactPerPixel, approaching));
#if COMPANION
    if (uCompanion.w > 0.0) color += transmit * companionRing();
#endif
    if (uDebug == 1) color = debugColor + (captured ? 0.0 : 0.05) * transmit;   // sky dark grey, shadow black
    if (uDebug == 2) color = gPasses > 0 ? vec3(gFirstCross.x, gFirstCross.z, 1.0) : vec3(0.0);
    fragColor = vec4(color, 1.0);
}
