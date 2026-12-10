// The smooth sky behind the stars: whatever changes slowly across the sky (the galaxy's band,
// its dust, glowing clouds, distant galaxies). sky_bake.frag runs it once per texel of a 2048 px
// cube map at start-up (infall/render/sky.py), so it may be expensive, but nothing here may be
// finer than about four texels (skyFinest) or the bake blurs it. Included after common.glsl.
//
// skyColour(dir): linear RGB seen along dir (a unit vector; +y is up from the play plane, north
// is -z, east +x; the game's cameras look down and north). The black-hole shader multiplies it by
// LOOK["sky_brightness"] (0.5). Never negative: the cube map can't store that.
//
// What is where (longitude east of north, latitude above the play plane, degrees):
//   the band      a great circle that climbs from west to east across the north: through the core,
//                 then (0, -30), between where the usual camera and the title's see the hole
//   the core      (-32, -34): upper left for the usual camera, lower left for the title's
//   red clouds    glowing hydrogen along the band (skyNebulae)
//   blue clouds   dust round four bright stars (skyBeacons; stars.glsl draws the stars)
//   shells        four broken red and teal rings left by exploded stars (skyShells)
//   the spiral    (26, -30): upper right for the usual camera, lower right for the title's
//   an edge-on galaxy at (-13, -5), above the hole on the title
//   thin sheets of gas and dust away from the band, brighter behind the cameras: the lens wraps
//   that half of the sky round the hole
//
// Every name here starts with "sky": this file is pasted into other shaders.

// ------------------------------------------------------------------ the look, in one table
// The band. stars.glsl repeats skyBandPole, skyCoreDir and skyBeacons under star... names (the
// two files compile into different shaders); tests/test_sky_shaders.py checks they agree.
const vec3  skyBandPole = vec3(-0.274206, 0.828758, -0.487823);  // unit vector square to the band's plane
const vec3  skyCoreDir = vec3(-0.439323, -0.559193, -0.703064);  // unit vector to the galaxy's core, on the band
const vec3  skyBandEast = vec3(0.855457, -0.021528, -0.517426);  // along the band, a quarter turn east of the core
const float skyFinest = 0.0045;       // smallest noise cell, radians: about 4.5 texels of the cube map
const float skyBandLight = 0.150;     // the band's haze far from the core, at its middle
const float skyBandCoreGain = 1.35;   // how many times brighter the haze gets toward the core
const float skyBandThin = 0.085;      // half-thickness of the band far from the core (sine of the angle)
const float skyBandThick = 0.125;     // and toward the core
const vec3  skyBandCool = vec3(0.70, 0.83, 1.0);     // the haze's colour far from the core (young stars)
const vec3  skyBandWarm = vec3(1.0, 0.88, 0.72);     // and toward it (old stars)
const float skyCloudiness = 1.9;      // how strongly the haze clumps into star clouds
const float skyGrain = 0.09;          // fine mottling of the haze (unresolved stars)
const vec2  skyBulgeSize = vec2(0.23, 0.135);        // the core's bulge: half-length along the band, half-height
const float skyBulgeLight = 0.24;     // the bulge's middle
const float skyNucleusLight = 0.24;   // the small bright heart of the bulge
const float skyNucleusSize = 0.055;   // its radius
const vec3  skyBulgeTint = vec3(1.0, 0.74, 0.44);    // old, yellow-orange stars
// Dust: it only takes light away, blue most.
const float skyDustDepth = 1.0;       // overall strength of the dust
const float skyDustStretch = 2.6;     // how many times longer than tall the dust's shapes are
const float skyDustThin = 0.040;      // half-thickness of the dark lane along the band's middle
const float skyDustWide = 0.13;       // how far the fainter threads reach from the middle
const float skyDustWaver = 0.07;      // how far the lane wanders off the middle
const vec3  skyDustTint = vec3(0.72, 1.0, 1.38);     // how strongly dust dims red, green, blue
// Glowing clouds.
const vec3  skyHydrogenDeep = vec3(0.85, 0.07, 0.13);   // thin glowing hydrogen: deep red
const vec3  skyHydrogenPink = vec3(1.0, 0.24, 0.38);    // dense hydrogen: pink
const vec3  skyHydrogenRim = vec3(1.0, 0.58, 0.56);     // the bright rims
const vec3  skyReflectTint = vec3(0.22, 0.42, 1.0);     // starlight scattered by dust: blue
const float skyReflectLight = 0.24;   // a blue cloud's brightest part
const float skyWispLight = 0.05;      // faint red wisps all along the band
// (direction, radius in radians) of each red cloud, then its brightness.
const int   skyNebulaCount = 10;
const vec4  skyNebulae[10] = vec4[10](
    vec4(-0.263584, -0.514774, -0.815801, 0.075),   // between the core and north
    vec4(0.006501, -0.536632, -0.843792, 0.055),    // due north, between the two views of the hole
    vec4(0.255352, -0.458628, -0.851150, 0.085),    // north-east, the largest the cameras see
    vec4(0.682512, -0.207709, -0.700739, 0.060),    // east-north-east, at the title's right edge
    vec4(-0.650697, -0.553109, -0.520254, 0.090),   // west of the core
    vec4(-0.924560, -0.351032, -0.148210, 0.100),   // the rest are out of direct view: the lens
    vec4(0.949193, 0.185464, -0.254236, 0.110),     // brings them round the hole as arcs
    vec4(0.714552, 0.488868, 0.500424, 0.130),
    vec4(-0.761271, 0.103822, 0.640069, 0.120),
    vec4(-0.056804, 0.523661, 0.850031, 0.140));
const float skyNebulaLight[10] = float[10](0.50, 0.58, 0.55, 0.50, 0.52, 0.55, 0.55, 0.58, 0.55, 0.60);
// The bright stars that light the blue clouds (stars.glsl draws the stars themselves).
const int   skyBeaconCount = 4;
const vec3  skyBeacons[4] = vec3[4](
    vec3(-0.286788, -0.819152, -0.496732),   // (-30, -55): lower left for the usual camera
    vec3(0.513078, -0.087156, -0.853906),    // (31, -5): upper right on the title
    vec3(-0.634874, -0.156434, -0.756613),   // (-40, -9): left on the title
    vec3(0.612372, 0.707107, 0.353553));     // (120, 45): behind the cameras, for the lens
const float skyBeaconCloud = 0.075;   // radius of a blue cloud, radians
// (direction, radius in radians) of the shells left by exploded stars, away from the band.
const int   skyShellCount = 4;
const vec4  skyShells[4] = vec4[4](
    vec4(0.212527, -0.874620, -0.435744, 0.070),    // (26, -61): lower right for the usual camera
    vec4(0.224095, 0.087156, -0.970662, 0.085),     // (13, 5): above the hole on the title
    vec4(-0.469846, -0.342020, 0.813798, 0.120),    // behind the cameras, for the lens
    vec4(0.409576, -0.573576, 0.709406, 0.110));
const float skyShellLight = 0.34;     // a shell's brightest threads
const vec3  skyOxygen = vec3(0.10, 0.62, 0.60);      // glowing oxygen: teal
// Thin sheets of gas and dust far from the band, lit faintly by the whole galaxy.
const float skyCirrusLight = 0.150;   // its brightest wisps
const float skyCirrusBehind = 1.7;    // this much more again above the play plane, where only the lens looks
const vec3  skyCirrusTint = vec3(0.42, 0.52, 0.80);  // grey-blue
// The galaxies.
const vec3  skySpiralDir = vec3(0.379641, -0.500000, -0.778378);   // the spiral, at (26, -30)
const float skySpiralSize = 0.045;    // radius of its disc, radians (about 5 degrees across)
const float skySpiralTurn = 0.6;      // which way its long axis points, radians
const float skySpiralFlat = 0.52;     // short axis over long axis: how far it is tipped from face-on
const vec3  skyEdgeOnDir = vec3(-0.224095, -0.087156, -0.970662);  // the edge-on galaxy, at (-13, -5)
const float skyEdgeOnSize = 0.026;    // radius of its disc, radians
const float skyEdgeOnTurn = -0.45;    // which way its long axis points, radians
const float skyEdgeOnFlat = 0.24;     // short axis over long axis: nearly edge-on
const float skyGalaxyWind = 2.6;      // how tightly the arms wind (1 / tan of their pitch)
const float skyGalaxyCoreLight = 0.9; // a galaxy's core
const float skyGalaxyArmLight = 0.34; // its arms near the core
const vec3  skyGalaxyCoreTint = vec3(1.0, 0.80, 0.55);   // old stars: warm
const vec3  skyGalaxyArmTint = vec3(0.62, 0.78, 1.0);    // young stars: bluish

// ------------------------------------------------------------------ noise
// Turns and doubles the noise between octaves, so its grid never lines up with itself.
const mat3 skyTurn = mat3(0.00, 1.616, 1.212, -1.616, 0.727, -0.970, -1.212, -0.970, 1.293);

// Smooth noise with no blocky look (gradient noise), about -1..1, mostly within +-0.6.
float skyNoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = p - i;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n000 = dot(hash33(i) - 0.5, f);
    float n100 = dot(hash33(i + vec3(1.0, 0.0, 0.0)) - 0.5, f - vec3(1.0, 0.0, 0.0));
    float n010 = dot(hash33(i + vec3(0.0, 1.0, 0.0)) - 0.5, f - vec3(0.0, 1.0, 0.0));
    float n110 = dot(hash33(i + vec3(1.0, 1.0, 0.0)) - 0.5, f - vec3(1.0, 1.0, 0.0));
    float n001 = dot(hash33(i + vec3(0.0, 0.0, 1.0)) - 0.5, f - vec3(0.0, 0.0, 1.0));
    float n101 = dot(hash33(i + vec3(1.0, 0.0, 1.0)) - 0.5, f - vec3(1.0, 0.0, 1.0));
    float n011 = dot(hash33(i + vec3(0.0, 1.0, 1.0)) - 0.5, f - vec3(0.0, 1.0, 1.0));
    float n111 = dot(hash33(i + vec3(1.0, 1.0, 1.0)) - 0.5, f - vec3(1.0, 1.0, 1.0));
    return 2.6 * mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
                     mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

// Layered noise, about -0.6..0.6.
float skyFbm(vec3 p, int octaves) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * skyNoise(p);
        p = skyTurn * p + 11.3;
        amp *= 0.5;
    }
    return sum;
}

// Layered noise folded into thin bright threads, 0..1.
float skyThreads(vec3 p, int octaves) {
    float sum = 0.0;
    float amp = 0.5;
    float total = 0.0;
    for (int i = 0; i < octaves; ++i) {
        float r = 1.0 - min(3.0 * abs(skyNoise(p)), 1.0);
        sum += amp * r * r;
        total += amp;
        p = skyTurn * p + 11.3;
        amp *= 0.5;
    }
    return sum / max(total, 1e-6);
}

// How many octaves fit before the noise gets finer than the cube map shows, starting from
// cells of the given size (radians).
int skyOctaves(float cell) {
    return int(clamp(1.0 + floor(log2(cell / skyFinest)), 1.0, 7.0));
}

// Three noises at once: a push that bends other noise into swirls.
vec3 skyWarp(vec3 p, int octaves) {
    return vec3(skyFbm(p + 13.0, octaves), skyFbm(p + 29.0, octaves), skyFbm(p + 47.0, octaves));
}

// ------------------------------------------------------------------ the band
// The share of light the galaxy's dust lets through along dir, per colour. height is how far
// dir is above the band (the sine of the angle), toCore 0..1 how near the core's side.
vec3 skyDust(vec3 dir, float height, float toCore) {
    if (abs(height) > 0.5) return vec3(1.0);
    vec3 q = dir + (skyDustStretch - 1.0) * height * skyBandPole;   // stretched along the band
    vec3 warp = skyWarp(q * 2.4, 4);
    float h = height - skyDustWaver * warp.x;
    float thin = mix(0.7, 1.4, toCore) * skyDustThin;
    float lane = exp(-h * h / (thin * thin));
    float wide = exp(-h * h / (skyDustWide * skyDustWide));
    float threads = skyThreads(q * 5.5 + 1.5 * warp + 5.0, 5);
    float clouds = smoothstep(0.0, 0.3, skyFbm(q * 3.3 + 1.1 * warp + 50.0, 5));
    float knots = smoothstep(0.12, 0.34, skyFbm(q * 9.0 + 0.8 * warp + 90.0, 4));
    float depth = lane * (0.35 + 2.4 * threads + 1.6 * clouds)
                + wide * (1.5 * threads * clouds + 1.3 * knots * clouds);
    return exp(-skyDustDepth * depth * skyDustTint);
}

// The band's haze of far stars and the core's bulge, before dust. along is how far dir is
// along the band from the core (the sine of that angle, east positive).
vec3 skyBand(vec3 dir, float height, float along, float toCore) {
    float thick = mix(skyBandThin, skyBandThick, toCore);
    float disc = exp(-height * height / (thick * thick));
    float halo = exp(-height * height / (3.5 * thick * thick));
    float level = skyBandLight * (1.0 + (skyBandCoreGain - 1.0) * toCore * toCore);
    float clouds = clamp(1.0 + skyCloudiness * (skyFbm(dir * 6.0 + 2.0, 5) + 0.5 * skyFbm(dir * 25.0 + 9.0, 4)), 0.3, 2.2);
    float grain = 1.0 + skyGrain * skyNoise(dir * (1.0 / skyFinest));
    vec3 light = mix(skyBandCool, skyBandWarm, toCore) * (level * (0.88 * disc + 0.12 * halo) * clouds * grain);

    vec2 b = vec2(along, height) / skyBulgeSize;
    float facing = smoothstep(0.0, 0.5, dot(dir, skyCoreDir));
    float bulge = exp(-dot(b, b));
    float nucleus = exp(-(along * along + height * height) / (skyNucleusSize * skyNucleusSize));
    light += skyBulgeTint * (facing * (skyBulgeLight * bulge * (0.75 + 0.25 * clouds) * grain + skyNucleusLight * nucleus));
    return light;
}

// ------------------------------------------------------------------ glowing clouds
// One soft, ragged cloud round centre, for the offset p from it in radii. Returns how dense the
// gas is along that line (0 to about 1.5, most near the middle). threads is 0..1 along its
// wisps, dark 0..1 where dust sits in front of it, and rim 0..1 along that dust's lit edge.
float skyCloud(vec3 p, float radius, float seed, out float threads, out float dark, out float rim) {
    float d2 = dot(p, p);
    float window = max(1.0 - 0.25 * d2, 0.0);                // nothing beyond two radii
    int octaves = skyOctaves(radius / 1.4);
    vec3 q = p * 1.4 + seed;
    vec3 warp = skyWarp(q, 3);
    float body = skyFbm(q + 1.2 * warp, octaves);
    threads = skyThreads(q * 1.8 + 1.7 * warp + 5.0, max(octaves - 1, 1));
    float dust = skyFbm(q * 1.25 + 0.9 * warp + 90.0, octaves);
    dark = smoothstep(0.07, 0.30, dust);
    float edge = (dust - 0.04) / 0.07;
    rim = exp(-edge * edge);
    return max(exp(-1.3 * d2) * (0.62 + 1.7 * body), 0.0) * window * window;
}

// A cloud of glowing hydrogen: deep red where the gas is thin, pink where it is dense (gas
// glows as the square of its density), with wisps, dark dust in front and pale lit rims.
vec3 skyEmission(vec3 dir, vec3 centre, float radius, float seed) {
    vec3 p = (dir - centre) / radius;
    if (dot(p, p) >= 4.0) return vec3(0.0);
    float threads, dark, rim;
    float dens = skyCloud(p, radius, seed, threads, dark, rim);
    float glow = dens * dens * (0.45 + 1.1 * threads) + 0.10 * dens;
    float edge = rim * dens * (0.3 + 0.7 * threads);
    vec3 col = mix(skyHydrogenDeep, skyHydrogenPink, smoothstep(0.08, 0.9, glow)) * glow * (1.0 - 0.92 * dark)
             + skyHydrogenRim * (0.55 * edge);
    return col;
}

// A cloud of dust lit blue by the bright star at its centre: soft, brightest near the star.
vec3 skyReflection(vec3 dir, vec3 centre, float seed) {
    vec3 p = (dir - centre) / skyBeaconCloud;
    float d2 = dot(p, p);
    if (d2 >= 4.0) return vec3(0.0);
    float threads, dark, rim;
    float dens = skyCloud(p, skyBeaconCloud, seed, threads, dark, rim);
    float near = 1.0 / (1.0 + 4.0 * d2);
    float glow = dens * near * (0.45 + 0.75 * threads) * (1.0 - 0.75 * dark) + 0.12 * dens * rim;
    return skyReflectTint * (skyReflectLight * glow);
}

// What is left of an old exploded star: a thin broken shell of threads, red hydrogen and teal
// oxygen.
vec3 skyShell(vec3 dir, vec3 centre, float radius, float seed) {
    vec3 p = (dir - centre) / radius;
    float d2 = dot(p, p);
    if (d2 >= 2.25) return vec3(0.0);
    int octaves = skyOctaves(radius / 2.0);
    vec3 q = p * 2.0 + seed;
    vec3 warp = skyWarp(q * 0.6, 3);
    float r = sqrt(d2) + 0.25 * warp.x;                      // a wobbly ring
    float outer = (r - 0.85) / 0.20;
    float inner = (r - 0.4) / 0.35;
    float shell = exp(-outer * outer) + 0.2 * exp(-inner * inner);
    float threads = skyThreads(q + 1.7 * warp, octaves);
    float gaps = smoothstep(-0.28, 0.12, warp.y);            // parts of the shell are missing
    vec3 tint = mix(skyHydrogenDeep, skyOxygen, smoothstep(-0.10, 0.10, warp.z));
    float window = 1.0 - d2 / 2.25;
    return tint * (shell * threads * sqrt(threads) * gaps * min(3.0 * window, 1.0));
}

// ------------------------------------------------------------------ galaxies
// A spiral galaxy seen at a slant: a warm core, two bluish arms with dust on their inner edges
// and pink knots of new stars. size is its disc's radius, turn the direction of its long axis,
// squash its short axis over its long one.
vec3 skyGalaxy(vec3 dir, vec3 centre, float size, float turn, float squash, float seed) {
    vec3 d = dir - centre;
    if (dot(d, d) > 5.3 * size * size) return vec3(0.0);
    vec3 east = normalize(cross(centre, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(east, centre);
    vec2 s = vec2(dot(d, east), dot(d, up)) / size;
    float c = cos(turn);
    float sn = sin(turn);
    vec2 p = vec2(c * s.x + sn * s.y, (c * s.y - sn * s.x) / squash);   // the disc's own plane, seen face-on
    float r = length(p);
    float angle = atan(p.y, p.x);
    float detail = min(squash / 0.5, 1.0);        // a thin sliver can't show fine marks
    float lump = skyFbm(vec3(p * 2.6, seed), 3);
    float phase = 2.0 * (angle - skyGalaxyWind * log(max(r, 0.04))) + 4.0 * lump;
    float arms = pow(0.5 + 0.5 * cos(phase), 1.6);
    float lanes = pow(0.5 + 0.5 * cos(phase + 1.3), 3.0);              // dust on the arms' inner edges
    float knots = smoothstep(0.18, 0.42, skyNoise(vec3(p * 6.5, seed + 7.0))) * arms * detail;
    float outside = smoothstep(0.08, 0.30, r);                         // where the arms start
    float disc = exp(-3.1 * r) * (0.3 + 1.7 * arms * outside) * (1.0 - 0.55 * lanes * outside * detail);
    float core = exp(-r * r / 0.012) + 0.22 * exp(-r * r / 0.10);
    float fade = 1.0 - smoothstep(1.3, 2.2, r);
    vec3 col = skyGalaxyCoreTint * (skyGalaxyCoreLight * core)
             + skyGalaxyArmTint * (skyGalaxyArmLight * disc * (1.0 + 1.2 * lump))
             + skyHydrogenPink * (0.5 * skyGalaxyArmLight * knots * exp(-2.2 * r) * outside);
    return col * fade;
}

// ------------------------------------------------------------------ the whole sky
vec3 skyColour(vec3 dir) {
    float height = dot(dir, skyBandPole);
    float along = dot(dir, skyBandEast);
    float toCore = pow(max(dot(dir, skyCoreDir), 0.0), 2.5);

    vec3 dust = skyDust(dir, height, toCore);
    vec3 col = skyBand(dir, height, along, toCore) * dust;

    // Faint red wisps all along the band, behind most of the dust.
    float nearBand = exp(-height * height / (0.09 * 0.09));
    if (nearBand > 0.004) {
        vec3 q = dir + 1.2 * height * skyBandPole;
        float patches = smoothstep(0.05, 0.38, skyFbm(q * 4.3 + 70.0, 4));
        float wisps = skyThreads(q * 11.0 + 1.5 * skyWarp(q * 4.0, 3), 4);
        col += skyHydrogenDeep * (skyWispLight * nearBand * patches * (0.25 + 0.75 * wisps)) * dust;
    }

    // The red clouds sit among the dust: half of it is in front of them.
    vec3 halfDust = sqrt(dust);
    for (int i = 0; i < skyNebulaCount; ++i)
        col += skyNebulaLight[i] * skyEmission(dir, skyNebulae[i].xyz, skyNebulae[i].w, 17.0 * float(i) + 3.0) * halfDust;
    for (int i = 0; i < skyBeaconCount; ++i)
        col += skyReflection(dir, skyBeacons[i], 23.0 * float(i) + 131.0);
    for (int i = 0; i < skyShellCount; ++i)
        col += skyShellLight * skyShell(dir, skyShells[i].xyz, skyShells[i].w, 19.0 * float(i) + 211.0);

    // Thin sheets of gas and dust away from the band: grey-blue dust in some parts of the sky,
    // faint red hydrogen in others.
    float offBand = smoothstep(0.08, 0.28, abs(height));
    if (offBand > 0.0) {
        vec3 push = skyWarp(dir * 1.5 + 300.0, 3);
        float sheet = smoothstep(-0.12, 0.40, skyFbm(dir * 2.6 + 1.6 * push + 200.0, 6));
        float wisps = skyThreads(dir * 5.0 + 2.0 * push + 40.0, 5);
        float kind = smoothstep(-0.08, 0.08, skyFbm(dir * 0.9 + 500.0, 2));
        float behind = 1.0 + skyCirrusBehind * smoothstep(-0.15, 0.45, dir.y);
        col += mix(skyCirrusTint, skyHydrogenDeep, kind) * (skyCirrusLight * behind * offBand * sheet * (0.3 + 0.7 * wisps));
    }

    col += skyGalaxy(dir, skySpiralDir, skySpiralSize, skySpiralTurn, skySpiralFlat, 4.0);
    col += skyGalaxy(dir, skyEdgeOnDir, skyEdgeOnSize, skyEdgeOnTurn, skyEdgeOnFlat, 31.0);
    return max(col, vec3(0.0));
}
