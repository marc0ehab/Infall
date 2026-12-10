// The stars, worked out per pixel along each bent ray, so they stay sharp where the lens
// magnifies the sky. Included by blackhole.frag and sky_panorama.frag after common.glsl. It runs
// for every pixel of every frame, so it must stay cheap: each layer looks at one cell only.
//
// The including shader declares these uniforms before the include:
//   uStarBrightness  overall brightness
//   uStarSize        a star's angular radius, radians
//
// starField(dir, pixelAngle): the light of the stars seen along dir (a unit vector), linear RGB.
// pixelAngle is how much sky one pixel covers there, in radians (after the lens bends it).
//
// The sky is cut into cubic cells, five times over (starLayers): coarse cells hold the few
// bright stars, fine cells the many faint ones. The stars crowd toward the galaxy's band and
// its core (sky.glsl paints both), and a few very bright ones carry four soft spikes.
//
// Every name here starts with "star": this file is pasted into other shaders.

// ------------------------------------------------------------------ the look, in one table
// The band, as in sky.glsl (skyBandPole, skyCoreDir, skyBeacons): the two files compile into
// different shaders, so the values are repeated; tests/test_sky_shaders.py checks they agree.
const vec3  starBandPole = vec3(-0.274206, 0.828758, -0.487823);  // unit vector square to the band's plane
const vec3  starCoreDir = vec3(-0.439323, -0.559193, -0.703064);  // unit vector to the galaxy's core, on the band
const float starOpenSky = 0.42;       // how crowded the sky is far from the band (1 fills a layer's occupancy)
const float starBandCrowd = 1.5;      // added at the band's middle
const float starBandWidth = 0.17;     // how far the crowding reaches from the band's middle (sine of the angle)
const float starCoreCrowd = 1.6;      // times this much more again at the core
const float starCoreWidth = 0.38;     // how far the core's crowding reaches, radians
// One row per layer: cells across the unit cube, the share of cells that hold a star where the
// crowding is 1 (the band's edge), the margin a star keeps from its cell's walls (share of the
// cell), a seed.
const int   starLayerCount = 5;
const vec4  starLayers[5] = vec4[5](
    vec4(16.0, 0.55, 0.25, 1.0),      // about 170 stars: the brightest, with spikes
    vec4(67.0, 0.36, 0.09, 2.0),      // about 8 thousand
    vec4(151.0, 0.40, 0.12, 3.0),     // about 36 thousand
    vec4(293.0, 0.50, 0.12, 4.0),     // about 165 thousand
    vec4(419.0, 0.56, 0.10, 5.0));    // about 425 thousand: the faintest
// Each layer's faintest and brightest star (light at the star's middle when uStarSize is one
// pixel or more). Within a layer the light follows a power law: many faint, few bright.
const vec2  starLight[5] = vec2[5](
    vec2(1.6, 30.0),
    vec2(0.14, 2.2),
    vec2(0.035, 0.35),
    vec2(0.011, 0.09),
    vec2(0.0055, 0.03));
const int   starCoarseLayers = 2;     // the first this many layers hold stars bright enough to need whole cells
const float starSmallest = 0.7;       // a star's smallest radius, pixels
const float starSlope = 1.05;         // the power law: light = faintest * chance^-slope
const float starCool = 2700.0;        // the coolest star, kelvin (orange-red)
const float starHot = 17000.0;        // the hottest (blue-white)
const float starColour = 0.8;         // how much of a star's colour shows (1 = the full blackbody colour)
const float starTooWide = 0.5;        // a layer fades out as its stars' glow nears this share of a cell
const float starSpikeLight = 0.020;   // a spike's light where it leaves the star, as a share of the star's
const float starSpikeLength = 0.0042; // the distance over which a spike fades to 1/e, radians
const float starSpikeWidth = 1.0;     // a spike's half-width, as a share of the star's radius (thinner would shimmer)
// The few named stars that light sky.glsl's blue clouds (skyBeacons): direction, then light.
const int   starBeaconCount = 4;
const vec3  starBeacons[4] = vec3[4](
    vec3(-0.286788, -0.819152, -0.496732),
    vec3(0.513078, -0.087156, -0.853906),
    vec3(-0.634874, -0.156434, -0.756613),
    vec3(0.612372, 0.707107, 0.353553));
const float starBeaconLight = 26.0;   // a beacon's light
const float starBeaconHeat = 15000.0; // and temperature, kelvin: blue-white, like the dust it lights
const float starBeaconSpikes = 0.022; // how far a beacon's spikes reach, radians

// How crowded the stars are along dir: starOpenSky far from the band, more in it.
float starCrowding(vec3 dir) {
    float height = dot(dir, starBandPole);
    float band = exp(-height * height / (starBandWidth * starBandWidth));
    float core = exp(-2.0 * (1.0 - dot(dir, starCoreDir)) / (starCoreWidth * starCoreWidth));
    return starOpenSky + starBandCrowd * band * (1.0 + starCoreCrowd * core);
}

// A star's colour at a temperature, kelvin.
vec3 starTint(float kelvin) {
    return mix(vec3(1.0), blackbody(kelvin), starColour);
}

// Four soft spikes round a star at starDir, for the offset d from it: level with the horizon
// and straight up and down. They fade to nothing at reach, so a cell's wall never cuts them.
float starSpikes(vec3 d, vec3 starDir, float size, float reach) {
    vec3 level = normalize(cross(starDir, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(level, starDir);
    float u = dot(d, level);
    float v = dot(d, up);
    float width = starSpikeWidth * size;
    float across = exp(-abs(u) / starSpikeLength - v * v / (width * width))
                 + exp(-abs(v) / starSpikeLength - u * u / (width * width));
    float window = max(1.0 - (u * u + v * v) / (reach * reach), 0.0);
    return starSpikeLight * across * window * window;
}

// One layer of stars: the sky is cut into cells and some cells hold one star. size is a star's
// radius on this pixel (starSize), crowd how crowded the sky is at dir; the coarse layers work
// that out again at their own cell's middle, so a bright star is never drawn in half a cell.
vec3 starLayer(vec3 dir, float size, float crowd, int index) {
    vec4 layer = starLayers[index];
    float fade = 1.0 - smoothstep(0.5 * starTooWide, starTooWide, size * layer.x);
    if (fade <= 0.0) return vec3(0.0);

    vec3 cell = floor(dir * layer.x);
    vec3 rnd = hash33(cell + layer.w);
    if (index < starCoarseLayers) crowd = starCrowding(normalize(cell + 0.5));
    float odds = min(layer.y * crowd, 1.0);
    if (rnd.x > odds) return vec3(0.0);

    // One hash a cell keeps this cheap, so its three numbers are stretched: multiplied up, their
    // fractions place the star, and how far under the odds the first fell sets its light.
    vec3 starDir = normalize(cell + fract(rnd * vec3(157.31, 61.73, 113.97)));
    vec3 inCell = starDir * layer.x - cell;
    if (any(lessThan(inCell, vec3(layer.z))) || any(greaterThan(inCell, vec3(1.0 - layer.z))))
        return vec3(0.0);                           // too near a wall: its glow would be cut

    vec3 d = dir - starDir;
    float x = dot(d, d) / (size * size);
    bool spiked = index == 0;
    if (x > 14.0 && !spiked) return vec3(0.0);      // outside the glow: nothing to add
    // When a star is spread wider than uStarSize its peak drops, so the total light stays the same.
    float spread = (uStarSize * uStarSize) / (size * size);
    float light = min(starLight[index].x * pow(max(rnd.x / odds, 1e-4), -starSlope), starLight[index].y);
    float glow = spread * exp(-min(x, 40.0));
    if (spiked) glow += sqrt(spread) * starSpikes(d, starDir, size, layer.z / layer.x);
    float kelvin = mix(starCool, starHot, rnd.y * rnd.y);
    return starTint(kelvin) * (light * glow * fade);
}

// The named bright stars.
vec3 starBeacon(vec3 dir, float size) {
    float spread = (uStarSize * uStarSize) / (size * size);
    float glow = 0.0;
    for (int i = 0; i < starBeaconCount; ++i) {
        vec3 d = dir - starBeacons[i];
        float d2 = dot(d, d);
        if (d2 < starBeaconSpikes * starBeaconSpikes)
            glow += spread * exp(-min(d2 / (size * size), 40.0))
                  + sqrt(spread) * starSpikes(d, starBeacons[i], size, starBeaconSpikes);
    }
    return glow > 0.0 ? starTint(starBeaconHeat) * (starBeaconLight * glow) : vec3(0.0);
}

vec3 starField(vec3 dir, float pixelAngle) {
    // A star never gets smaller than about a pixel (no shimmer).
    float size = max(max(uStarSize, starSmallest * pixelAngle), 1e-7);
    float crowd = starCrowding(dir);
    vec3 c = starBeacon(dir, size);
    for (int i = 0; i < starLayerCount; ++i)
        c += starLayer(dir, size, crowd, i);
    return c * uStarBrightness;
}