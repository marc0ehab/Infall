// Shared by the shaders that draw the sky and the hole: hashes, value noise and the colour of
// a glowing body. Included (shaders\gl.py's #include) by blackhole.frag, sky_bake.frag and
// sky_panorama.frag, before the files that use these.

// ------------------------------------------------------------------ noise
// Hashes without sine (Dave Hoskins): the same result on every GPU.
float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

float valueNoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash13(i);
    float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash13(i + vec3(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

float fbm(vec3 p, int octaves) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * valueNoise(p);
        p = p * 2.03 + vec3(17.1, 31.7, 7.3);
        amp *= 0.5;
    }
    return sum;
}

// ------------------------------------------------------------------ colour
// Colour of a glowing body at a temperature in kelvin (Tanner Helland's fit), linear RGB
// with the brightest channel at 1. Same constants as blackbody_rgb() in lens.py.
vec3 blackbody(float kelvin) {
    float t = clamp(kelvin, 1000.0, 40000.0) / 100.0;
    float r, g, b;
    if (t <= 66.0) {
        r = 1.0;
        g = 0.39008157876901960784 * log(t) - 0.63184144378862745098;
    } else {
        r = 1.29293618606274509804 * pow(t - 60.0, -0.1332047592);
        g = 1.12989086089529411765 * pow(t - 60.0, -0.0755148492);
    }
    if (t >= 66.0)      b = 1.0;
    else if (t <= 19.0) b = 0.0;
    else                b = 0.54320678911019607843 * log(t - 10.0) - 1.19625408914;
    return pow(clamp(vec3(r, g, b), 0.0, 1.0), vec3(2.2));
}
