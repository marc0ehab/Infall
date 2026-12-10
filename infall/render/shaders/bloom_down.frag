#version 330 core
// Bloom, step 1: shrink the image by half with a 13-tap filter (the method from
// learnopengl.com "Physically Based Bloom", after Jimenez 2014). The first level
// uses a Karis average so single very bright pixels don't flicker.
// Weights: 0.125 centre + 4 x 0.03125 corners + 4 x 0.0625 edges + 4 x 0.125 inner = 1.
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSource;
uniform vec2 uSourceSize;
uniform bool uFirstLevel;

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float karis(vec3 c) { return 1.0 / (1.0 + luma(pow(c, vec3(1.0 / 2.2))) * 0.25); }

void main() {
    vec2 t = 1.0 / uSourceSize;
    vec3 a = texture(uSource, vUV + t * vec2(-2.0,  2.0)).rgb;
    vec3 b = texture(uSource, vUV + t * vec2( 0.0,  2.0)).rgb;
    vec3 c = texture(uSource, vUV + t * vec2( 2.0,  2.0)).rgb;
    vec3 d = texture(uSource, vUV + t * vec2(-2.0,  0.0)).rgb;
    vec3 e = texture(uSource, vUV).rgb;
    vec3 f = texture(uSource, vUV + t * vec2( 2.0,  0.0)).rgb;
    vec3 g = texture(uSource, vUV + t * vec2(-2.0, -2.0)).rgb;
    vec3 h = texture(uSource, vUV + t * vec2( 0.0, -2.0)).rgb;
    vec3 i = texture(uSource, vUV + t * vec2( 2.0, -2.0)).rgb;
    vec3 j = texture(uSource, vUV + t * vec2(-1.0,  1.0)).rgb;
    vec3 k = texture(uSource, vUV + t * vec2( 1.0,  1.0)).rgb;
    vec3 l = texture(uSource, vUV + t * vec2(-1.0, -1.0)).rgb;
    vec3 m = texture(uSource, vUV + t * vec2( 1.0, -1.0)).rgb;

    vec3 result;
    if (uFirstLevel) {
        vec3 g0 = (a + b + d + e) * (0.125 / 4.0);
        vec3 g1 = (b + c + e + f) * (0.125 / 4.0);
        vec3 g2 = (d + e + g + h) * (0.125 / 4.0);
        vec3 g3 = (e + f + h + i) * (0.125 / 4.0);
        vec3 g4 = (j + k + l + m) * (0.5 / 4.0);
        result = g0 * karis(g0) + g1 * karis(g1) + g2 * karis(g2) + g3 * karis(g3) + g4 * karis(g4);
        result = max(result, vec3(0.0001));
    } else {
        result = e * 0.125
               + (a + c + g + i) * 0.03125
               + (b + d + f + h) * 0.0625
               + (j + k + l + m) * 0.125;
    }
    fragColor = vec4(result, 1.0);
}
