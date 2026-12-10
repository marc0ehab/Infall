#version 330 core
// Bloom, step 2: blow each level back up with a 3x3 tent filter (weights 1-2-1 / 16) and
// add it onto the next bigger level (additive blending is switched on by blackhole.py).
// uSpread above 1 counts each smaller, wider level for more than the one above it, so the
// glow reaches farther and softer.
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSource;
uniform float uRadius;   // in texture coordinates
uniform float uSpread;

void main() {
    float x = uRadius;
    float y = uRadius;
    vec3 a = texture(uSource, vUV + vec2(-x,  y)).rgb;
    vec3 b = texture(uSource, vUV + vec2(0.0, y)).rgb;
    vec3 c = texture(uSource, vUV + vec2( x,  y)).rgb;
    vec3 d = texture(uSource, vUV + vec2(-x, 0.0)).rgb;
    vec3 e = texture(uSource, vUV).rgb;
    vec3 f = texture(uSource, vUV + vec2( x, 0.0)).rgb;
    vec3 g = texture(uSource, vUV + vec2(-x, -y)).rgb;
    vec3 h = texture(uSource, vUV + vec2(0.0, -y)).rgb;
    vec3 i = texture(uSource, vUV + vec2( x, -y)).rgb;
    vec3 result = e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i);
    fragColor = vec4(result * (uSpread / 16.0), 1.0);
}
