#version 330 core
// Anamorphic streaks: faint horizontal lines of light through the brightest things, like the
// flares of a wide-screen lens. After Kawase's streak filter (GDC 2003, "Frame Buffer Postprocessing
// Effects in DOUBLE-S.T.E.A.L"), made symmetric: a few passes over a quarter-size image, each sampling
// along x at 4 times the step of the last (1, 4, 16, 64 texels), so 7 taps a pass reach far. Weights
// fall as uAttenuation to the power of the distance in texels, so the passes together make one
// smooth fall-off. The first pass keeps only light above uThreshold.
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSource;
uniform float uTexel;        // one source texel, in texture coordinates along x
uniform float uStep;         // texels between taps in this pass
uniform float uAttenuation;  // weight lost per texel of distance, 0..1
uniform float uThreshold;    // linear brightness a light must pass to streak (first pass only)
uniform bool uFirst;

void main() {
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int k = -3; k <= 3; k++) {
        float w = pow(uAttenuation, abs(float(k)) * uStep);
        vec3 c = texture(uSource, vUV + vec2(float(k) * uStep * uTexel, 0.0)).rgb;
        if (uFirst) c = max(c - vec3(uThreshold), vec3(0.0));
        sum += c * w;
        total += w;
    }
    fragColor = vec4(sum / total, 1.0);
}
