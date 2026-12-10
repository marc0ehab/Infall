#version 330 core
// Copies a texture. Used by the bench to time filling the play-plane texture.
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSource;

void main() {
    fragColor = texture(uSource, vUV);
}
