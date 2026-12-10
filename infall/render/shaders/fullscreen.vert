#version 330 core
// One triangle that covers the whole screen. No vertex buffer is needed:
// gl_VertexID 0, 1, 2 become the corners (-1,-1), (3,-1), (-1,3).
out vec2 vUV;

void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
