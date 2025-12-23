#version 300 es
precision highp float;

in vec3 v_color;
flat in int v_discard;

out vec4 outColor;

void main() {
  if (v_discard == 1) discard;
  outColor = vec4(v_color, 1.0);
}
