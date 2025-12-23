#version 300 es
precision highp float;

layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_partner;
layout(location=2) in float a_kind;

uniform mat3 u_rot;
uniform float u_scale;
uniform vec2 u_aspect;   // (width/height, 1)
uniform int u_projection; // 0: equirect, 1: mercator

out vec3 v_color;
flat out int v_discard;

const float PI = 3.1415926535897932384626433832795;

vec2 project_equirect(float lon, float lat) {
  // lon: [-PI, PI], lat: [-PI/2, PI/2]
  return vec2((2.0 * lon) / PI, (2.0 * lat) / PI); // x in [-2,2], y in [-1,1]
}

vec2 project_mercator(float lon, float lat) {
  // Clamp to avoid infinity near poles
  float maxLat = radians(85.0);
  float clat = clamp(lat, -maxLat, maxLat);
  float y = log(tan(PI * 0.25 + clat * 0.5));
  // Normalize y so that lat=±85deg roughly maps to ±1
  float yMax = log(tan(PI * 0.25 + maxLat * 0.5));
  return vec2(lon / PI, y / yMax);  // x in [-1,1], y in [-1,1]
}

void xyz_to_lonlat(vec3 p, out float lon, out float lat) {
  // Choose a simple axis convention:
  // x = cos(lat)*cos(lon)
  // y = sin(lat)
  // z = cos(lat)*sin(lon)
  // => lon = atan(z, x), lat = asin(y)
  vec3 n = normalize(p);
  lat = asin(clamp(n.y, -1.0, 1.0));
  lon = atan(n.z, n.x);
}

void main() {
  vec3 p1 = u_rot * a_pos;
  vec3 p2 = u_rot * a_partner;

  float lon1, lat1;
  float lon2, lat2;
  xyz_to_lonlat(p1, lon1, lat1);
  xyz_to_lonlat(p2, lon2, lat2);

  // Seam-crossing detection in rotated lon space:
  // If |Δlon| > PI, it's crossing the ±180 seam -> discard the segment.
  float dlon = abs(lon1 - lon2);
  v_discard = (dlon > PI) ? 1 : 0;

  vec2 xy;
  if (u_projection == 0) {
    xy = project_equirect(lon1, lat1);
  } else {
    xy = project_mercator(lon1, lat1);
  }

  // Apply scale and aspect correction (lon/lat degrees should look same scale)
  vec2 ndc = xy * u_scale;
  ndc.x /= u_aspect.x; // width/height

  gl_Position = vec4(ndc, 0.0, 1.0);

  // Colors: slightly different for equator
  if (a_kind > 1.5) {
    v_color = vec3(0.45, 0.30, 0.20);
  } else if (a_kind > 0.5) {
    v_color = vec3(0.25, 0.25, 0.25);
  } else {
    v_color = vec3(0.70, 0.78, 0.95);
  }
}
