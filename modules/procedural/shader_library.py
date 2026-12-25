"""GLSL every procedural pass starts with: positions, colour, hashes, noise, patterns and blends."""

__all__ = ["LIBRARY"]

LIBRARY = """
struct P { vec2 xy; float z; float spread; float random; float id; };
struct Hit { vec3 at; vec3 normal; float far; float near; float light; float spread; bool met; float open; float fall; vec3 ray; vec3 lamp; };
float ROOM = 1e6;

vec3 decode(vec3 c) { return mix(c / 12.92, pow((max(c, vec3(0.0)) + 0.055) / 1.055, vec3(2.4)), step(vec3(0.0404500001), c)); }
vec3 encode(vec3 l) { return mix(l * 12.92, 1.055 * pow(max(l, vec3(1e-8)), vec3(0.4166666667)) - 0.055, step(vec3(0.0031308001), l)); }
float bright(vec4 c) { return encode(vec3(dot(c.rgb, vec3(0.2126, 0.7152, 0.0722)))).x; }

float nonzero(float v) { return abs(v) < 1e-8 ? 1e-8 : v; }
vec3 nonzero(vec3 v) { return vec3(nonzero(v.x), nonzero(v.y), nonzero(v.z)); }
vec4 nonzero(vec4 v) { return vec4(nonzero(v.x), nonzero(v.y), nonzero(v.z), nonzero(v.w)); }
float power(float a, float b) {
  if (a > 0.0) return pow(a, b);
  if (a == 0.0) return b == 0.0 ? 1.0 : 0.0;
  if (b != floor(b)) return 0.0;
  float size = pow(-a, b);
  return mod(b, 2.0) > 0.5 ? -size : size;
}
vec3 power(vec3 a, vec3 b) { return vec3(power(a.x, b.x), power(a.y, b.y), power(a.z, b.z)); }
vec4 power(vec4 a, vec4 b) { return vec4(power(a.xyz, b.xyz), power(a.w, b.w)); }
float above(float a, float b) { return float(a > b); }
vec3 above(vec3 a, vec3 b) { return vec3(greaterThan(a, b)); }
vec4 above(vec4 a, vec4 b) { return vec4(greaterThan(a, b)); }
float wrapped(float a, float b) { return a - b * floor(a / b); }
vec3 wrapped(vec3 a, vec3 b) { return a - b * floor(a / b); }
vec4 wrapped(vec4 a, vec4 b) { return a - b * floor(a / b); }
float atan2(float y, float x) { return x == 0.0 && y == 0.0 ? 0.0 : atan(y, x); }
float share(float v, float low, float high) { float span = high - low; return clamp((v - low) / (abs(span) < 1e-8 ? 1e-8 : span), 0.0, 1.0); }
float smoothed(float v, float low, float high) { float t = share(v, low, high); return t * t * (3.0 - 2.0 * t); }
float melted(float a, float b, float k) { k = max(k, 1e-6); float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return b + (a - b) * h - k * h * (1.0 - h); }
vec3 turned(vec3 v, float turns) { float a = turns * 6.283185307179586, c = cos(a), s = sin(a); return vec3(v.x * c - v.y * s, v.x * s + v.y * c, v.z); }
vec4 stepped(vec4 c, float n) { return vec4(decode(roundEven(encode(c.rgb / max(c.a, 1e-6)) * n) / n) * c.a, c.a); }
vec3 unturned(vec3 q, vec3 a) {
  vec3 c = cos(a), s = sin(a);
  q = vec3(q.x * c.x + q.y * s.x, q.y * c.x - q.x * s.x, q.z);
  q = vec3(q.x, q.y * c.y - q.z * s.y, q.z * c.y + q.y * s.y);
  return vec3(q.x * c.z + q.z * s.z, q.y, q.z * c.z - q.x * s.z);
}
vec2 unspun(vec2 q, float degrees) { float a = degrees * 0.017453292519943295; return vec2(q.x * cos(a) + q.y * sin(a), q.y * cos(a) - q.x * sin(a)); }
vec4 covered(vec4 c) { return vec4(c.rgb, clamp(c.a, 0.0, 1.0)); }
float inside(vec2 uv, vec2 size) { vec2 edge = clamp(min(uv, 1.0 - uv) * size + 0.5, 0.0, 1.0); return edge.x * edge.y; }

uint stir(uint h, int cell) {
  h = (h ^ uint(cell)) * 0x27D4EB2Du;
  h = (h ^ (h >> 15)) * 0x05EBCA6Bu;
  h = (h ^ (h >> 13)) * 0x42B2AE35u;
  return h ^ (h >> 16);
}
uint begun(uint seed) { return seed * 0x9E3779B1u + 0x85EBCA6Bu; }
float ended(uint h) { return float(h) / 4294967296.0; }
float hash1(int a, uint seed) { return ended(stir(begun(seed), a)); }
float hash2(ivec2 c, uint seed) { return ended(stir(stir(begun(seed), c.x), c.y)); }
float hash3(ivec3 c, uint seed) { return ended(stir(stir(stir(begun(seed), c.x), c.y), c.z)); }
float hash4(ivec4 c, uint seed) { return ended(stir(stir(stir(stir(begun(seed), c.x), c.y), c.z), c.w)); }

int held_in(int c, float end) { int e = max(int(end), 1); return end > 0.5 ? ((c % e) + e) % e : c; }
ivec3 held_in(ivec3 c, vec3 ends) { return ivec3(held_in(c.x, ends.x), held_in(c.y, ends.y), held_in(c.z, ends.z)); }
ivec4 held_in(ivec4 c, vec4 ends) { return ivec4(held_in(c.x, ends.x), held_in(c.y, ends.y), held_in(c.z, ends.z), held_in(c.w, ends.w)); }
vec3 leaning(ivec3 c, uint seed) {
  float turn = hash3(c, seed) * 256.0, angle = floor(turn) * 0.02454369260617026, lift = fract(turn) * 2.0 - 1.0;
  float flat_ = sqrt(max(1.0 - lift * lift, 0.0));
  return vec3(cos(angle) * flat_, sin(angle) * flat_, lift);
}
float gradient(vec3 q, uint seed, vec3 ends) {
  vec3 low = floor(q), f = q - low, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float held[8];
  for (int k = 0; k < 8 * ONE; k++) { ivec3 d = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1); held[k] = dot(leaning(held_in(ivec3(low) + d, ends), seed), f - vec3(d)); }
  vec4 a = mix(vec4(held[0], held[2], held[4], held[6]), vec4(held[1], held[3], held[5], held[7]), u.x);
  vec2 b = mix(a.xz, a.yw, u.y);
  return mix(b.x, b.y, u.z);
}
float gradient4(vec4 q, uint seed, vec4 ends) {
  vec4 low = floor(q), f = q - low, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float total = 0.0;
  for (int k = 0; k < 16 * ONE; k++) {
    ivec4 d = ivec4(k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1);
    float turn = hash4(held_in(ivec4(low) + d, ends), seed) * 32.0;
    int zero = int(turn / 8.0), signs = int(mod(turn, 8.0));
    float lean = 0.0, weight = 1.0;
    for (int axis = 0; axis < 4; axis++) {
      int order = (axis - zero + 3) % 4;
      if (order < 3) lean += (1.0 - 2.0 * float((signs >> order) & 1)) * (f[axis] - float(d[axis]));
      weight *= d[axis] == 1 ? u[axis] : 1.0 - u[axis];
    }
    total += lean * weight;
  }
  return total * 0.6;
}
vec2 cells2(vec2 q, float moment, uint seed, vec2 ends) {
  ivec2 low = ivec2(floor(q));
  float first = 9.0, second = 9.0;
  for (int k = 0; k < 9 * ONE; k++) {
    ivec2 cell = low + ivec2(k % 3 - 1, k / 3 - 1), own = ivec2(held_in(cell.x, ends.x), held_in(cell.y, ends.y));
    float turn = (hash2(own, seed) + moment * 0.5) * 6.283185307179586, reach = 0.45 * sqrt(hash2(own, seed + 3u));
    float away = length(vec2(cell) + 0.5 + reach * vec2(cos(turn), sin(turn)) - q);
    second = min(second, max(first, away));
    first = min(first, away);
  }
  return vec2(first, second);
}
vec2 cells3(vec3 q, float moment, uint seed, vec3 ends) {
  ivec3 low = ivec3(floor(q));
  float first = 9.0, second = 9.0;
  for (int k = 0; k < 27 * ONE; k++) {
    ivec3 cell = low + ivec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1), own = held_in(cell, ends);
    float turn = (hash3(own, seed) + moment * 0.5) * 6.283185307179586, reach = 0.45 * sqrt(hash3(own, seed + 3u));
    float away = length(vec3(cell) + 0.5 + vec3(reach * cos(turn), reach * sin(turn), 0.8 * (hash3(own, seed + 5u) - 0.5)) - q);
    second = min(second, max(first, away));
    first = min(first, away);
  }
  return vec2(first, second);
}
vec3 held_cells(vec3 c, vec3 ends) { return mix(c, c - ends * floor(c / max(ends, vec3(1.0))), vec3(greaterThan(ends, vec3(0.0)))); }
float pieces(int sort, vec3 q, float moment, uint seed, vec3 ends, bool deep) {
  ivec3 low = ivec3(floor(q));
  float first = 9.0, answer = 0.0;
  for (int k = 0; k < (deep ? 27 : 9) * ONE; k++) {
    ivec3 cell = low + ivec3(k % 3 - 1, (k / 3) % 3 - 1, deep ? k / 9 - 1 : 0), own = held_in(cell, ends);
#define HASH(more) (deep ? hash3(own, seed + more) : hash2(own.xy, seed + more))
    float turn = (HASH(0u) + moment * 0.5) * 6.283185307179586, reach = 0.45 * sqrt(HASH(3u));
    vec3 away = vec3(cell) + 0.5 + vec3(reach * cos(turn), reach * sin(turn), deep ? 0.8 * (HASH(5u) - 0.5) : 0.0) - q;
    if (!deep) away.z = 0.0;
    if (sort == 1) { away = abs(turned(away, HASH(7u))); first = min(first, max(away.x, max(away.y, away.z))); }
    else if (sort == 2) answer = max(answer, clamp((0.12 + 0.38 * HASH(7u) - length(away)) / 0.06 + 0.5, 0.0, 1.0));
    else if (length(away) < first) { first = length(away); answer = HASH(9u); }
#undef HASH
  }
  return sort == 1 ? first : answer;
}
float scratches(vec2 q, float moment, uint seed, vec2 ends) {
  ivec2 low = ivec2(floor(q));
  float best = 0.0;
  for (int k = 0; k < 25 * ONE; k++) {
    ivec2 cell = low + ivec2(k % 5 - 2, k / 5 - 2), own = ivec2(held_in(cell.x, ends.x), held_in(cell.y, ends.y));
    float turn = (hash2(own, seed) + 0.05 * sin((moment + hash2(own, seed + 8u)) * 6.283185307179586)) * 3.141592653589793;
    vec2 d = q - vec2(cell) - vec2(hash2(own, seed + 1u), hash2(own, seed + 2u));
    float along = d.x * cos(turn) + d.y * sin(turn), off = d.y * cos(turn) - d.x * sin(turn), reach = 0.4 + 1.2 * hash2(own, seed + 3u);
    off += 0.10 * (hash2(own, seed + 4u) - 0.5) * along * along;
    float body = clamp(1.0 - abs(off) / 0.022, 0.0, 1.0) * sqrt(clamp(1.0 - along * along / (reach * reach), 0.0, 1.0));
    best = max(best, body * (0.25 + 0.75 * hash2(own, seed + 6u)));
  }
  return best;
}
float pushed(vec3 q, uint seed, vec3 ends) {
  vec2 by = vec2(gradient(q, seed + 400u, ends), gradient(q, seed + 401u, ends));
  return gradient(q + vec3(by * 3.2, 0.0), seed, ends);
}
float edged(vec2 found) { return found.y - found.x; }

float pattern_stripes(vec3 q, out vec3 cells, out vec3 inside_) { cells = vec3(roundEven(q.x), 0.0, 0.0); inside_ = vec3(q.x - cells.x, 0.0, 0.0); return abs(inside_.x); }
float pattern_waves(vec3 q, out vec3 cells, out vec3 inside_) { return pattern_stripes(q, cells, inside_); }
float pattern_rings(vec3 q, out vec3 cells, out vec3 inside_) { return pattern_stripes(vec3(length(q), 0.0, 0.0), cells, inside_); }
float pattern_checker(vec3 q, out vec3 cells, out vec3 inside_) { cells = roundEven(q); inside_ = q - cells; vec3 a = abs(inside_); return max(a.x, max(a.y, a.z)); }
float pattern_grid(vec3 q, out vec3 cells, out vec3 inside_) { return pattern_checker(q, cells, inside_); }
float pattern_dots(vec3 q, out vec3 cells, out vec3 inside_) { cells = roundEven(q); inside_ = q - cells; return length(inside_); }
float pattern_bricks(vec3 q, out vec3 cells, out vec3 inside_) {
  q.x = q.x * 0.5 + 0.5 * mod(roundEven(q.y), 2.0);
  cells = roundEven(q);
  inside_ = q - cells;
  vec3 a = abs(inside_);
  return max(0.5 - (0.5 - a.x) * 2.0, max(a.y, a.z));
}
float pattern_hexagons(vec3 q, out vec3 cells, out vec3 inside_) {
  float tall = 1.7320508075688772;
  vec2 one = vec2(roundEven(q.x), roundEven(q.y / tall)), two = vec2(roundEven(q.x - 0.5), roundEven(q.y / tall - 0.5)) + 0.5;
  vec2 near = q.xy - one * vec2(1.0, tall), far = q.xy - two * vec2(1.0, tall);
  bool closer = dot(near, near) < dot(far, far);
  vec2 cell = closer ? one : two, way = closer ? near : far;
  cells = vec3(roundEven(cell.x * 2.0), roundEven(cell.y * 2.0), roundEven(q.z));
  inside_ = vec3(way, q.z - cells.z);
  return max(abs(way.x), abs(way.x) * 0.5 + abs(way.y) * tall * 0.5);
}
float pattern_herringbone(vec3 q, out vec3 cells, out vec3 inside_) {
  vec2 low = floor(q.xy), f = q.xy - low;
  float part = mod(low.x - low.y, 4.0);
  bool lying = part < 1.5;
  float late = abs(part - (lying ? 1.0 : 2.0)) < 0.5 ? 1.0 : 0.0;
  float along = ((lying ? f.x : f.y) + late) * 0.5 - 0.5, over = (lying ? f.y : f.x) - 0.5;
  cells = vec3(low.x - (lying ? late : 0.0), low.y - (lying ? 0.0 : late), float(lying));
  inside_ = vec3(along, over, 0.0);
  return max(0.5 - (0.5 - abs(along)) * 2.0, abs(over));
}
float pattern_weave(vec3 q, out vec3 cells, out vec3 inside_) {
  vec2 low = floor(q.xy), f = q.xy - low - 0.5;
  bool over = mod(low.x + low.y, 2.0) > 0.5;
  cells = over ? vec3(0.0, low.y, 2.0) : vec3(low.x, 0.0, 1.0);
  inside_ = over ? vec3(f, 0.0) : vec3(f.yx, 0.0);
  return abs(inside_.y);
}
float pattern_scales(vec3 q, out vec3 cells, out vec3 inside_) {
  float row = floor(q.y * 2.0), away = 0.5;
  cells = vec3(0.0);
  inside_ = vec3(0.0);
  for (int k = 1; k >= -1; k--) {
    float each = row + float(k), shift = 0.5 * mod(each, 2.0), column = roundEven(q.x - shift);
    vec2 d = vec2(q.x - column - shift, q.y - each * 0.5);
    if (length(d) < 0.5) { away = length(d); cells = vec3(column, each, 0.0); inside_ = vec3(d, 0.0); }
  }
  return away;
}
float pattern_triangles(vec3 q, out vec3 cells, out vec3 inside_) {
  vec2 skew = vec2(q.x - q.y / 1.7320508075688772, q.y * 1.1547005383792515), low = floor(skew), f = skew - low;
  bool upper = f.x + f.y > 1.0;
  vec3 parts = vec3(upper ? 1.0 - f : f, abs(f.x + f.y - 1.0));
  vec2 off = f - (upper ? 2.0 : 1.0) / 3.0;
  cells = vec3(low.x + floor(low.y * 0.5), low.y, float(upper));
  inside_ = vec3(off.x + off.y * 0.5, off.y * 0.8660254037844386, 0.0);
  return 0.5 - min(parts.x, min(parts.y, parts.z)) * 1.5;
}

vec3 studio(vec3 w) {
  float up = clamp((0.25 - w.y) / 1.1, 0.0, 1.0);
  float box = clamp((0.2 - abs(w.x - 0.45)) / 0.08, 0.0, 1.0) * clamp((-w.y - 0.15) / 0.1, 0.0, 1.0);
  return vec3(0.10 + 0.55 * up * up * (3.0 - 2.0 * up) + 1.6 * box);
}
vec3 spark(vec3 first, float rough, float towards, float fall, vec3 normal, vec3 ray, vec3 lamp) {
  vec3 half_ = normalize(lamp - ray);
  float across = clamp(dot(normal, half_), 0.0, 1.0), edge = pow(1.0 + clamp(dot(half_, ray), -1.0, 0.0), 5.0);
  float sharp = rough * rough * rough * rough, under = across * across * (sharp - 1.0) + 1.0, k = rough * rough * 0.5;
  return sharp / max(under * under, 1e-7) * 0.25 / ((fall * (1.0 - k) + k) * (towards * (1.0 - k) + k)) * fall * (first + (1.0 - first) * edge);
}
vec3 lit_flat(vec3 colour, vec3 normal, float rough, float metal, float free, vec3 ray, vec3 lamp, vec3 light, float shade, float mirror) {
  float towards = clamp(-dot(normal, ray), 1e-3, 1.0), fall = clamp(dot(normal, lamp), 0.0, 1.0);
  vec3 first = mix(vec3(0.04), colour, metal), mirrored = ray + normal * 2.0 * towards;
  vec3 rim = first + (max(vec3(1.0 - rough), first) - first) * pow(1.0 - towards, 5.0);
  return colour * (1.0 - metal) * (1.0 - shade + shade * fall * light) * free
    + clamp(spark(first, rough, towards, fall, normal, ray, lamp) * light, 0.0, 40.0)
    + studio(mirrored) * rim * free * mirror;
}
float box2(vec2 d, float r) { d += r; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }
float box3(vec3 d, float r) { d += r; return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0) - r; }
float four_walls(vec2 q) {
  vec2 a = abs(q);
  bool across = a.x > a.y;
  float side = across ? (q.x > 0.0 ? 0.0 : 2.0) : (q.y > 0.0 ? 1.0 : 3.0);
  float along = across ? (q.x > 0.0 ? q.y : -q.y) : (q.y > 0.0 ? -q.x : q.x);
  return side + along / max(max(a.x, a.y), 1e-6) * 0.5 + 0.5;
}
float outline_circle(vec2 q, float half_, float wide, float rounding, float sides) { return length(vec2(q.x / wide, q.y)) - half_; }
float outline_rectangle(vec2 q, float half_, float wide, float rounding, float sides) { float r = half_ * clamp(rounding, 0.0, 1.0); return box2(abs(q) - vec2(half_ * wide, half_), r); }
vec2 slice(vec2 q, float sides) { float part = 6.283185307179586 / sides, angle = atan2(q.x, -q.y) + part * 0.5; return vec2(length(q), angle - part * floor(angle / part) - part * 0.5); }
float outline_polygon(vec2 q, float half_, float wide, float rounding, float sides) { vec2 at = slice(vec2(q.x / wide, q.y), sides); return at.x * cos(at.y) - half_ * cos(3.141592653589793 / sides); }
float outline_star(vec2 q, float half_, float wide, float rounding, float sides) {
  vec2 at = slice(vec2(q.x / wide, q.y), sides), spot = at.x * vec2(sin(abs(at.y)), cos(at.y));
  float notch = half_ * 0.45, part = 3.141592653589793 / sides;
  vec2 b = notch * vec2(sin(part), cos(part));
  return ((b.y - half_) * spot.x - b.x * (spot.y - half_)) / -length(vec2(b.x, b.y - half_));
}

int last_before(sampler2D table, float now) {
  int low = 0, high = textureSize(table, 0).x - 1;
  for (int k = 0; k < 24; k++) { if (high - low <= 1) break; int mid = (low + high) / 2; if (texelFetch(table, ivec2(mid, 0), 0).r <= now) low = mid; else high = mid; }
  return low;
}

vec4 blend_normal(vec4 d, vec4 s) { return vec4(s.rgb + d.rgb * (1.0 - s.a), s.a + d.a * (1.0 - s.a)); }
vec4 blend_add(vec4 d, vec4 s) { return vec4(s.rgb + d.rgb, s.a + d.a * (1.0 - s.a)); }
vec4 blend_screen(vec4 d, vec4 s) { return vec4(s.rgb + d.rgb - s.rgb * d.rgb, s.a + d.a * (1.0 - s.a)); }
vec3 apart(vec4 d, vec4 s) { return s.rgb * (1.0 - d.a) + d.rgb * (1.0 - s.a); }
vec4 blend_multiply(vec4 d, vec4 s) { return vec4(s.rgb * d.rgb + apart(d, s), s.a + d.a * (1.0 - s.a)); }
vec4 blend_lighten(vec4 d, vec4 s) { return vec4(max(s.rgb * d.a, d.rgb * s.a) + apart(d, s), s.a + d.a * (1.0 - s.a)); }
vec4 blend_darken(vec4 d, vec4 s) { return vec4(min(s.rgb * d.a, d.rgb * s.a) + apart(d, s), s.a + d.a * (1.0 - s.a)); }
vec4 blend_difference(vec4 d, vec4 s) { return vec4(s.rgb + d.rgb - 2.0 * min(s.rgb * d.a, d.rgb * s.a), s.a + d.a * (1.0 - s.a)); }
vec4 blend_overlay(vec4 d, vec4 s) {
  vec3 low = 2.0 * s.rgb * d.rgb, high = vec3(s.a * d.a) - 2.0 * (d.a - d.rgb) * (s.a - s.rgb);
  return vec4(mix(high, low, vec3(lessThanEqual(2.0 * d.rgb, vec3(d.a)))) + apart(d, s), s.a + d.a * (1.0 - s.a));
}
"""
