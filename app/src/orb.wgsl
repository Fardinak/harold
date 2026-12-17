// Harold's orb: a cloud of round particles on a fluid, slowly turning sphere.
// The first triangle covers the window (soft shadow, task satellites); each further triangle
// is one particle. Output is premultiplied alpha, blended in the pipeline and then by the
// compositor over the desktop.

struct U {
    time: f32,
    mic: f32,    // your voice level, 0..1 (smoothed)
    voice: f32,  // Harold's voice level, 0..1 (smoothed)
    tasks: f32,  // running background tasks (smoothed, fractional while fading)
    mode: vec4<f32>, // weights: x idle, y listening, z thinking, w speaking (sum ~1)
    res: vec2<f32>,
    phase: f32,  // integrated flow time: how far the shape has morphed
    fade: f32,   // overall opacity, for showing and hiding
    echo: vec4<f32>, // the active voice level, each component lagging the one before
    edges: vec4<f32>, // from the orb's centre to the screen's right, top, left and bottom edge
    energy: f32, // slow envelope of the voice: swells over a phrase, not per syllable
    spin: f32,   // rotation angle, 0..2pi
    show: f32,   // entrance: 0 gone, 1 settled; runs backwards when leaving
    unit: f32,   // pixels in one unit of orb space
    home: vec2<f32>, // the orb's centre, in pixels from the window's top left
    trail: array<vec4<f32>, 4>, // 8 points where the orb was, ever longer ago, from its centre
};
@group(0) @binding(0) var<uniform> u: U;

// Orb space: the orb is centred on 0, y points up and 1 unit is 130 logical px.
const PAST: f32 = 0.10; // how far beyond the screen's edge particles start

const PI: f32 = 3.14159265;
const N: u32 = 44u;       // particles along a cube-face edge; overlay.rs draws 6 * N * N of them
const CAM: f32 = 3.4;     // camera distance; the z = 0 plane maps 1:1 onto uv
const RADIUS: f32 = 0.60;
const MAX_LIFT: f32 = 0.16; // the most a bump may rise or sink, relative to RADIUS
const DOT: f32 = 0.0072;  // particle radius, in uv units

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,                      // pixels, from the window's top left (backdrop) or the particle's centre
    @location(1) @interpolate(flat) color: vec4<f32>, // particle colour (straight) and opacity
    @location(2) @interpolate(flat) size: f32,        // particle radius in pixels; 0 = backdrop
};

// --- 4D gradient noise ------------------------------------------------------
// The fourth axis is time, so lumps swell and sink in place instead of sliding past.
fn grad(c: vec4<i32>, d: vec4<f32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x9E3779B1u ^ bitcast<u32>(c.y) * 0x85EBCA77u
          ^ bitcast<u32>(c.z) * 0xC2B2AE3Du ^ bitcast<u32>(c.w) * 0x27D4EB2Fu;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    h ^= h >> 15u;
    return dot(unpack4x8snorm(h), d);
}

fn noise(p: vec4<f32>) -> f32 {
    let i = vec4<i32>(floor(p));
    let f = fract(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var sum = 0.0;
    for (var k = 0; k < 16; k++) {
        let o = vec4(k & 1, (k >> 1u) & 1, (k >> 2u) & 1, (k >> 3u) & 1);
        let at = vec4<f32>(o);
        let s = mix(1.0 - w, w, at);
        sum += s.x * s.y * s.z * s.w * grad(i + o, f - at);
    }
    return sum;
}

// --- particles --------------------------------------------------------------
// Even lattice with continuous rows: a cube's faces blown up onto the sphere.
fn lattice(i: u32) -> vec3<f32> {
    let cell = i % (N * N);
    let g = (vec2(f32(cell % N), f32(cell / N)) + 0.5) / f32(N) * 2.0 - 1.0;
    let q = tan(g * 0.78539816);
    var p: vec3<f32>;
    switch i / (N * N) {
        case 0u: { p = vec3(q, 1.0); }
        case 1u: { p = vec3(q.x, -q.y, -1.0); }
        case 2u: { p = vec3(1.0, q); }
        case 3u: { p = vec3(-1.0, -q.x, q.y); }
        case 4u: { p = vec3(q.y, 1.0, q.x); }
        default: { p = vec3(q.y, -1.0, -q.x); }
    }
    return normalize(p);
}

fn turn(p: vec3<f32>) -> vec3<f32> {
    let c = cos(u.spin);
    let s = sin(u.spin);
    let q = vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x);
    return vec3(0.94 * q.x - 0.34 * q.y, 0.34 * q.x + 0.94 * q.y, q.z); // tilted axis
}

// the voice as it was a moment ago: s = 0 now, s = 1 a third of a second back
fn heard(s: f32) -> f32 {
    let x = clamp(s, 0.0, 1.0) * 3.0;
    let w = clamp(vec4(1.0) - abs(vec4(0.0, 1.0, 2.0, 3.0) - x), vec4(0.0), vec4(1.0));
    return dot(u.echo, w);
}

fn hash2(i: u32) -> vec2<f32> {
    var h = i * 0x9E3779B1u;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    h ^= h >> 15u;
    return unpack2x16unorm(h);
}

fn ease(x: f32) -> f32 {
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0);
}

// Where a particle comes from: a point just past one of the screen's edges. Nearer edges send
// more of them and an edge 2.5 times as far as the nearest sends none, so in the middle of the
// screen they come from all around and in a corner only from the two edges that meet there.
fn outside(i: u32) -> vec2<f32> {
    let e = u.edges;
    let closest = min(min(e.x, e.y), min(e.z, e.w));
    let w = max(1.0 - e / (2.5 * closest), vec4(0.0));
    let sum = w.x + w.y + w.z + w.w;
    let pull = (w.xy - w.zw) / sum; // towards the corner it is in, if any

    // along the edge: densest near the orb, shifted to the corner, folded back at the screen's end
    let r = hash2(i + 20011u);
    let q = hash2(i + 40009u);
    var at = closest * (pull + 1.25 * (r.x + r.y - 1.0));
    at = min(at, 2.0 * e.xy - at);
    at = max(at, -2.0 * e.zw - at);

    let pick = q.x * sum;
    if (pick < w.x) { return vec2(e.x + PAST, at.y); }
    if (pick < w.x + w.y) { return vec2(at.x, e.y + PAST); }
    if (pick < w.x + w.y + w.z) { return vec2(-e.z - PAST, at.y); }
    return vec2(at.x, -e.w - PAST);
}

// Where the orb was: s = 0 now, s = 8 the furthest back we know.
fn been(s: f32) -> vec2<f32> {
    let i = u32(clamp(s, 0.0, 7.999));
    var a = vec2(0.0);
    if (i > 0u) { a = trail_point(i - 1u); }
    return mix(a, trail_point(i), clamp(s - f32(i), 0.0, 1.0));
}

fn trail_point(i: u32) -> vec2<f32> {
    let v = u.trail[i / 2u];
    return select(v.zw, v.xy, i % 2u == 0u);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    var tri = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    if (vi < 3u) {
        o.pos = vec4(tri[vi], 0.0, 1.0);
        o.uv = (tri[vi] * vec2(0.5, -0.5) + 0.5) * u.res;
        return o;
    }
    let m = u.mode;
    let n = lattice(vi / 3u - 1u);
    let dir = turn(n);

    // syllables travel across the body: down from the top when you talk, up when Harold does
    let along = 0.5 - 0.5 * dir.y;
    let wave = heard(mix(along, 1.0 - along, m.w));

    // shape: a true sphere with bumps riding on it. The bumps are small enough to spread evenly
    // around the body, and `lift` saturates so none of them can pull the outline out of round.
    let ph = u.phase;
    let warp = vec3(noise(vec4(n * 1.1, ph * 0.7)), noise(vec4(n * 1.1 + 17.0, ph * 0.7)),
                    noise(vec4(n * 1.1 + 31.0, ph * 0.7)));
    let f = noise(vec4(n * 1.9 + warp * 0.6, ph));
    let g = noise(vec4(n * 3.1 + warp * 0.9 + 9.0, ph * 1.3));
    let amp = 0.15 + 0.16 * u.energy + 0.05 * m.z;
    let bump = amp * (f + 0.40 * g) + wave * (0.03 + 0.20 * g);
    let lift = MAX_LIFT * tanh(bump / MAX_LIFT);
    let breathe = 0.012 * sin(u.time * 1.1);
    let r = RADIUS * (0.94 - 0.05 * m.z + 0.05 * u.energy + breathe + lift);
    // sliding sideways with the warp crowds particles into creases
    let p = turn(normalize(n + warp * 0.16)) * r;

    let persp = CAM / (CAM - p.z);
    let rest = p.xy * persp;

    // entrance: particles stream in from the screen's edges and gather into the sphere. Those
    // with the furthest to go across it lead, with some stragglers; leaving is the same film
    // backwards.
    let rnd = hash2(vi / 3u);
    let start = outside(vi / 3u);
    let lag = 0.45 * (0.5 + 0.5 * dot(rest / RADIUS, normalize(start))) + 0.55 * rnd.x;
    let go = ease(clamp(u.show * 1.6 - 0.6 * clamp(lag, 0.0, 1.0), 0.0, 1.0));
    let loose = sin(go * PI); // 0 at both ends, so the orb at rest is untouched
    let a = rnd.y * 2.0 * PI + 2.5 * go;
    // the cloud scales up past its size and settles back
    let scale = go * (1.0 + 0.35 * loose);
    let scatter = vec2(cos(a), sin(a)) * loose * (0.08 + 0.42 * rnd.x * rnd.x);

    // dragged: about half the particles, mostly from the side facing back, fall behind along the
    // path it took and draw together into a tail. The rest keep the body whole.
    let far = trail_point(7u);
    let pulled = smoothstep(0.0, 1.0, length(far));
    let back = dot(rest / RADIUS, far / max(length(far), 0.001));
    let behind = pow(clamp(1.7 * rnd.y - 0.85 + 0.30 * back, 0.0, 1.0), 1.5) * go;
    let thin = 1.0 - pulled * behind;
    let drift = vec2(cos(a), sin(a)) * 0.10 * rnd.x * pulled * behind;

    let centre = start * (1.0 - go) + rest * scale * mix(0.30, 1.0, thin) + scatter + been(8.0 * behind) + drift;
    let px = max(DOT * persp * (1.0 + 0.25 * wave) * mix(0.45, 1.0, go) * mix(0.55, 1.0, thin) * u.unit, 0.5);

    // the far side dissolves, so the front reads clearly
    let near = smoothstep(-0.30, 0.22, p.z / RADIUS);

    let base = vec3(0.22, 0.55, 1.00) * m.x + vec3(0.14, 0.62, 1.00) * m.y
             + vec3(0.40, 0.42, 1.00) * m.z + vec3(0.26, 0.52, 1.00) * m.w;
    let crest = vec3(0.42, 0.82, 1.00) * m.x + vec3(0.35, 1.00, 0.95) * m.y
              + vec3(0.62, 0.72, 1.00) * m.z + vec3(0.55, 0.80, 1.00) * m.w;
    let under = vec3(0.74, 0.46, 1.00) * m.x + vec3(0.42, 0.48, 1.00) * m.y
              + vec3(0.82, 0.45, 1.00) * m.z + vec3(1.00, 0.45, 0.88) * m.w;
    var col = mix(base, crest, smoothstep(-0.25, 0.30, f + 0.5 * g + 0.5 * wave));
    let low = -p.y / RADIUS + 0.9 * warp.x;
    col = mix(col, under, smoothstep(0.15, 0.80, low));

    // thinking: a soft light circling the body
    let sweep = pow(0.5 + 0.5 * cos(atan2(dir.x, dir.z) - u.time * 2.2), 6.0) * m.z;
    col = mix(col, vec3(1.0), 0.45 * sweep + 0.25 * wave);

    // a triangle that encloses the disc plus its antialiased edge
    let corner = tri[vi % 3u] * (px + 1.0);
    let at = vec2(u.home.x, -u.home.y) + centre * u.unit + corner; // from the window's top left, y up
    o.pos = vec4(at * 2.0 / u.res + vec2(-1.0, 1.0), 0.0, 1.0);
    o.uv = corner;
    o.color = vec4(col, near * (0.86 + 0.14 * max(1.0 - m.x, sweep)) * mix(0.55, 1.0, thin));
    o.size = px;
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    if (in.size > 0.0) {
        let a = clamp(in.size + 0.5 - length(in.uv), 0.0, 1.0) * in.color.a * u.fade;
        return vec4(in.color.rgb * a, a);
    }

    // a soft shadow keeps the particles legible on bright desktops
    let here = ease(u.show);
    let p = (in.uv - u.home) / u.unit * vec2(1.0, -1.0) / max(here, 0.01);
    var alpha = 0.42 * (1.0 - smoothstep(0.30, 0.95, length(p)));
    var rgb = vec3(0.01, 0.015, 0.04) * alpha;

    // --- task satellites --------------------------------------------------
    let n = max(ceil(u.tasks - 0.01), 1.0);
    for (var i = 0; i < 4; i++) {
        let vis = clamp(u.tasks - f32(i), 0.0, 1.0);
        let aa = u.time * 0.9 + f32(i) * 6.2831853 / n;
        let dd = length(p - vec2(cos(aa), sin(aa)) * 0.88);
        let g = (exp(-dd * dd * 1200.0) + 0.35 * exp(-dd * 35.0)) * vis;
        rgb += vec3(0.85, 0.80, 1.00) * g;
        alpha += g;
    }
    alpha = clamp(alpha, 0.0, 1.0);
    return vec4(min(rgb, vec3(alpha)), alpha) * u.fade * here;
}
