// Harold "waves": several glowing wavy lines on a transparent background.
// Output is premultiplied alpha.

struct U {
    time: f32,
    mic: f32,
    voice: f32,
    tasks: f32,
    mode: vec4<f32>, // x idle, y listening, z thinking, w speaking
    res: vec2<f32>,
    phase: f32,
    fade: f32,   // overall opacity, for showing and hiding
};
@group(0) @binding(0) var<uniform> u: U;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    o.pos = vec4(p[i], 0.0, 1.0);
    o.uv = p[i];
    return o;
}

const N_LINES: i32 = 5;
const PI: f32 = 3.14159265;

fn line_color(i: i32, m: vec4<f32>) -> vec3<f32> {
    // per-state palettes, 5 entries each, blended by state weights
    var idle = array<vec3<f32>, 5>(
        vec3(0.55, 0.65, 1.0), vec3(0.70, 0.60, 1.0), vec3(0.50, 0.85, 1.0), vec3(0.80, 0.80, 1.0), vec3(0.60, 0.70, 0.95));
    var listen = array<vec3<f32>, 5>(
        vec3(0.20, 0.95, 1.0), vec3(0.30, 0.65, 1.0), vec3(0.45, 1.0, 0.75), vec3(0.70, 0.95, 1.0), vec3(0.25, 0.80, 0.90));
    var think = array<vec3<f32>, 5>(
        vec3(0.65, 0.45, 1.0), vec3(0.40, 0.50, 1.0), vec3(0.90, 0.60, 1.0), vec3(0.75, 0.80, 1.0), vec3(0.55, 0.35, 0.95));
    var speak = array<vec3<f32>, 5>(
        vec3(1.0, 0.35, 0.65), vec3(0.35, 0.60, 1.0), vec3(1.0, 0.70, 0.35), vec3(0.85, 0.45, 1.0), vec3(0.30, 0.90, 1.0));
    return idle[i] * m.x + listen[i] * m.y + think[i] * m.z + speak[i] * m.w;
}

// height of line i at normalized x (-1..1), before the edge taper
fn wave_y(i: i32, xn: f32, level: f32) -> f32 {
    let fi = f32(i);
    let m = u.mode;
    let ph = u.phase;
    let freq = 1.3 + fi * 0.45;
    let dir = select(-1.0, 1.0, i % 2 == 0);
    let a = sin(xn * freq * PI + dir * ph * (1.6 + 0.25 * fi) + fi * 1.9);
    let b = sin(xn * freq * 2.3 * PI - ph * (1.1 + 0.2 * fi) + fi * 0.7);
    let amp = (0.10 * m.x + 0.16 * m.z + 0.06) + 0.70 * level; // max ~0.92: stays inside the window
    let spread = (0.10 - 0.08 * level) * (fi - 2.0) * 0.5; // lines fan out a little at rest
    let env = pow(max(1.0 - xn * xn, 0.0), 1.4);
    return env * (amp * (1.0 - fi * 0.11) * (0.7 * a + 0.3 * b) + spread);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let t = u.time;
    let m = u.mode;
    let aspect = u.res.x / u.res.y;
    let p = vec2(in.uv.x * aspect, in.uv.y);
    let level = max(u.mic * m.y, u.voice * m.w);
    let half_w = aspect - 0.04;
    let xn = clamp(p.x / half_w, -1.0, 1.0);

    // --- lines -----------------------------------------------------------
    var rgb = vec3(0.0);
    var a = 0.0;
    for (var i = 0; i < N_LINES; i++) {
        let y = wave_y(i, xn, level);
        let w = 0.010 + 0.012 * level + 0.004 * f32(i == 0);
        // slight chromatic fringe: R and B sample the line a little apart
        let ca = 0.004 + 0.007 * level;
        let dr = abs(p.y - y + ca);
        let dg = abs(p.y - y);
        let db = abs(p.y - y - ca);
        let core = vec3(exp(-dr * dr / (w * w)), exp(-dg * dg / (w * w)), exp(-db * db / (w * w)));
        let halo = exp(-dg * (14.0 - 5.0 * level)) * (0.22 + 0.25 * level);
        // thinking: a bright pulse runs along each line
        let pulse_x = fract(t * 0.45 + f32(i) * 0.17) * 2.6 - 1.3;
        let pulse = 1.0 + 2.2 * m.z * exp(-pow((xn - pulse_x) * 4.0, 2.0));
        let fade = pow(max(1.0 - xn * xn, 0.0), 1.3); // lines vanish towards the ends
        let c = line_color(i, m);
        let contrib = (c * core * 1.1 + c * halo) * fade * pulse;
        rgb += contrib;
        a += max(max(contrib.r, contrib.g), contrib.b);
    }

    // --- task beads riding the first line --------------------------------
    let nb = max(ceil(u.tasks - 0.01), 1.0);
    for (var k = 0; k < 4; k++) {
        let vis = clamp(u.tasks - f32(k), 0.0, 1.0);
        if (vis > 0.0) {
            let bx = fract(t * 0.08 + f32(k) / nb) * 1.8 - 0.9;
            let bp = vec2(bx * half_w, wave_y(0, bx, level));
            let dd = length(p - bp);
            let g = (smoothstep(0.045, 0.03, dd) * 0.9 + exp(-dd * 25.0) * 0.4) * vis;
            rgb += vec3(1.0, 0.98, 0.95) * g;
            a += g;
        }
    }

    let presence = 0.7 + 0.3 * (1.0 - m.x);
    a = clamp(a * presence, 0.0, 1.0);
    rgb = min(rgb * presence, vec3(a));
    return vec4(rgb, a) * u.fade;
}
