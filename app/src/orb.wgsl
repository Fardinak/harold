// Harold's orb. One fullscreen triangle; everything is computed per pixel.
// Output is premultiplied alpha so the compositor blends it over the desktop.

struct U {
    time: f32,
    mic: f32,    // your voice level, 0..1 (smoothed)
    voice: f32,  // Harold's voice level, 0..1 (smoothed)
    tasks: f32,  // running background tasks (smoothed, fractional while fading)
    mode: vec4<f32>, // weights: x idle, y listening, z thinking, w speaking (sum ~1)
    res: vec2<f32>,
    phase: f32,  // integrated flow time: speeds up with activity without jumping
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

fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = hash(i);
    let b = hash(i + vec2(1.0, 0.0));
    let c = hash(i + vec2(0.0, 1.0));
    let d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var k = 0; k < 4; k++) {
        v += a * noise(q);
        q = q * 2.03 + vec2(1.7, 9.2);
        a *= 0.5;
    }
    return v;
}

fn blob(p: vec2<f32>, c: vec2<f32>, k: f32) -> f32 {
    let d = p - c;
    return exp(-k * dot(d, d));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let t = u.time;
    let ph = u.phase;
    let m = u.mode;
    let p = in.uv * vec2(u.res.x / u.res.y, 1.0);
    let r = length(p);
    let ang = atan2(p.y, p.x);
    let level = max(u.mic * m.y, u.voice * m.w);

    // --- size and edge ---------------------------------------------------
    let breathe = 0.5 + 0.5 * sin(t * 1.3);
    let R = 0.40 + 0.025 * breathe * m.x + 0.12 * u.mic * m.y + 0.08 * u.voice * m.w - 0.03 * m.z;
    // noise sampled on a circle, so the wobble is seamless around the edge
    let dir = vec2(cos(ang), sin(ang));
    let wob = fbm(dir * 1.4 + vec2(ph * 0.9, -ph * 0.6)) - 0.5;
    let amp = 0.025 + 0.22 * level + 0.03 * m.z;
    let Re = R * (1.0 + amp * wob * 2.0);

    // --- palette, blended by state ---------------------------------------
    let c1 = vec3(0.30, 0.38, 0.75) * m.x + vec3(0.10, 0.85, 0.95) * m.y
           + vec3(0.55, 0.30, 1.00) * m.z + vec3(1.00, 0.25, 0.65) * m.w;
    let c2 = vec3(0.45, 0.30, 0.70) * m.x + vec3(0.15, 0.45, 1.00) * m.y
           + vec3(0.20, 0.35, 0.95) * m.z + vec3(0.25, 0.55, 1.00) * m.w;
    let c3 = vec3(0.20, 0.55, 0.70) * m.x + vec3(0.40, 1.00, 0.70) * m.y
           + vec3(0.85, 0.55, 1.00) * m.z + vec3(1.00, 0.65, 0.25) * m.w;

    // --- fluid interior: domain-warped colored lobes ----------------------
    let q = p / max(Re, 0.001);
    let w1 = fbm(q * 1.6 + vec2(ph, ph * 0.7));
    let w2 = fbm(q * 1.6 + vec2(-ph * 0.8, ph * 0.5) + 5.2);
    let wq = q + (0.55 + 0.4 * level) * vec2(w1 - 0.5, w2 - 0.5);
    let a1 = ph * 0.9;
    let a2 = -ph * 0.7 + 2.1;
    let a3 = ph * 0.5 + 4.2;
    let rad = 0.45 + 0.15 * level;
    let l1 = blob(wq, rad * vec2(cos(a1), sin(a1)), 2.6);
    let l2 = blob(wq, rad * vec2(cos(a2), sin(a2)), 2.6);
    let l3 = blob(wq, rad * vec2(cos(a3), sin(a3)), 2.6);
    var col = c1 * l1 + c2 * l2 + c3 * l3;
    col += vec3(1.0) * (0.10 + 0.35 * level) * blob(q, vec2(0.0), 5.0); // hot core

    // depth: darker centre, bright rim (fresnel-ish)
    let rn = clamp(r / Re, 0.0, 1.0);
    let fres = pow(rn, 4.0);
    col = col * (0.55 + 0.6 * fres) + (c1 + c2) * 0.22 * fres;

    // thinking: a light sweeping around the rim
    let sweep = pow(max(0.0, cos(ang - t * 4.0)), 24.0) * m.z;
    col += vec3(0.9, 0.85, 1.0) * sweep * smoothstep(0.7, 1.0, rn);

    // glassy specular highlight
    col += vec3(1.0) * 0.22 * blob(q, vec2(-0.35, 0.42), 30.0);

    let inside = 1.0 - smoothstep(Re - 0.012, Re, r);

    // --- outer glow -------------------------------------------------------
    let d = max(r - Re, 0.0);
    let glow_strength = 0.30 + 0.55 * level + 0.2 * m.z;
    let glow = exp(-d * 13.0) * glow_strength * (1.0 - inside);
    let glow_col = mix(c1, c2, 0.5 + 0.5 * sin(ang + ph));

    // --- task satellites --------------------------------------------------
    var sat = vec3(0.0);
    var sat_a = 0.0;
    let n = max(ceil(u.tasks - 0.01), 1.0);
    for (var i = 0; i < 4; i++) {
        let vis = clamp(u.tasks - f32(i), 0.0, 1.0);
        if (vis > 0.0) {
            let aa = t * 0.9 + f32(i) * 6.2831853 / n;
            let sp = vec2(cos(aa), sin(aa)) * (R * 1.5);
            let dd = length(p - sp);
            let g = (exp(-dd * dd * 1200.0) + 0.35 * exp(-dd * 35.0)) * vis;
            sat += mix(c3, vec3(1.0), 0.4) * g;
            sat_a += g;
        }
    }

    // idle orb is quieter
    let presence = 0.6 + 0.4 * (1.0 - m.x);
    let alpha = clamp((inside + glow + sat_a) * presence, 0.0, 1.0);
    let rgb = min((col * inside + glow_col * glow + sat) * presence, vec3(alpha));
    return vec4(rgb, alpha) * u.fade;
}
