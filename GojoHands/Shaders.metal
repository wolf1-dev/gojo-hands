#include <metal_stdlib>
using namespace metal;

// Must match `Uniforms` in Renderer.swift.
struct Uniforms {
    float4 resTime; // x: width, y: height, z: time, w: camera texture aspect
    float4 misc;    // x: mirrored, y: camera valid, z: orb count, w: purple glow
    float4 flash;   // x: flash, y: shake, z: mode (0 Gojo, 1 Avatar, 2 Iron Man), w: domain expansion
    float4 face;    // x, y: face centre (uv), z, w: face size (normalized, w == 0 when invalid)
};

// Must match `OrbGPU` in EffectsSimulator.swift.
struct OrbGPU {
    float4 posRadius;      // x, y: normalized screen center (top-left), z: radius (fraction of height)
    float4 colorIntensity; // rgb + intensity
    float4 params;         // x: kind (0 orb, 1 purple, 2 projectile/core, 3 ring, 4 spark), y: phase, z: a, w: b
};

struct VOut {
    float4 position [[position]];
    float2 uv;
};

vertex VOut fullscreenVertex(uint vid [[vertex_id]]) {
    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    float2 p = pos[vid];
    VOut o;
    o.position = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(float2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p = p * 2.03 + float2(17.3, 9.7);
        a *= 0.5;
    }
    return v;
}

float ringBand(float q, float c, float w) {
    float t = (q - c) / w;
    return exp(-t * t);
}


// ---- Shared pseudo-3D sphere shading (glass/energy ball like the TikTok mask) ----
float3 sphereShade(float2 p, float q, float3 col, float energy) {
    float z = sqrt(max(0.0, 1.0 - min(q * q, 1.0)));
    float3 n = float3(p.x, p.y, z);
    float3 L1 = normalize(float3(-0.42, -0.55, 0.72));
    float3 L2 = normalize(float3(0.55, 0.48, 0.68));
    float d1 = max(0.0, dot(n, L1));
    float d2 = max(0.0, dot(n, L2));
    float3 H1 = normalize(L1 + float3(0.0, 0.0, 1.0));
    float spec = pow(max(0.0, dot(n, H1)), 42.0);
    float specSoft = pow(max(0.0, dot(n, H1)), 9.0);
    float fres = pow(1.0 - z, 2.4);
    float shell = smoothstep(1.02, 0.94, q);
    float inner = smoothstep(1.02, 0.2, q);
    float3 c = col * shell * (0.22 + 0.95 * d1 + 0.42 * d2) * (0.75 + 0.55 * energy);
    c += col * shell * fres * (1.35 + 0.4 * energy);
    c += col * shell * inner * 0.22 * energy;
    c += float3(1.0, 0.98, 1.0) * shell * (spec * 2.1 + specSoft * 0.35);
    return c;
}

float3 energyOrb(float2 delta, float r, float3 col, float time, float phase, float kind, float charge, float seed) {
    float2 p = delta / max(r, 0.001);
    float q = length(p);
    if (q > 7.5) { return float3(0.0); }
    float ang = atan2(delta.y, delta.x);

    if (kind < 0.5) {
        // ---- Blue / Red fingertip orb ----
        float core = exp(-q * q * 11.0);
        float body = smoothstep(1.05, 0.5, q);

        float n1 = fbm(p * 1.7 + float2(time * 0.55 + phase, -time * 0.42 + phase * 1.7));
        float n2 = fbm(p * 3.4 + float2(-time * 0.85, time * 0.70) + n1 * 1.4 + phase * 0.7);
        float angW = ang + n2 * 1.1 + time * 0.8;
        float arms = pow(0.5 + 0.5 * sin(angW * 2.0 + q * 5.0 - time * 5.0 + phase * 2.0), 2.0);
        float plasma = body * (0.20 + 1.05 * arms * (0.35 + n1));

        float rim = ringBand(q, 0.95, 0.08) * (0.6 + 0.4 * sin(ang * 5.0 + time * 3.6 + phase));
        float rim2 = ringBand(q, 0.60, 0.055) * 0.35;
        float ringOut = ringBand(q, 1.55 + 0.06 * sin(time * 2.4 + phase), 0.06);
        ringOut *= 0.35 + 0.65 * pow(0.5 + 0.5 * sin(ang * 3.0 + time * 3.2 + phase), 2.0);

        float rays = pow(max(0.0, sin(ang * 4.0 + time * 2.4 + n1 * 4.0 + phase)), 16.0);
        float rayBand = smoothstep(0.2, 0.6, q) * smoothstep(2.4, 1.0, q);

        float corona = 0.32 / (1.0 + q * q * 1.15);
        float halo = 0.085 / (1.0 + q * q * 0.14);

        float sparks = pow(max(0.0, fbm(float2(ang * 1.5 + phase + seed, time * 0.8 + phase)) - 0.52) * 2.6, 3.0);
        float sparkBand = smoothstep(2.7, 1.5, q) * smoothstep(0.95, 1.15, q);

        float3 c = col * (body * 0.95 + plasma * 1.55 + corona * 0.85 + halo * 0.55 + rim * 0.95 + rim2);
        c += col * ringOut * 0.75;
        c += mix(col, float3(1.0), 0.5) * rays * rayBand * 0.55;
        c += mix(col, float3(1.0), 0.55) * sparks * sparkBand * 2.4;
        c += float3(1.0, 0.97, 1.0) * core * 1.15;
        c *= 0.55;
        c += sphereShade(p, q, col, 0.65 + 0.5 * plasma);
        return c;
    }

    if (kind < 1.5) {
        // ---- Hollow Purple sphere ----
        float core = exp(-q * q * 7.0);
        float body = smoothstep(1.06, 0.55, q);

        float n1 = fbm(p * 1.5 + float2(time * 0.75 + phase, -time * 0.60 + phase * 1.3) + seed);
        float n2 = fbm(p * 3.1 + float2(-time * 1.05, time * 0.80) + n1 * 1.5 + phase);
        float angW = ang + n2 * 1.6 + time * 1.4;
        float arms = pow(0.5 + 0.5 * sin(angW * 3.0 - q * 4.5 - time * 6.5), 3.0);
        float plasma = body * (0.16 + 1.25 * arms * (0.30 + n1));

        float rim = ringBand(q, 0.96, 0.065) * (0.7 + 0.3 * sin(ang * 6.0 - time * 8.0 + phase));
        float rays = pow(max(0.0, sin(ang * 8.0 + time * 6.0 + n1 * 5.0 + phase)), 12.0);
        float rayBand = smoothstep(0.20, 0.55, q) * smoothstep(3.0, 1.0, q);

        float halo = 0.115 / (1.0 + q * q * 0.13);
        float corona = 0.40 / (1.0 + q * q * 1.10);
        float ring1 = ringBand(q, 1.42 + 0.10 * sin(time * 3.0 + phase), 0.07);
        float ring2 = ringBand(q, 1.90 + 0.08 * sin(time * 2.1 + phase * 2.0), 0.045);

        // Jagged electric spokes around the rim while charging.
        float arc = pow(max(0.0, sin(ang * 13.0 + n2 * 9.0 + time * 11.0)), 28.0);
        float arcBand = smoothstep(0.9, 1.05, q) * smoothstep(2.1, 1.3, q);

        float3 c = col * (body * 0.85 + plasma * 1.75 + corona * 0.85 + halo * 0.55 + rim * 1.0);
        c += mix(col, float3(1.0, 0.85, 1.0), 0.5) * rays * rayBand * (0.55 + charge * 2.0);
        c += mix(col, float3(1.0), 0.35) * (ring1 * 0.85 + ring2 * 0.45);
        c += float3(0.92, 0.82, 1.0) * arc * arcBand * (0.5 + charge * 1.8);
        c += float3(1.0, 0.93, 1.0) * core * (1.0 + charge * 0.6);
        c *= 0.55;
        c += sphereShade(p, q, col, 0.8 + 0.5 * charge + 0.4 * plasma);
        return c;
    }

    // ---- Projectile / detonation core ----
    float core = exp(-q * q * (6.0 + charge * 2.0));
    float body = smoothstep(1.0, 0.15, q);
    float n1 = fbm(p * 2.0 + float2(-time * 1.8, time * 1.1) + phase);
    float streaks = pow(0.5 + 0.5 * sin(ang * 9.0 + n1 * 8.0 - time * 10.0), 5.0);
    float corona = 0.55 / (1.0 + q * q * 0.9);
    float halo = 0.16 / (1.0 + q * q * 0.18);
    float rays = pow(max(0.0, sin(ang * 12.0 + n1 * 7.0 + time * 8.0)), 10.0);
    rays *= smoothstep(0.3, 0.8, q) * smoothstep(3.0, 1.0, q);

    float3 c = col * (body * 1.25 + streaks * body * 1.35 + corona * (0.75 + charge * 0.4) + halo * 0.6);
    c += mix(col, float3(1.0), 0.6) * rays * 0.9;
    c += float3(1.0, 0.95, 1.0) * core * (2.8 + charge * 1.2);
    return c;
}

float3 shockRing(float2 delta, float r, float thick, float3 col, float alpha) {
    float d = length(delta);
    float w = max(r * thick, 0.0008);
    float t = (d - r) / w;
    float ring = exp(-t * t);
    // Soft wake trailing behind the front.
    float behind = max(0.0, r - d);
    float wake = exp(-behind / max(r * 0.20, 0.001)) * step(d, r) * 0.38;
    // Thin bright leading edge.
    float leadT = (d - r * 1.015) / max(w * 0.32, 0.0004);
    float lead = exp(-leadT * leadT) * 0.9;
    // Soft secondary inner echo.
    float inner = exp(-pow((d - r * 0.86) / max(w * 2.4, 0.001), 2.0)) * 0.28;
    float3 c = mix(col, float3(1.0, 0.95, 1.0), 0.38) * (ring + lead) + col * (wake + inner);
    return c * alpha;
}

float3 spark(float2 delta, float r, float3 col, float time, float phase) {
    float q = length(delta) / max(r, 0.0005);
    if (q > 7.0) { return float3(0.0); }
    float glow = exp(-q * q * 3.2);
    float core = exp(-q * q * 13.0);
    float tw = 0.75 + 0.25 * sin(time * 24.0 + phase * 3.0);
    return (col * glow * 1.15 + mix(col, float3(1.0), 0.65) * core * 1.7) * tw;
}

float3 elementOrb(float2 delta, float r, float3 col, float time, float phase, float kind, float charge) {
    float2 p = delta / max(r, 0.001);
    float q = length(p);
    if (q > 6.5) { return float3(0.0); }
    float ang = atan2(delta.y, delta.x);
    float body = smoothstep(1.05, 0.5, q);
    float core = exp(-q * q * 9.5);
    float rim = ringBand(q, 0.95, 0.075);
    float halo = 0.11 / (1.0 + q * q * 0.16);
    float3 c = col * (halo * 0.55 + rim * 0.55);
    c += sphereShade(p, q, col, 0.85);
    float t = time + phase;

    if (kind > 9.5) {
        // Iron Man repulsor: layered concentric iris (3 plates), 6-fold rotating petals,
        // segmented outer ring, blinding white-hot core and a soft cyan bloom.
        float ringA = ringBand(q, 1.00, 0.075);
        float ringB = ringBand(q, 0.80, 0.050);
        float ringC = ringBand(q, 0.55, 0.050);
        float ringD = ringBand(q, 0.30, 0.060);
        float segA = 0.45 + 0.55 * smoothstep(0.15, 0.6, abs(fract(ang / 6.28318 * 12.0 + t * 0.15) - 0.5) * 2.0);
        float segOuter = 0.55 + 0.45 * sin(ang * 6.0 - t * 1.4 + 0.8);
        float petals = pow(0.5 + 0.5 * sin(ang * 6.0 + t * 1.1 + q * 5.0), 3.0)
                     * smoothstep(0.25, 0.5, q) * smoothstep(0.95, 0.65, q);
        float spokes = pow(max(0.0, sin(ang * 12.0 - t * 0.7)), 10.0)
                     * smoothstep(0.28, 0.5, q) * smoothstep(1.04, 0.80, q);
        float hot = exp(-q * q * 26.0);
        float bloom = 0.17 / (1.0 + q * q * 0.11);
        float3 steel = float3(0.55, 0.72, 0.92);
        float3 plate = col * (ringA * segOuter * 1.15 + ringB * segA * 0.95 + ringC * 0.55)
                     + steel * (ringD * 0.55 + petals * 1.1 + spokes * 0.85 + body * 0.22);
        float3 white = mix(col, float3(1.0), 0.86);
        float flicker = 0.94 + 0.06 * sin(t * 23.0 + phase * 3.0);
        c = plate * flicker + col * bloom * (0.5 + 1.1 * charge) + white * (core * (3.2 + 2.0 * charge) + hot * 2.4);
        return c;
    } else if (kind > 8.5) {
        // Lightning: flickering jagged filaments radiating from the tip.
        float j = fbm(float2(ang * 4.0 + t * 3.0, t * 2.0));
        float bolts = pow(max(0.0, sin(ang * 9.0 + j * 11.0 + t * 13.0)), 18.0);
        float jag = pow(max(0.0, sin(ang * 23.0 - j * 17.0 + t * 7.0)), 14.0);
        float band = smoothstep(0.15, 0.4, q) * smoothstep(2.6, 0.9, q);
        c += col * (body * 0.8 + 0.35 * halo) + mix(col, float3(1.0), 0.7) * (bolts + jag * 0.7) * band * 1.7;
        c += float3(1.0, 0.98, 0.9) * core * 2.6;
        return c;
    } else if (kind > 7.5) {
        // Earth: solid faceted rock sphere with glowing cracks.
        float cells = floor(atan2(p.y, p.x) * 4.0 / 3.14159) + floor(q * 3.0);
        float facet = hash21(float2(cells, phase * 5.0));
        float cracks = pow(max(0.0, sin(ang * 6.0 + q * 9.0 + facet * 6.0)), 12.0);
        c += mix(col, float3(0.25, 0.16, 0.06), 0.45) * body * (0.7 + 0.5 * facet);
        c += mix(col, float3(1.0, 0.9, 0.4), 0.6) * cracks * body * 1.6;
        c += float3(1.0, 0.95, 0.75) * core * 1.4;
        return c;
    } else if (kind > 6.5) {
        // Air: spiralling white-teal rings.
        float sw = ang + q * 2.4 - t * 6.0 + fbm(p * 2.0 + t) * 3.0;
        float swirl = pow(0.5 + 0.5 * sin(sw * 3.0), 3.0);
        float fine = pow(0.5 + 0.5 * sin(sw * 7.0 + q * 6.0), 2.0);
        c += (col * 0.8 + float3(0.45)) * body * (0.35 + swirl * 0.95 + fine * 0.35);
        c += col * rim * 1.0 + float3(0.95, 1.0, 1.0) * core * 1.8;
        return c;
    } else if (kind > 5.5) {
        // Water: flowing bands, specular glints and droplets.
        float flow = 0.5 + 0.5 * sin(ang * 4.0 + q * 7.0 - t * 5.0 + fbm(p * 1.8 + float2(t * 0.7, 0.0)) * 5.0);
        float caust = pow(flow, 3.0);
        float glint = pow(max(0.0, 0.5 + 0.5 * sin(ang * 11.0 + q * 5.0 + t * 3.0)), 10.0) * body;
        c += col * body * (0.55 + caust * 1.1) + mix(col, float3(1.0), 0.7) * glint * 1.5;
        c += float3(0.85, 0.97, 1.0) * core * 2.0;
        return c;
    } else {
        // Fire: turbulent flames licking upward.
        float n = fbm(p * 1.6 + float2(0.0, -t * 2.3));
        float n2 = fbm(p * 3.0 + float2(n * 2.0, -t * 3.1));
        float tongues = pow(max(0.0, n * 1.5 + 0.25 * sin(ang * 5.0 + t * 7.0) - 0.32), 2.2);
        float3 flameCol = mix(col, float3(1.0, 0.86, 0.3), clamp(n2 * 1.4, 0.0, 1.0));
        c += flameCol * (body * 0.8 + tongues * smoothstep(2.4, 0.6, q) * 2.1);
        c += float3(1.0, 0.96, 0.8) * core * (2.2 + charge);
        return c;
    }
}

float3 elementHelmet(float2 uv, float aspect, float4 face, float time) {
    if (face.w < 0.02) { return float3(0.0); }
    float2 p = uv - face.xy;
    // Face-local space: x across the face, y down.
    float2 q = p / float2(face.z * 0.78, face.w * 0.92);
    float r = length(q * float2(1.0, 0.94));
    // Slight chin taper.
    float mask = smoothstep(1.05, 0.92, r);
    if (mask <= 0.001) { return float3(0.0); }

    float3 red = float3(0.95, 0.13, 0.08);
    float3 gold = float3(1.0, 0.72, 0.22);
    float3 metal = float3(0.32, 0.035, 0.025);

    // Radial panels.
    float ang = atan2(q.y, q.x);
    float seam = smoothstep(0.03, 0.0, abs(abs(q.x) - 0.02)) * 0.6;
    float brow = smoothstep(0.06, 0.0, abs(q.y + 0.30 - 0.10 * abs(q.x))) * 0.5;
    float cheek = smoothstep(0.03, 0.0, abs(abs(q.x) - 0.62)) * smoothstep(0.7, 0.2, abs(q.y + 0.15)) * 0.5;
    float jaw = smoothstep(0.04, 0.0, abs(q.y - 0.52 - 0.18 * abs(q.x))) * 0.5;

    float3 body = mix(metal, red, smoothstep(0.35, 0.95, r) * 0.85);
    body = mix(body, red * 1.35, smoothstep(0.5, 0.0, abs(q.y)) * 0.35);
    float sheen = pow(max(0.0, sin(ang * 2.0 + 0.6 + time * 0.25)), 3.0) * 0.25 * r;
    body += gold * (seam + brow + cheek + jaw) * 0.9;
    body += float3(1.0, 0.8, 0.7) * sheen;

    // Eye slits: narrow glowing lenses, slightly angled.
    float eyeY = -0.10 + 0.11 * abs(q.x);
    float eye = exp(-pow((q.y - eyeY) / 0.055, 2.0)) * smoothstep(0.20, 0.30, abs(q.x)) * smoothstep(0.64, 0.48, abs(q.x));
    body = mix(body, float3(0.85, 0.97, 1.0), eye);
    float eyeGlow = exp(-pow((q.y - eyeY) / 0.11, 2.0)) * smoothstep(0.14, 0.30, abs(q.x)) * smoothstep(0.74, 0.5, abs(q.x));
    body += float3(0.25, 0.75, 1.0) * eyeGlow * 0.75;

    // Mouth grill.
    float mouth = smoothstep(0.34, 0.26, abs(q.x)) * smoothstep(0.05, 0.0, abs(q.y - 0.46));
    body = mix(body, float3(0.06, 0.05, 0.06), mouth * 0.75);
    body += gold * smoothstep(0.03, 0.0, abs(abs(q.y - 0.46) - 0.06)) * smoothstep(0.40, 0.25, abs(q.x)) * 0.45;

    // Rim light on the mask edge.
    body += gold * smoothstep(0.94, 1.0, r) * smoothstep(1.08, 1.0, r) * 0.8;
    return body * mask;
}

float3 domainOverlay(float2 uv, float aspect, float time) {
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = length(p);
    // Slow vortex swirl, faster near the centre.
    float sw = time * 0.55 + 2.4 * exp(-r * 1.4);
    float cs = cos(sw), sn = sin(sw);
    float2 q = float2(cs * p.x - sn * p.y, sn * p.x + cs * p.y);
    float2 rd = r > 0.0001 ? p / r : float2(0.0);

    float stars = 0.0;
    for (int l = 0; l < 4; l++) {
        float sc = 6.0 + float(l) * 5.0;
        float2 g = q * sc + float2(time * (0.06 + 0.05 * float(l)), 0.0);
        float2 cell = floor(g);
        float2 f = fract(g) - 0.5;
        float h = hash21(cell + float(l) * 19.7);
        float2 off = (float2(hash21(cell + 1.31), hash21(cell + 7.73)) - 0.5) * 0.7;
        float2 d2 = f - off;
        float along = dot(d2, rd);
        float across = dot(d2, float2(-rd.y, rd.x));
        // Stars stretch into radial streaks (information rushing past).
        float streak = exp(-across * across * 900.0) * exp(-along * along * 26.0);
        float dotS = exp(-dot(d2, d2) * 520.0);
        float tw = 0.55 + 45.0 * 0.01 * sin(time * (3.0 + h * 6.0) + h * 50.0);
        float bright = (dotS * 1.7 + streak * 0.95) * tw * step(0.55, h);
        stars += bright * (1.0 - float(l) * 0.18);
    }

    float rip = 0.5 + 0.5 * sin(r * 46.0 - time * 5.0);
    rip = pow(rip, 8.0) * smoothstep(0.85, 0.25, r);
    float eye = exp(-r * r * 14.0);
    float halo = exp(-r * 2.5) * 0.35;

    float3 c = float3(0.82, 0.80, 0.96) * stars * 2.6;
    c += float3(0.70, 0.55, 1.0) * rip * 0.45;
    c += float3(0.95, 0.93, 1.0) * eye * 2.2;
    c += float3(0.45, 0.30, 0.85) * halo;
    return c;
}

fragment float4 compositeFragment(VOut in [[stage_in]],
    constant Uniforms &u [[buffer(0)]],
    constant OrbGPU *orbs [[buffer(1)]],
    texture2d<float, access::sample> camTex [[texture(0)]],
    sampler camSampler [[sampler(0)]]) {

    float2 uv = in.uv;
    float time = u.resTime.z;
    float screenAspect = u.resTime.x / max(u.resTime.y, 1.0);
    float camAspect = u.resTime.w;
    float2 aspectVec = float2(screenAspect, 1.0);
    float2 vq = uv - 0.5;
    int count = int(u.misc.z);

    // 1. Screen-space lensing / refraction from the energy effects.
    float2 warp = float2(0.0);
    for (int i = 0; i < 96; i++) {
        if (i >= count) { break; }
        OrbGPU o = orbs[i];
        float kind = o.params.x;
        if (kind > 3.5) { continue; }
        float2 delta = (uv - o.posRadius.xy) * aspectVec;
        float r = o.posRadius.z;
        float d = length(delta);
        if (d < 0.0001) { continue; }
        float2 dir = delta / d;
        float q = d / max(r, 0.001);
        float w = o.colorIntensity.w;
        if (kind < 0.5) {
            warp += -dir * 0.0035 * min(w, 2.0) * exp(-q * q * 0.45);
        } else if (kind < 1.5) {
            warp += -dir * 0.0070 * min(w, 3.0) * exp(-q * q * 0.30);
        } else if (kind < 2.5) {
            warp += -dir * 0.0090 * min(w, 3.0) * exp(-q * q * 0.33);
        } else {
            // Ring refraction: pushes pixels away from the thin shock front.
            float thick = max(o.params.z, 0.005);
            float t = (d - r) / max(r * thick, 0.0008);
            warp += dir * 0.010 * min(w, 2.0) * exp(-t * t);
        }
    }

    float3 cam = float3(0.012, 0.012, 0.03);

    if (u.misc.y > 0.5) {
        float rel = camAspect / max(screenAspect, 0.0001);
        float2 cuv = uv - 0.5;
        if (rel > 1.0) {
            cuv.x /= rel;
        } else {
            cuv.y *= rel;
        }
        cuv += 0.5;
        if (u.misc.x > 0.5) {
            cuv.x = 1.0 - cuv.x;
        }
        float2 warpUV = warp / aspectVec;
        float2 sh = u.flash.y * 0.007 * float2(sin(time * 91.0), cos(time * 77.0));
        cuv = clamp(cuv + warpUV + sh, 0.002, 0.998);
        cam = camTex.sample(camSampler, cuv).rgb;

        // Cinematic grade: a touch of contrast + cool shadows.
        float luma = dot(cam, float3(0.299, 0.587, 0.114));
        cam = mix(float3(luma), cam, 1.12);
        cam = pow(max(cam, float3(0.0)), float3(0.96));
        cam *= float3(0.98, 0.99, 1.03);

        // Vignette.
        float vig = smoothstep(0.42, 0.98, length(vq) * 1.28);
        cam *= 1.0 - 0.40 * vig;

        // Iron Man helmet drawn over the tracked face.
        if (u.flash.z > 1.5 && u.flash.z < 2.5) {
            float3 helmet = elementHelmet(uv, screenAspect, u.face, time);
            float hm = smoothstep(0.001, 0.05, dot(helmet, float3(0.33)));
            cam = mix(cam, helmet * 1.05, hm * 0.92);
            cam += helmet * hm * 0.25;
        }
    }

    int mode = int(u.flash.z + 0.5);

    // 2. Additive energy effects.
    float3 fx = float3(0.0);
    for (int i = 0; i < 96; i++) {
        if (i >= count) { break; }
        OrbGPU o = orbs[i];
        float2 delta = (uv - o.posRadius.xy) * aspectVec;
        float radius = o.posRadius.z;
        float3 col = o.colorIntensity.rgb;
        float intensity = o.colorIntensity.w;
        float kind = o.params.x;
        float phase = o.params.y;
        if (kind < 2.5) {
            fx += energyOrb(delta, radius, col, time, phase, kind, o.params.z, o.params.w) * intensity;
        } else if (kind < 3.5) {
            fx += shockRing(delta, radius, o.params.z, col, intensity);
        } else if (kind < 4.5) {
            fx += spark(delta, radius, col, time, phase) * intensity;
        } else {
            fx += elementOrb(delta, radius, col, time, phase, kind, o.params.z) * intensity;
        }
    }

    // 3. Ambient purple light while charging / exploding.
    float glow = u.misc.w;
    if (glow > 0.001) {
        float fall = 1.0 - smoothstep(0.12, 0.90, length(vq) * 1.32);
        cam += float3(0.42, 0.16, 0.95) * glow * (0.16 + 0.62 * fall);
    }

    float3 col = cam + fx;

    // Avatar mode: richer, slightly warmer colour.
    if (mode == 1) {
        col = pow(max(col, float3(0.0)), float3(0.94));
        col *= float3(1.04, 1.0, 0.97);
    }
    // Iron Man mode: cooler, teal-tinted shadows.
    if (mode == 2) {
        col *= float3(0.94, 1.0, 1.06);
    }

    // 4. Filmic-ish tonemap + saturation.
    col = 1.0 - exp(-col * 1.20);
    float l2 = dot(col, float3(0.299, 0.587, 0.114));
    col = mix(float3(l2), col, mode == 1 ? 1.16 : 1.08);

    // Impact flash: violet for Gojo, warm white for Avatar, cyan for Iron Man.
    float3 flashCol = mode == 0 ? float3(0.93, 0.86, 1.0) : (mode == 1 ? float3(1.0, 0.94, 0.82) : float3(0.72, 0.93, 1.0));
    col = mix(col, flashCol, u.flash.x * 0.80);

    // Soft vignette + very light film grain.
    float edge = 1.0 - 0.16 * smoothstep(0.55, 1.05, length(vq) * 1.25);
    col *= edge;
    float grain = hash21(uv * u.resTime.xy + fract(time) * 91.7) - 0.5;
    col += grain * 0.016;

    // 5. Unlimited Void domain overlay: monochrome high-contrast world + rushing starfield.
    float dom = u.flash.w;
    if (dom > 0.001) {
        float lum = dot(col, float3(0.299, 0.587, 0.114));
        float ink = mix(smoothstep(0.04, 0.86, lum), lum, 0.30);
        float3 base = float3(ink) * float3(0.86, 0.85, 0.97) * 0.58;
        float3 dCol = base + domainOverlay(uv, screenAspect, time);
        float dr = length((uv - 0.5) * float2(screenAspect, 1.0));
        dCol *= 1.0 - smoothstep(0.34, 0.96, dr) * 0.68;
        col = mix(col, dCol, dom);
    }

    return float4(clamp(col, 0.0, 1.0), 1.0);
}
