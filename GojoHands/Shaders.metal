#include <metal_stdlib>
using namespace metal;

// Must match `Uniforms` in Renderer.swift.
struct Uniforms {
    float4 resTime; // x: width, y: height, z: time, w: camera texture aspect
    float4 misc;    // x: mirrored, y: camera valid, z: orb count, w: purple glow
    float4 flash;   // x: flash, y: shake, z/w: reserved
};

// Must match `OrbGPU` in EffectsSimulator.swift.
struct OrbGPU {
    float4 posRadius;      // x, y: normalized screen center (top-left), z: radius (fraction of height)
    float4 colorIntensity; // rgb + intensity
    float4 params;         // x: kind (0 orb, 1 purple core, 2 blast, 3 shockwave ring), y: phase, z: a (charge / ring thickness)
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

float3 energyOrb(float2 delta, float r, float3 col, float time, float phase, float kind, float charge) {
    float d = length(delta);
    float q = d / max(r, 0.0001);
    if (q > 7.0) { return float3(0.0); }

    float2 p = delta / max(r, 0.0001);
    bool isPurple = (kind > 0.5 && kind < 1.5);
    bool isBlast = (kind > 1.5 && kind < 2.5);

    // Core & body.
    float core = exp(-q * q * (isBlast ? 5.0 : 9.0));
    float body = exp(-q * q * 2.0);
    float inside = smoothstep(1.25, 0.35, q);

    // Swirling plasma inside the sphere.
    float n1 = fbm(p * 1.9 + float2(time * 0.55 + phase, -time * 0.42 + phase * 1.3));
    float n2 = fbm(p * 3.8 + float2(-time * 0.8, time * 0.65) + n1 * 1.6);
    float ang = atan2(delta.y, delta.x);
    float swirl = 0.5 + 0.5 * sin(ang * 2.0 + q * 4.5 - time * 4.5 + n2 * 6.0 + phase * 3.0);
    float plasma = inside * (0.30 + 0.70 * swirl * (0.40 + n1));

    // Bright animated rim.
    float rimT = (q - 0.92) / 0.10;
    float rim = exp(-rimT * rimT) * (0.55 + 0.45 * sin(ang * 5.0 + time * 3.0 + phase));
    rim *= smoothstep(1.45, 1.05, q);

    // Corona + wide halo.
    float corona = 0.30 / (1.0 + q * q * 1.1);
    float halo = 0.075 / (1.0 + q * q * 0.16);

    // Orbital ring + sparks.
    float ringQ = isPurple ? 1.75 : 1.55;
    float ringW = isPurple ? 0.075 : 0.05;
    float ringT = (q - ringQ) / ringW;
    float ring = exp(-ringT * ringT);
    float ringMod = 0.45 + 0.55 * sin(ang * 3.0 + time * (isPurple ? 5.0 : 2.6) + phase);
    float sparks = pow(max(0.0, fbm(float2(ang * 1.6 + phase, time * 0.7 + phase)) - 0.5) * 2.2, 3.0);
    float sparkBand = smoothstep(ringQ + 0.6, ringQ + 0.1, q) * smoothstep(ringQ - 0.6, ringQ - 0.12, q);

    float3 c = col * (body * 0.85 + corona * 0.95 + halo * 0.5 + plasma * 1.35 + rim * 0.5);
    c += col * ring * ringMod * (isPurple ? 0.75 : 0.55);
    c += mix(col, float3(1.0), 0.5) * sparks * sparkBand * 2.4;
    c += float3(1.0, 0.97, 1.0) * core * (isBlast ? 3.4 : (isPurple ? 2.6 : 2.3));

    if (isPurple) {
        // Rotating energy rays for the Hollow Purple core.
        float rays = pow(max(0.0, sin(ang * 7.0 + time * 6.0 + n1 * 4.0)), 10.0);
        float rayBand = smoothstep(0.15, 0.45, q) * smoothstep(2.6, 1.0, q);
        c += mix(col, float3(1.0), 0.35) * rays * rayBand * (0.45 + charge * 1.7);
    }
    return c;
}

float3 shockRing(float2 delta, float r, float thick, float3 col, float alpha) {
    float d = length(delta);
    float w = max(r * thick, 0.0008);
    float t = (d - r) / w;
    float ring = exp(-t * t);
    // Soft wake trailing behind the front.
    float behind = max(0.0, r - d);
    float wake = exp(-behind / max(r * 0.16, 0.001)) * step(d, r) * 0.30;
    // Thin bright leading edge.
    float leadT = (d - r * 1.01) / max(w * 0.35, 0.0005);
    float lead = exp(-leadT * leadT) * 0.6;
    return col * (ring + wake + lead) * alpha;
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
    float2 vq = uv - 0.5;

    float3 cam = float3(0.015, 0.015, 0.035);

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
        // Subtle impact shake.
        float2 sh = u.flash.y * 0.007 * float2(sin(time * 91.0), cos(time * 77.0));
        cuv = clamp(cuv + sh, 0.002, 0.998);
        cam = camTex.sample(camSampler, cuv).rgb;

        // Stylization: slightly richer colors.
        float luma = dot(cam, float3(0.299, 0.587, 0.114));
        cam = mix(float3(luma), cam, 1.10);
        cam = pow(max(cam, float3(0.0)), float3(1.04));

        // Vignette.
        float vig = smoothstep(0.42, 0.98, length(vq) * 1.28);
        cam *= 1.0 - 0.36 * vig;
    }

    // Additive energy effects.
    float3 fx = float3(0.0);
    int count = int(u.misc.z);
    float2 aspectVec = float2(screenAspect, 1.0);
    for (int i = 0; i < 24; i++) {
        if (i >= count) { break; }
        OrbGPU o = orbs[i];
        float2 center = o.posRadius.xy;
        float radius = o.posRadius.z;
        float2 delta = (uv - center) * aspectVec;
        float3 col = o.colorIntensity.rgb;
        float intensity = o.colorIntensity.w;
        float kind = o.params.x;
        float phase = o.params.y;
        if (kind < 2.5) {
            float charge = (kind > 0.5 && kind < 1.5) ? o.params.z : 0.0;
            fx += energyOrb(delta, radius, col, time, phase, kind, charge) * intensity;
        } else {
            fx += shockRing(delta, radius, o.params.z, col, intensity);
        }
    }

    // Ambient purple light while charging / exploding.
    float glow = u.misc.w;
    if (glow > 0.001) {
        float fall = 1.0 - smoothstep(0.12, 0.85, length(vq) * 1.35);
        cam += float3(0.42, 0.16, 0.95) * glow * (0.20 + 0.80 * fall);
    }

    float3 col = cam + fx;

    // Filmic-ish tonemap.
    col = 1.0 - exp(-col * 1.15);

    // Impact flash toward white-violet.
    col = mix(col, float3(0.93, 0.86, 1.0), u.flash.x * 0.85);

    // Soft vignette on the final composite.
    float edge = 1.0 - 0.18 * smoothstep(0.55, 1.05, length(vq) * 1.25);
    col *= edge;

    return float4(col, 1.0);
}
