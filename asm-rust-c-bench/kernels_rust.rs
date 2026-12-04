// kernels_rust.rs — Idiomatic 100% Safe Rust kernels + thin C FFI wrappers

mod safe_kernels {
    #![forbid(unsafe_code)]

    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    pub fn filter8_u8(dst: &mut [u8], src: &[u8]) {
        for (i, d) in dst.iter_mut().enumerate() {
            let w = &src[i..i + 8];
            let acc = -(w[0] as i32 + w[7] as i32)
                + 3 * (w[1] as i32 + w[6] as i32)
                - 7 * (w[2] as i32 + w[5] as i32)
                + 21 * (w[3] as i32 + w[4] as i32)
                + 16;
            *d = (acc >> 5).clamp(0, 255) as u8;
        }
    }

    pub fn compact_ws(dst: &mut [u8], src: &[u8]) -> usize {
        let mut out = 0usize;
        for &b in src {
            if b > 0x20 {
                dst[out] = b;
                out += 1;
            }
        }
        out
    }

    pub fn lut64_xor(dst: &mut [u32], src: &[u8], lut: &[u32; 64]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d ^= lut[(s & 63) as usize];
        }
    }

    pub fn pointer_chase(nodes: &[u32], start: u32, steps: usize) -> u32 {
        let mut cur = start;
        for _ in 0..steps {
            cur = nodes[cur as usize];
        }
        cur
    }

    #[repr(C)]
    pub struct ParticleAoS {
        pub x: f32,
        pub y: f32,
        pub vx: f32,
        pub vy: f32,
        pub id: u32,
        pub flags: u32,
        pub pad: [u8; 40],
    }

    #[repr(C, align(64))]
    pub struct ParticleBlock16 {
        pub x: [f32; 16],
        pub y: [f32; 16],
        pub vx: [f32; 16],
        pub vy: [f32; 16],
    }

    pub fn aos_step(particles: &mut [ParticleAoS], dt: f32, damp: f32) {
        for p in particles {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.vx *= damp;
            p.vy *= damp;
        }
    }

    pub fn soa_step(
        x: &mut [f32],
        y: &mut [f32],
        vx: &mut [f32],
        vy: &mut [f32],
        dt: f32,
        damp: f32,
    ) {
        let n = x.len().min(y.len()).min(vx.len()).min(vy.len());
        for (((xi, yi), vxi), vyi) in x[..n]
            .iter_mut()
            .zip(&mut y[..n])
            .zip(&mut vx[..n])
            .zip(&mut vy[..n])
        {
            *xi += *vxi * dt;
            *yi += *vyi * dt;
            *vxi *= damp;
            *vyi *= damp;
        }
    }

    pub fn aosoa_step(blocks: &mut [ParticleBlock16], dt: f32, damp: f32) {
        for b in blocks {
            for i in 0..16 {
                b.x[i] += b.vx[i] * dt;
                b.y[i] += b.vy[i] * dt;
                b.vx[i] *= damp;
                b.vy[i] *= damp;
            }
        }
    }

    pub fn aosoa_stream(
        dst: &mut [ParticleBlock16],
        src: &[ParticleBlock16],
        dt: f32,
        damp: f32,
    ) {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            for i in 0..16 {
                let vx = s.vx[i];
                let vy = s.vy[i];
                d.x[i] = s.x[i] + vx * dt;
                d.y[i] = s.y[i] + vy * dt;
                d.vx[i] = vx * damp;
                d.vy[i] = vy * damp;
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    let sa = core::slice::from_raw_parts(a, n);
    let sb = core::slice::from_raw_parts(b, n);
    safe_kernels::dot_f32(sa, sb)
}

#[no_mangle]
pub unsafe extern "C" fn rust_filter8_u8(dst: *mut u8, src: *const u8, n: usize) {
    let sd = core::slice::from_raw_parts_mut(dst, n);
    let ss = core::slice::from_raw_parts(src, n + 7);
    safe_kernels::filter8_u8(sd, ss);
}

#[no_mangle]
pub unsafe extern "C" fn rust_compact_ws(dst: *mut u8, src: *const u8, n: usize) -> usize {
    let sd = core::slice::from_raw_parts_mut(dst, n);
    let ss = core::slice::from_raw_parts(src, n);
    safe_kernels::compact_ws(sd, ss)
}

#[no_mangle]
pub unsafe extern "C" fn rust_lut64_xor(
    dst: *mut u32,
    src: *const u8,
    lut: *const u32,
    n: usize,
) {
    let sd = core::slice::from_raw_parts_mut(dst, n);
    let ss = core::slice::from_raw_parts(src, n);
    let sl = &*(lut as *const [u32; 64]);
    safe_kernels::lut64_xor(sd, ss, sl);
}

#[no_mangle]
pub unsafe extern "C" fn rust_pointer_chase(
    nodes: *const u32,
    len: usize,
    start: u32,
    steps: usize,
) -> u32 {
    let sn = core::slice::from_raw_parts(nodes, len);
    safe_kernels::pointer_chase(sn, start, steps)
}

#[no_mangle]
pub unsafe extern "C" fn rust_aos_step(
    p: *mut safe_kernels::ParticleAoS,
    n: usize,
    dt: f32,
    damp: f32,
) {
    let sp = core::slice::from_raw_parts_mut(p, n);
    safe_kernels::aos_step(sp, dt, damp);
}

#[no_mangle]
pub unsafe extern "C" fn rust_soa_step(
    x: *mut f32,
    y: *mut f32,
    vx: *mut f32,
    vy: *mut f32,
    n: usize,
    dt: f32,
    damp: f32,
) {
    let sx = core::slice::from_raw_parts_mut(x, n);
    let sy = core::slice::from_raw_parts_mut(y, n);
    let svx = core::slice::from_raw_parts_mut(vx, n);
    let svy = core::slice::from_raw_parts_mut(vy, n);
    safe_kernels::soa_step(sx, sy, svx, svy, dt, damp);
}

#[no_mangle]
pub unsafe extern "C" fn rust_aosoa_step(
    blocks: *mut safe_kernels::ParticleBlock16,
    num_blocks: usize,
    dt: f32,
    damp: f32,
) {
    let sb = core::slice::from_raw_parts_mut(blocks, num_blocks);
    safe_kernels::aosoa_step(sb, dt, damp);
}

#[no_mangle]
pub unsafe extern "C" fn rust_aosoa_stream(
    dst: *mut safe_kernels::ParticleBlock16,
    src: *const safe_kernels::ParticleBlock16,
    num_blocks: usize,
    dt: f32,
    damp: f32,
) {
    let sd = core::slice::from_raw_parts_mut(dst, num_blocks);
    let ss = core::slice::from_raw_parts(src, num_blocks);
    safe_kernels::aosoa_stream(sd, ss, dt, damp);
}
