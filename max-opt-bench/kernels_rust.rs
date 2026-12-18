#![allow(clippy::missing_safety_doc)]
use std::arch::x86_64::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dot_fma_rust(a: *const f32, b: *const f32, n: usize) -> f32 {
    unsafe {
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut s2 = _mm512_setzero_ps();
        let mut s3 = _mm512_setzero_ps();
        let lim = n & !63usize;
        let mut i = 0usize;
        while i < lim {
            _mm_prefetch(a.add(i + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(i + 128) as *const i8, _MM_HINT_T0);
            s0 = _mm512_fmadd_ps(_mm512_load_ps(a.add(i)), _mm512_load_ps(b.add(i)), s0);
            s1 = _mm512_fmadd_ps(_mm512_load_ps(a.add(i + 16)), _mm512_load_ps(b.add(i + 16)), s1);
            s2 = _mm512_fmadd_ps(_mm512_load_ps(a.add(i + 32)), _mm512_load_ps(b.add(i + 32)), s2);
            s3 = _mm512_fmadd_ps(_mm512_load_ps(a.add(i + 48)), _mm512_load_ps(b.add(i + 48)), s3);
            i += 64;
        }
        let sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        _mm512_reduce_add_ps(sum)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compact_ws_rust(src: *const u8, dst: *mut u8, n: usize) -> usize {
    unsafe {
        let sp = _mm512_set1_epi8(b' ' as i8);
        let mut out = dst;
        let lim = n & !63usize;
        let mut i = 0usize;
        while i < lim {
            _mm_prefetch(src.add(i + 512) as *const i8, _MM_HINT_T0);
            let v = _mm512_loadu_si512(src.add(i) as *const __m512i);
            let m = _mm512_cmpneq_epi8_mask(v, sp);
            _mm512_mask_compressstoreu_epi8(out as *mut i8, m, v);
            out = out.add(m.count_ones() as usize);
            i += 64;
        }
        while i < n {
            let b = *src.add(i);
            if b != b' ' {
                *out = b;
                out = out.add(1);
            }
            i += 1;
        }
        out.offset_from(dst) as usize
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vnni_dot_rust(u: *const u8, s: *const i8, n: usize) -> i64 {
    unsafe {
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let lim = n & !255usize;
        let mut i = 0usize;
        while i < lim {
            _mm_prefetch(u.add(i + 512) as *const i8, _MM_HINT_T0);
            _mm_prefetch(s.add(i + 512), _MM_HINT_T0);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(u.add(i) as *const _), _mm512_load_si512(s.add(i) as *const _));
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(u.add(i + 64) as *const _), _mm512_load_si512(s.add(i + 64) as *const _));
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(u.add(i + 128) as *const _), _mm512_load_si512(s.add(i + 128) as *const _));
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(u.add(i + 192) as *const _), _mm512_load_si512(s.add(i + 192) as *const _));
            i += 256;
        }
        let sum = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
        #[repr(align(64))]
        struct Aligned([i32; 16]);
        let mut tmp = Aligned([0; 16]);
        _mm512_store_si512(tmp.0.as_mut_ptr() as *mut _, sum);
        tmp.0.iter().map(|&x| x as i64).sum()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lut_stream_rust(src: *const u8, dst: *mut u8, n: usize) {
    unsafe {
        #[repr(align(64))]
        struct Lut([u8; 64]);
        static LUT: Lut = Lut(*b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/");
        let lut = _mm512_load_si512(LUT.0.as_ptr() as *const _);
        let m63 = _mm512_set1_epi8(0x3F);
        let lim = n & !255usize;
        let mut i = 0usize;
        while i < lim {
            _mm_prefetch(src.add(i + 1024) as *const i8, _MM_HINT_NTA);
            let v0 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src.add(i) as *const _), m63), lut);
            let v1 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src.add(i + 64) as *const _), m63), lut);
            let v2 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src.add(i + 128) as *const _), m63), lut);
            let v3 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src.add(i + 192) as *const _), m63), lut);
            _mm512_stream_si512(dst.add(i) as *mut _, v0);
            _mm512_stream_si512(dst.add(i + 64) as *mut _, v1);
            _mm512_stream_si512(dst.add(i + 128) as *mut _, v2);
            _mm512_stream_si512(dst.add(i + 192) as *mut _, v3);
            i += 256;
        }
        _mm_sfence();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsqrt_soa_rust(
    x: *const f32,
    y: *const f32,
    z: *const f32,
    out: *mut f32,
    n: usize,
) -> f32 {
    unsafe {
        let half = _mm512_set1_ps(0.5);
        let three = _mm512_set1_ps(1.5);
        let eps = _mm512_set1_ps(1e-6);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let lim = n & !31usize;
        let mut i = 0usize;
        while i < lim {
            let x0 = _mm512_load_ps(x.add(i));
            let y0 = _mm512_load_ps(y.add(i));
            let z0 = _mm512_load_ps(z.add(i));
            let d0 = _mm512_add_ps(_mm512_fmadd_ps(z0, z0, _mm512_fmadd_ps(y0, y0, _mm512_mul_ps(x0, x0))), eps);
            let r0 = _mm512_rsqrt14_ps(d0);
            let r0 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(_mm512_mul_ps(d0, half), _mm512_mul_ps(r0, r0), three));
            _mm512_store_ps(out.add(i), r0);
            acc0 = _mm512_add_ps(acc0, r0);

            let x1 = _mm512_load_ps(x.add(i + 16));
            let y1 = _mm512_load_ps(y.add(i + 16));
            let z1 = _mm512_load_ps(z.add(i + 16));
            let d1 = _mm512_add_ps(_mm512_fmadd_ps(z1, z1, _mm512_fmadd_ps(y1, y1, _mm512_mul_ps(x1, x1))), eps);
            let r1 = _mm512_rsqrt14_ps(d1);
            let r1 = _mm512_mul_ps(r1, _mm512_fnmadd_ps(_mm512_mul_ps(d1, half), _mm512_mul_ps(r1, r1), three));
            _mm512_store_ps(out.add(i + 16), r1);
            acc1 = _mm512_add_ps(acc1, r1);
            i += 32;
        }
        _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn biquad7_rust(
    in_l: *const f64,
    in_r: *const f64,
    out_l: *mut f64,
    out_r: *mut f64,
    coeffs: *const f64,
    n: usize,
) {
    unsafe {
        let mut z1 = [_mm_setzero_pd(); 7];
        let mut z2 = [_mm_setzero_pd(); 7];
        let mut b0 = [_mm_setzero_pd(); 7];
        let mut b1 = [_mm_setzero_pd(); 7];
        let mut b2 = [_mm_setzero_pd(); 7];
        let mut a1 = [_mm_setzero_pd(); 7];
        let mut a2 = [_mm_setzero_pd(); 7];
        for s in 0..7 {
            b0[s] = _mm_set1_pd(*coeffs.add(s * 5));
            b1[s] = _mm_set1_pd(*coeffs.add(s * 5 + 1));
            b2[s] = _mm_set1_pd(*coeffs.add(s * 5 + 2));
            a1[s] = _mm_set1_pd(*coeffs.add(s * 5 + 3));
            a2[s] = _mm_set1_pd(*coeffs.add(s * 5 + 4));
        }
        for i in 0..n {
            let mut x = _mm_set_pd(*in_r.add(i), *in_l.add(i));
            for s in 0..7 {
                let y = _mm_fmadd_pd(b0[s], x, z1[s]);
                z1[s] = _mm_fnmadd_pd(a1[s], y, _mm_fmadd_pd(b1[s], x, z2[s]));
                z2[s] = _mm_fnmadd_pd(a2[s], y, _mm_mul_pd(b2[s], x));
                x = y;
            }
            *out_l.add(i) = _mm_cvtsd_f64(x);
            *out_r.add(i) = _mm_cvtsd_f64(_mm_unpackhi_pd(x, x));
        }
    }
}
