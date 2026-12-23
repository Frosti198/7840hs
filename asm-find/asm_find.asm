; asm-find: Zero-libc x86-64 + AVX-512BW NASM replacement for find
; Features:
;   - raw openat(O_DIRECTORY|O_RDONLY) + getdents64 + d_type
;   - statx(AT_SYMLINK_NOFOLLOW) ONLY on DT_UNKNOWN
;   - AVX-512BW case-folding for -iname
;   - -name <glob>, -iname <glob>, -maxdepth N, -type f|d|l, -a (include .git)
;   - iterative glob matcher (*, ?) with zero backtracking explosion

BITS 64
DEFAULT REL

%define SYS_write           1
%define SYS_close           3
%define SYS_getdents64      217
%define SYS_exit_group      231
%define SYS_openat          257
%define SYS_statx           332

%define AT_FDCWD            -100
%define AT_SYMLINK_NOFOLLOW 0x100
%define O_RDONLY            0
%define O_DIRECTORY         0x10000

%define STATX_TYPE          0x1
%define STX_MODE_OFF        0x1c

%define S_IFMT              0xF000
%define S_IFDIR             0x4000
%define S_IFREG             0x8000
%define S_IFLNK             0xA000

%define DT_UNKNOWN          0
%define DT_DIR              4
%define DT_REG              8
%define DT_LNK              10

%define DIRBUF_CAP          16384
%define OUT_CAP             65536
%define PATH_CAP            8192
%define FOLD_CAP            512
%define MAX_START_PATHS     64
%define MAX_RECURSE_DEPTH   256

section .rodata
    dot_path:       db ".", 0
    git_name:       db ".git", 0
    opt_name:       db "-name", 0
    opt_iname:      db "-iname", 0
    opt_maxdepth:   db "-maxdepth", 0
    opt_type:       db "-type", 0
    opt_all:        db "-a", 0
    opt_dashdash:   db "--", 0

    err_usage:      db "Usage: asm-find [path ...] [-name glob] [-iname glob] [-maxdepth N] [-type f|d|l] [-a]", 10
    err_usage_len   equ $ - err_usage
    err_arg:        db "asm-find: invalid or missing argument", 10
    err_arg_len     equ $ - err_arg

section .bss
    alignb 64
    out_buf:        resb OUT_CAP
    out_pos:        resq 1

    alignb 64
    path_buf:       resb PATH_CAP

    alignb 64
    fold_buf:       resb FOLD_CAP + 64
    alignb 64
    pat_buf:        resb FOLD_CAP + 64

    alignb 64
    statx_buf:      resb 256

    pat_ptr:        resq 1
    pat_mode:       resq 1      ; 0 = none, 1 = -name, 2 = -iname
    max_depth:      resq 1      ; default 0x7FFFFFFF
    filter_type:    resq 1      ; 0 = any, DT_REG / DT_DIR / DT_LNK
    flag_all:       resq 1      ; 0 = skip .git, 1 = include .git
    exit_code:      resq 1

    start_count:    resq 1
    start_paths:    resq MAX_START_PATHS

section .text
    global _start

; ---------------------------------------------------------------------------
; Output buffering helpers
; ---------------------------------------------------------------------------
flush_out:
    mov  rdx, [out_pos]
    test rdx, rdx
    jz   .done
    xor  r8, r8
.wloop:
    cmp  r8, rdx
    jae  .reset
    mov  eax, SYS_write
    mov  edi, 1
    lea  rsi, [out_buf + r8]
    push rdx
    sub  rdx, r8
    syscall
    pop  rdx
    test rax, rax
    jle  .reset
    add  r8, rax
    jmp  .wloop
.reset:
    mov  qword [out_pos], 0
.done:
    ret

; emit_line(rsi = ptr, rdx = len) -> writes ptr[0..len] + '\n'
align 16
emit_line:
    mov  rax, [out_pos]
    lea  rcx, [rax + rdx + 1]
    cmp  rcx, OUT_CAP
    jbe  .copy
    push rsi
    push rdx
    call flush_out
    pop  rdx
    pop  rsi
    cmp  rdx, OUT_CAP - 1
    jb   .copy_zero
    ; Path longer than buffer: write directly
    mov  eax, SYS_write
    mov  edi, 1
    syscall
    mov  byte [out_buf], 10
    mov  qword [out_pos], 1
    call flush_out
    ret
.copy_zero:
    xor  eax, eax
.copy:
    lea  rdi, [out_buf + rax]
    mov  rcx, rdx
    add  rax, rdx
    rep  movsb
    mov  byte [rdi], 10
    inc  rax
    mov  [out_pos], rax
    ret

; ---------------------------------------------------------------------------
; String helpers
; ---------------------------------------------------------------------------
; streq(rdi, rsi) -> eax = 1 if equal else 0
align 16
streq:
.lp:
    mov  al, [rdi]
    mov  dl, [rsi]
    cmp  al, dl
    jne  .ne
    test al, al
    jz   .eq
    inc  rdi
    inc  rsi
    jmp  .lp
.eq:
    mov  eax, 1
    ret
.ne:
    xor  eax, eax
    ret

; cstrlen(rdi) -> rax = length (scalar, safe for arbitrary pointers)
align 16
cstrlen:
    mov  rax, rdi
.lp:
    cmp  byte [rax], 0
    je   .done
    inc  rax
    jmp  .lp
.done:
    sub  rax, rdi
    ret

; parse_u64(rdi) -> rax = value, ecx = 1 if valid else 0
parse_u64:
    xor  eax, eax
    xor  ecx, ecx
    cmp  byte [rdi], 0
    je   .bad
.lp:
    movzx edx, byte [rdi]
    test edx, edx
    jz   .ok
    sub  edx, '0'
    cmp  edx, 9
    ja   .bad
    lea  rax, [rax + rax * 4]
    lea  rax, [rdx + rax * 2]
    inc  rdi
    jmp  .lp
.ok:
    mov  ecx, 1
    ret
.bad:
    xor  ecx, ecx
    ret

; ---------------------------------------------------------------------------
; AVX-512BW ASCII lowercase fold:
; Requires zmm10 = 'A', zmm11 = 'Z', zmm12 = 0x20 (loaded once in _start)
; fold_ascii_avx512(rdi = src, rsi = dst, rdx = len)
; Safe when src has >= 64 bytes readable tail (e.g. dirbuf + 64) or len <= 512
; ---------------------------------------------------------------------------
align 16
fold_ascii_avx512:
    cmp  rdx, FOLD_CAP
    jbe  .ok_len
    mov  rdx, FOLD_CAP
.ok_len:
    mov  rcx, rdx
.lp64:
    vmovdqu8 zmm0, [rdi]
    vpcmpub  k1, zmm0, zmm10, 5     ; >= 'A'
    vpcmpub  k2, zmm0, zmm11, 2     ; <= 'Z'
    kandq    k1, k1, k2
    vpaddb   zmm0 {k1}, zmm0, zmm12
    vmovdqu8 [rsi], zmm0
    cmp  rcx, 64
    jbe  .done
    add  rdi, 64
    add  rsi, 64
    sub  rcx, 64
    jmp  .lp64
.done:
    mov  byte [rsi + rcx], 0
    ret

; Scalar lowercase fold for arbitrary short strings (e.g. argv pattern / start path)
fold_ascii_scalar:
    xor  rcx, rcx
.lp:
    cmp  rcx, FOLD_CAP
    jae  .done
    mov  al, [rdi + rcx]
    test al, al
    jz   .done
    cmp  al, 'A'
    jb   .st
    cmp  al, 'Z'
    ja   .st
    or   al, 0x20
.st:
    mov  [rsi + rcx], al
    inc  rcx
    jmp  .lp
.done:
    mov  byte [rsi + rcx], 0
    ret

; ---------------------------------------------------------------------------
; Iterative two-pointer glob matcher:
; match_glob(rdi = text, rsi = pattern) -> eax = 1 if match else 0
; Supports '*' (any sequence) and '?' (any single char)
; ---------------------------------------------------------------------------
align 16
match_glob:
    xor  r8, r8                 ; star_pat = NULL
    xor  r9, r9                 ; star_txt = NULL
.lp:
    mov  al, [rdi]
    test al, al
    jz   .txt_end

    mov  dl, [rsi]
    cmp  dl, '*'
    je   .got_star
    cmp  dl, '?'
    je   .adv_both
    cmp  dl, al
    je   .adv_both

    ; Mismatch: backtrack to last '*' if any
    test r8, r8
    jz   .no_match
    inc  r9
    mov  rdi, r9
    mov  rsi, r8
    jmp  .lp

.got_star:
    inc  rsi
    mov  r8, rsi                ; pattern position right after '*'
    mov  r9, rdi                ; text position where '*' currently stops
    jmp  .lp

.adv_both:
    inc  rdi
    inc  rsi
    jmp  .lp

.txt_end:
    ; Consume any trailing '*' in pattern
    cmp  byte [rsi], '*'
    jne  .chk_pat_end
    inc  rsi
    jmp  .txt_end
.chk_pat_end:
    cmp  byte [rsi], 0
    sete al
    movzx eax, al
    ret
.no_match:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; Convert statx mode (eax) to DT_* in eax
; ---------------------------------------------------------------------------
mode_to_dt:
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .is_dir
    cmp  eax, S_IFREG
    je   .is_reg
    cmp  eax, S_IFLNK
    je   .is_lnk
    mov  eax, DT_UNKNOWN
    ret
.is_dir:
    mov  eax, DT_DIR
    ret
.is_reg:
    mov  eax, DT_REG
    ret
.is_lnk:
    mov  eax, DT_LNK
    ret

; ---------------------------------------------------------------------------
; match_entry(rdi = basename, esi = d_type, edx = is_start_path) -> eax = 1/0
; ---------------------------------------------------------------------------
align 16
match_entry:
    ; Type filter check
    mov  rcx, [filter_type]
    test rcx, rcx
    jz   .chk_pat
    cmp  esi, ecx
    jne  .fail

.chk_pat:
    mov  rcx, [pat_mode]
    test rcx, rcx
    jz   .ok
    cmp  rcx, 2
    je   .icase

    ; Case-sensitive -name
    mov  rsi, [pat_ptr]
    call match_glob
    ret

.icase:
    ; Case-insensitive -iname using AVX-512BW case folding
    push rdi
    test edx, edx
    jnz  .icase_scalar
    call cstrlen
    mov  rdx, rax
    pop  rdi
    lea  rsi, [fold_buf]
    call fold_ascii_avx512
    jmp  .icase_match
.icase_scalar:
    pop  rdi
    lea  rsi, [fold_buf]
    call fold_ascii_scalar
.icase_match:
    lea  rdi, [fold_buf]
    lea  rsi, [pat_buf]
    call match_glob
    ret

.ok:
    mov  eax, 1
    ret
.fail:
    xor  eax, eax
    ret

; ---------------------------------------------------------------------------
; Recursive directory walker using openat(parent_fd, d_name) + getdents64
; walk_dir(edi = dir_fd, rsi = base_len, rdx = depth)
;   depth = depth of children being read (1 for immediate children of start path)
; ---------------------------------------------------------------------------
walk_dir:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, DIRBUF_CAP + 80

    cmp  rdx, MAX_RECURSE_DEPTH
    ja   .done

    mov  ebx, edi               ; ebx = dir_fd
    mov  r12, rsi               ; r12 = base_len in path_buf
    mov  [rbp - 48], rdx        ; save depth in local slot? Wait: rbp-8..rbp-40 are callee-saved!
    ; Store depth safely at [rsp + DIRBUF_CAP + 64]
    mov  [rsp + DIRBUF_CAP + 64], rdx

    ; Zero the 64-byte SIMD guard tail right after dirbuf
    vpxorq zmm0, zmm0, zmm0
    vmovdqu8 [rsp + DIRBUF_CAP], zmm0

.read_loop:
    mov  eax, SYS_getdents64
    mov  edi, ebx
    mov  rsi, rsp
    mov  edx, DIRBUF_CAP
    syscall
    test rax, rax
    jle  .done
    mov  r14, rax               ; r14 = bytes read
    xor  r15d, r15d             ; r15 = offset in dirbuf

.ent_loop:
    cmp  r15, r14
    jae  .read_loop

    lea  r13, [rsp + r15]       ; r13 = linux_dirent64*
    movzx eax, word [r13 + 16]  ; d_reclen
    mov  [rsp + DIRBUF_CAP + 72], rax
    movzx r11d, byte [r13 + 18] ; r11d = d_type
    lea  rdi, [r13 + 19]        ; rdi = d_name

    ; Skip "." and ".."
    cmp  byte [rdi], '.'
    jne  .chk_git_fast
    cmp  byte [rdi + 1], 0
    je   .next_ent
    cmp  byte [rdi + 1], '.'
    jne  .chk_git_fast
    cmp  byte [rdi + 2], 0
    je   .next_ent

.chk_git_fast:
    ; If d_type == DT_DIR and !flag_all and d_name == ".git", skip without statx/append
    cmp  r11d, DT_DIR
    jne  .chk_unknown
    cmp  qword [flag_all], 0
    jne  .have_type
    cmp  dword [rdi], 0x7469672E    ; ".git" little-endian
    jne  .have_type
    cmp  byte [rdi + 4], 0
    je   .next_ent
    jmp  .have_type

.chk_unknown:
    cmp  r11d, DT_UNKNOWN
    jne  .have_type
    ; Only call statx when d_type == DT_UNKNOWN
    mov  eax, SYS_statx
    mov  edi, ebx
    lea  rsi, [r13 + 19]
    mov  edx, AT_SYMLINK_NOFOLLOW
    mov  r10d, STATX_TYPE
    lea  r8, [statx_buf]
    syscall
    test rax, rax
    js   .next_ent
    movzx eax, word [statx_buf + STX_MODE_OFF]
    call mode_to_dt
    mov  r11d, eax

    ; Re-check .git if resolved type is DT_DIR
    cmp  r11d, DT_DIR
    jne  .have_type
    cmp  qword [flag_all], 0
    jne  .have_type
    lea  rdi, [r13 + 19]
    cmp  dword [rdi], 0x7469672E
    jne  .have_type
    cmp  byte [rdi + 4], 0
    je   .next_ent

.have_type:
    ; Build child path in path_buf starting at r12
    lea  rdi, [path_buf + r12]
    mov  rcx, r12
    test r12, r12
    jz   .cp_name
    cmp  byte [path_buf + r12 - 1], '/'
    je   .cp_name
    cmp  rcx, PATH_CAP - 2
    jae  .next_ent
    mov  byte [rdi], '/'
    inc  rdi
    inc  rcx
.cp_name:
    lea  rsi, [r13 + 19]
.cp_lp:
    mov  al, [rsi]
    test al, al
    jz   .cp_done
    cmp  rcx, PATH_CAP - 1
    jae  .next_ent
    mov  [rdi], al
    inc  rsi
    inc  rdi
    inc  rcx
    jmp  .cp_lp
.cp_done:
    mov  byte [rdi], 0
    ; rcx = child_len, r11d = d_type

    ; Save child_len & d_type across match/emit
    push r11
    push rcx

    lea  rdi, [r13 + 19]
    mov  esi, r11d
    xor  edx, edx               ; is_start_path = 0 (safe for AVX-512 fold on dirbuf+64)
    call match_entry
    test eax, eax
    jz   .after_emit

    lea  rsi, [path_buf]
    mov  rdx, [rsp]             ; child_len
    call emit_line

.after_emit:
    pop  rcx                    ; rcx = child_len
    pop  r11                    ; r11d = d_type

    ; Recurse if directory and depth < max_depth
    cmp  r11d, DT_DIR
    jne  .restore_path
    mov  rdx, [rsp + DIRBUF_CAP + 64]
    cmp  rdx, [max_depth]
    jae  .restore_path

    push rcx
    push rdx
    mov  eax, SYS_openat
    mov  edi, ebx
    lea  rsi, [r13 + 19]
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    pop  rdx
    pop  rcx
    test rax, rax
    js   .restore_path

    push rax
    mov  edi, eax
    mov  rsi, rcx               ; child_len
    inc  rdx                    ; depth + 1
    call walk_dir
    pop  rdi
    mov  eax, SYS_close
    syscall

.restore_path:
    mov  byte [path_buf + r12], 0

.next_ent:
    add  r15, [rsp + DIRBUF_CAP + 72]
    jmp  .ent_loop

.done:
    add  rsp, DIRBUF_CAP + 80
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

; ---------------------------------------------------------------------------
; Return pointer to basename of path in rdi -> rax
; (Handles trailing slashes safely)
; ---------------------------------------------------------------------------
get_basename:
    mov  r8, rdi
    call cstrlen
    test rax, rax
    jz   .ret_start
    mov  rcx, rax
.strip:
    cmp  rcx, 1
    jbe  .scan
    cmp  byte [r8 + rcx - 1], '/'
    jne  .scan
    dec  rcx
    jmp  .strip
.scan:
    mov  rax, rcx
.blp:
    test rax, rax
    jz   .ret_start
    cmp  byte [r8 + rax - 1], '/'
    je   .found
    dec  rax
    jmp  .blp
.found:
    lea  rax, [r8 + rax]
    ret
.ret_start:
    mov  rax, r8
    ret

; ---------------------------------------------------------------------------
; Copy starting path into path_buf (stripping redundant trailing '/' except "/")
; Input: rdi = path -> rax = len
; ---------------------------------------------------------------------------
copy_start_path:
    xor  rcx, rcx
    lea  rsi, [path_buf]
.lp:
    mov  al, [rdi + rcx]
    test al, al
    jz   .done
    cmp  rcx, PATH_CAP - 1
    jae  .done
    mov  [rsi + rcx], al
    inc  rcx
    jmp  .lp
.done:
    mov  byte [rsi + rcx], 0
    mov  rax, rcx
    ret

; ---------------------------------------------------------------------------
; Entry Point
; ---------------------------------------------------------------------------
_start:
    mov  r12, [rsp]             ; argc
    lea  r13, [rsp + 8]         ; argv

    mov  qword [max_depth], 0x7FFFFFFF
    mov  qword [pat_mode], 0
    mov  qword [filter_type], 0
    mov  qword [flag_all], 0
    mov  qword [start_count], 0
    mov  qword [exit_code], 0

    mov  rbx, 1                 ; arg index
    xor  r14d, r14d             ; after "--" flag
.parse_args:
    cmp  rbx, r12
    jae  .parse_done
    mov  rsi, [r13 + rbx * 8]

    test r14d, r14d
    jnz  .add_path

    cmp  byte [rsi], '-'
    jne  .add_path
    cmp  byte [rsi + 1], 0
    je   .add_path

    ; --
    mov  rdi, rsi
    lea  rsi, [opt_dashdash]
    call streq
    test eax, eax
    jz   .chk_name
    mov  r14d, 1
    inc  rbx
    jmp  .parse_args

.chk_name:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_name]
    call streq
    test eax, eax
    jz   .chk_iname
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rax, [r13 + rbx * 8]
    mov  [pat_ptr], rax
    mov  qword [pat_mode], 1
    inc  rbx
    jmp  .parse_args

.chk_iname:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_iname]
    call streq
    test eax, eax
    jz   .chk_maxdepth
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rdi, [r13 + rbx * 8]
    mov  [pat_ptr], rdi
    lea  rsi, [pat_buf]
    call fold_ascii_scalar
    mov  qword [pat_mode], 2
    inc  rbx
    jmp  .parse_args

.chk_maxdepth:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_maxdepth]
    call streq
    test eax, eax
    jz   .chk_type
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rdi, [r13 + rbx * 8]
    call parse_u64
    test ecx, ecx
    jz   .arg_err
    mov  [max_depth], rax
    inc  rbx
    jmp  .parse_args

.chk_type:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_type]
    call streq
    test eax, eax
    jz   .chk_all
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rdi, [r13 + rbx * 8]
    cmp  byte [rdi + 1], 0
    jne  .arg_err
    movzx eax, byte [rdi]
    cmp  al, 'f'
    je   .type_f
    cmp  al, 'd'
    je   .type_d
    cmp  al, 'l'
    je   .type_l
    jmp  .arg_err
.type_f:
    mov  qword [filter_type], DT_REG
    jmp  .type_done
.type_d:
    mov  qword [filter_type], DT_DIR
    jmp  .type_done
.type_l:
    mov  qword [filter_type], DT_LNK
.type_done:
    inc  rbx
    jmp  .parse_args

.chk_all:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_all]
    call streq
    test eax, eax
    jz   .arg_err
    mov  qword [flag_all], 1
    inc  rbx
    jmp  .parse_args

.add_path:
    mov  rcx, [start_count]
    cmp  rcx, MAX_START_PATHS
    jae  .arg_err
    mov  rax, [r13 + rbx * 8]
    mov  [start_paths + rcx * 8], rax
    inc  rcx
    mov  [start_count], rcx
    inc  rbx
    jmp  .parse_args

.parse_done:
    ; Default to "." if no paths given
    cmp  qword [start_count], 0
    jne  .setup_simd
    lea  rax, [dot_path]
    mov  [start_paths], rax
    mov  qword [start_count], 1

.setup_simd:
    ; Preload AVX-512BW case-folding constants into zmm10-zmm12
    cmp  qword [pat_mode], 2
    jne  .run_paths
    mov  eax, 'A'
    vpbroadcastb zmm10, eax
    mov  eax, 'Z'
    vpbroadcastb zmm11, eax
    mov  eax, 0x20
    vpbroadcastb zmm12, eax

.run_paths:
    xor  r15, r15
.path_loop:
    cmp  r15, [start_count]
    jae  .finish
    mov  rdi, [start_paths + r15 * 8]

    ; Stat start path (AT_SYMLINK_NOFOLLOW)
    mov  eax, SYS_statx
    mov  rsi, rdi
    mov  edi, AT_FDCWD
    mov  edx, AT_SYMLINK_NOFOLLOW
    mov  r10d, STATX_TYPE
    lea  r8, [statx_buf]
    syscall
    test rax, rax
    js   .start_err

    movzx eax, word [statx_buf + STX_MODE_OFF]
    call mode_to_dt
    mov  r14d, eax              ; r14d = start d_type

    mov  rdi, [start_paths + r15 * 8]
    call copy_start_path
    mov  r12, rax               ; r12 = start path len

    ; Test start path itself against filters
    lea  rdi, [path_buf]
    call get_basename
    mov  rdi, rax
    mov  esi, r14d
    mov  edx, 1                 ; is_start_path = 1
    call match_entry
    test eax, eax
    jz   .maybe_walk

    lea  rsi, [path_buf]
    mov  rdx, r12
    call emit_line

.maybe_walk:
    cmp  r14d, DT_DIR
    jne  .next_path
    cmp  qword [max_depth], 0
    je   .next_path

    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    lea  rsi, [path_buf]
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .start_err

    push rax
    mov  edi, eax
    mov  rsi, r12
    mov  edx, 1
    call walk_dir
    pop  rdi
    mov  eax, SYS_close
    syscall

.next_path:
    inc  r15
    jmp  .path_loop

.start_err:
    mov  qword [exit_code], 1
    inc  r15
    jmp  .path_loop

.finish:
    call flush_out
    vzeroupper
    mov  eax, SYS_exit_group
    mov  rdi, [exit_code]
    syscall

.arg_err:
    mov  eax, SYS_write
    mov  edi, 2
    lea  rsi, [err_arg]
    mov  edx, err_arg_len
    syscall
    mov  eax, SYS_exit_group
    mov  edi, 2
    syscall
