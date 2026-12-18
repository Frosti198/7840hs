; =============================================================================
; asm-grep — Pure Static x86-64 NASM AVX-512BW Recursive Search Utility
; Zero libc, direct Linux syscalls, ~6 KB ELF, 2-byte AVX-512 SIMD filter!
;
; Usage: asm-grep [-i] [-c] [-l] <pattern> [path ...]
;   -i  ASCII case-insensitive search
;   -c  Print count of matching lines per file (or total for stdin)
;   -l  Print only filenames with matches
; =============================================================================

default rel
bits 64

; Linux x86-64 syscall numbers
%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_fstat       5
%define SYS_mmap        9
%define SYS_munmap      11
%define SYS_ioctl       16
%define SYS_getdents64  217
%define SYS_exit_group  231
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_DIRECTORY     0x10000
%define PROT_READ       1
%define MAP_PRIVATE     2
%define TCGETS          0x5401

%define S_IFMT          0xF000
%define S_IFDIR         0x4000
%define S_IFREG         0x8000

%define DT_UNKNOWN      0
%define DT_DIR          4
%define DT_REG          8

%define OUTBUF_CAP      65536
%define DIRBUF_CAP      16384
%define STDIN_CAP       (8 * 1024 * 1024)   ; 8 MiB mmap buffer for stdin

section .rodata
str_usage:      db "Usage: asm-grep [-i] [-c] [-l] <pattern> [path ...]", 10
str_usage_len   equ $ - str_usage
str_dot:        db ".", 0
str_stdin_lbl:  db "(standard input)", 0

; ANSI color sequences (used only when stdout is a TTY)
ansi_file:      db 27, "[35m"
ansi_file_len   equ $ - ansi_file
ansi_line:      db 27, "[32m"
ansi_line_len   equ $ - ansi_line
ansi_match:     db 27, "[1;31m"
ansi_match_len  equ $ - ansi_match
ansi_reset:     db 27, "[0m"
ansi_reset_len  equ $ - ansi_reset

; Skipped directory names
skip_git:       db ".git", 0
skip_target:    db "target", 0
skip_node:      db "node_modules", 0

section .bss
align 64
outbuf:         resb OUTBUF_CAP
outbuf_len:     resq 1

pat_ptr:        resq 1
pat_len:        resq 1
pat_lo:         resb 256        ; lowercased pattern copy for -i

flag_icase:     resb 1
flag_count:     resb 1
flag_files:     resb 1
flag_tty_out:   resb 1
flag_show_name: resb 1
any_match:      resb 1

stat_buf:       resb 144
termios_buf:    resb 64
num_buf:        resb 32
path_buf:       resb 4096       ; current path for recursive directory walk

section .text
global _start

; =============================================================================
; Buffered stdout helpers (64 KiB buffer)
; =============================================================================
flush_out:
    push rax
    push rdi
    push rsi
    push rdx
    push rcx
    push r11
    mov  rdx, [outbuf_len]
    test rdx, rdx
    jz   .fl_done
    mov  eax, SYS_write
    mov  edi, 1
    lea  rsi, [outbuf]
    syscall
    mov  qword [outbuf_len], 0
.fl_done:
    pop  r11
    pop  rcx
    pop  rdx
    pop  rsi
    pop  rdi
    pop  rax
    ret

; emit_bytes(rsi = ptr, rdx = len)
emit_bytes:
    test rdx, rdx
    jz   .eb_ret
    mov  rax, [outbuf_len]
    lea  rcx, [rax + rdx]
    cmp  rcx, OUTBUF_CAP
    jb   .eb_copy
    call flush_out
    cmp  rdx, OUTBUF_CAP
    jb   .eb_copy_zero
    ; Huge slice: write directly
    push rdi
    push rcx
    push r11
    mov  eax, SYS_write
    mov  edi, 1
    syscall
    pop  r11
    pop  rcx
    pop  rdi
    ret
.eb_copy_zero:
    xor  eax, eax
.eb_copy:
    push rdi
    push rsi
    push rcx
    lea  rdi, [outbuf + rax]
    mov  rcx, rdx
    add  [outbuf_len], rdx
    rep  movsb
    pop  rcx
    pop  rsi
    pop  rdi
.eb_ret:
    ret

; emit_char(al = byte)
emit_char:
    mov  rcx, [outbuf_len]
    cmp  rcx, OUTBUF_CAP
    jb   .ec_put
    push rax
    call flush_out
    pop  rax
    xor  ecx, ecx
.ec_put:
    lea  rdx, [outbuf]
    mov  [rdx + rcx], al
    inc  rcx
    mov  [outbuf_len], rcx
    ret

; emit_cstr(rsi = nul-terminated string)
emit_cstr:
    push rdi
    push rcx
    push rdx
    mov  rdi, rsi
    xor  eax, eax
    mov  rcx, -1
    repne scasb
    not  rcx
    dec  rcx
    mov  rdx, rcx
    call emit_bytes
    pop  rdx
    pop  rcx
    pop  rdi
    ret

; emit_u64(rax = unsigned integer)
emit_u64:
    push rbx
    push rcx
    push rdx
    push rsi
    lea  rsi, [num_buf + 31]
    mov  rcx, 0
    mov  rbx, 10
.eu_loop:
    xor  edx, edx
    div  rbx
    add  dl, '0'
    dec  rsi
    mov  [rsi], dl
    inc  rcx
    test rax, rax
    jnz  .eu_loop
    mov  rdx, rcx
    call emit_bytes
    pop  rsi
    pop  rdx
    pop  rcx
    pop  rbx
    ret

; =============================================================================
; String helpers
; =============================================================================
; streq(rdi, rsi) -> eax = 1 if equal else 0
streq:
.sq_loop:
    mov  al, [rdi]
    mov  dl, [rsi]
    cmp  al, dl
    jne  .sq_no
    test al, al
    jz   .sq_yes
    inc  rdi
    inc  rsi
    jmp  .sq_loop
.sq_yes:
    mov  eax, 1
    ret
.sq_no:
    xor  eax, eax
    ret

; =============================================================================
; AVX-512 Newline Counter: count_newlines(rdi = start, rsi = end) -> rax = count
; Uses vpcmpeqb (64 bytes/iter) + kmovq + popcnt!
; =============================================================================
count_newlines:
    xor  eax, eax
    cmp  rdi, rsi
    jae  .cn_done
    mov  edx, 10
    vpbroadcastb zmm10, edx
    mov  rcx, rsi
    sub  rcx, rdi
.cn_vec:
    cmp  rcx, 64
    jb   .cn_tail
    vpcmpeqb k3, zmm10, [rdi]
    kmovq r8, k3
    popcnt r8, r8
    add  rax, r8
    add  rdi, 64
    sub  rcx, 64
    jmp  .cn_vec
.cn_tail:
    test rcx, rcx
    jz   .cn_done
.cn_scalar:
    cmp  byte [rdi], 10
    sete dl
    movzx edx, dl
    add  rax, rdx
    inc  rdi
    dec  rcx
    jnz  .cn_scalar
.cn_done:
    ret

; =============================================================================
; Binary file detector: is_binary(rdi = buf, rsi = len) -> eax = 1 if NUL in first 512B
; =============================================================================
is_binary:
    cmp  rsi, 512
    jbe  .ib_cap
    mov  rsi, 512
.ib_cap:
    vpxorq zmm11, zmm11, zmm11
.ib_vec:
    cmp  rsi, 64
    jb   .ib_tail
    vpcmpeqb k3, zmm11, [rdi]
    kmovq rax, k3
    test rax, rax
    jnz  .ib_yes
    add  rdi, 64
    sub  rsi, 64
    jmp  .ib_vec
.ib_tail:
    test rsi, rsi
    jz   .ib_no
.ib_sc:
    cmp  byte [rdi], 0
    je   .ib_yes
    inc  rdi
    dec  rsi
    jnz  .ib_sc
.ib_no:
    xor  eax, eax
    ret
.ib_yes:
    mov  eax, 1
    ret

; =============================================================================
; Core AVX-512 Buffer Search:
; search_buffer(rdi = buf_start, rsi = buf_len, rdx = label_cstr)
; Uses 2-byte SIMD filter: zmm0 = pat[0], zmm1 = pat[pat_len-1], zmm2 = 0x20
; =============================================================================
search_buffer:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, 48
    ; Locals on stack:
    ; [rsp +  0] = buf_start
    ; [rsp +  8] = buf_end
    ; [rsp + 16] = label_cstr
    ; [rsp + 24] = match_count
    ; [rsp + 32] = last_nl_ptr
    ; [rsp + 40] = cur_line_num

    mov  [rsp +  0], rdi
    lea  rax, [rdi + rsi]
    mov  [rsp +  8], rax
    mov  [rsp + 16], rdx
    mov  qword [rsp + 24], 0
    mov  [rsp + 32], rdi
    mov  qword [rsp + 40], 1

    mov  r14, [pat_len]
    test r14, r14
    jz   .sb_done
    cmp  rsi, r14
    jb   .sb_done

    ; Skip binary files (NUL byte in first 512 bytes)
    push rdi
    push rsi
    call is_binary
    pop  rsi
    pop  rdi
    test eax, eax
    jnz  .sb_done

    ; Prepare AVX-512 broadcast registers
    dec  r14                        ; r14 = pat_len - 1
    cmp  byte [flag_icase], 0
    jne  .sb_prep_icase
    mov  rbx, [pat_ptr]
    movzx eax, byte [rbx]
    vpbroadcastb zmm0, eax
    movzx eax, byte [rbx + r14]
    vpbroadcastb zmm1, eax
    jmp  .sb_start_scan

.sb_prep_icase:
    lea  rbx, [pat_lo]
    movzx eax, byte [rbx]
    vpbroadcastb zmm0, eax
    movzx eax, byte [rbx + r14]
    vpbroadcastb zmm1, eax
    mov  eax, 0x20
    vpbroadcastb zmm2, eax

.sb_start_scan:
    mov  r12, [rsp + 0]             ; r12 = current scan pointer
    mov  r13, [rsp + 8]             ; r13 = buf_end
    mov  r15, r13
    sub  r15, r14
    sub  r15, 64                    ; r15 = safe end for 64B SIMD reads (buf_end - (pat_len-1) - 64)
    cmp  r15, [rsp + 0]
    jb   .sb_scalar_tail            ; file too small for 64B SIMD

    cmp  byte [flag_icase], 0
    jne  .sb_vec_icase

; --- Hot Loop: Case-Sensitive AVX-512 2-byte filter (64 bytes/iter!) ---
align 32
.sb_vec_cs:
    cmp  r12, r15
    ja   .sb_scalar_tail
    vpcmpeqb k1, zmm0, [r12]
    vpcmpeqb k2, zmm1, [r12 + r14]
    kandq    k1, k1, k2
    kmovq    rax, k1
    test     rax, rax
    jnz      .sb_vec_hit_cs
    add      r12, 64
    jmp      .sb_vec_cs

.sb_vec_hit_cs:
    ; Iterate set bits in rax via tzcnt + blsr
.sb_bit_cs:
    tzcnt rcx, rax
    lea   rdi, [r12 + rcx]          ; candidate match ptr
    ; Verify full pattern (middle bytes 1 .. pat_len-2)
    cmp   r14, 1
    jbe   .sb_confirmed_hit         ; pat_len == 1 or 2 -> already 100% verified!
    push  rax
    push  rcx
    mov   rsi, [pat_ptr]
    mov   rcx, r14
    dec   rcx                       ; pat_len - 2 bytes
    inc   rdi
    inc   rsi
    repe  cmpsb
    pop   rcx
    pop   rax
    jne   .sb_next_bit_cs
    lea   rdi, [r12 + rcx]
    jmp   .sb_confirmed_hit
.sb_next_bit_cs:
    blsr  rax, rax
    jnz   .sb_bit_cs
    add   r12, 64
    jmp   .sb_vec_cs

; --- Hot Loop: Case-Insensitive (-i) AVX-512 2-byte filter ---
align 32
.sb_vec_icase:
    cmp  r12, r15
    ja   .sb_scalar_tail
    vmovdqu8 zmm3, [r12]
    vporq    zmm3, zmm3, zmm2
    vpcmpeqb k1, zmm0, zmm3
    vmovdqu8 zmm4, [r12 + r14]
    vporq    zmm4, zmm4, zmm2
    vpcmpeqb k2, zmm1, zmm4
    kandq    k1, k1, k2
    kmovq    rax, k1
    test     rax, rax
    jnz      .sb_vec_hit_ic
    add      r12, 64
    jmp      .sb_vec_icase

.sb_vec_hit_ic:
.sb_bit_ic:
    tzcnt rcx, rax
    lea   rdi, [r12 + rcx]
    push  rax
    push  rcx
    call  verify_match_icase
    pop   rcx
    pop   rax
    test  edx, edx
    jnz   .sb_confirmed_hit_ic
    blsr  rax, rax
    jnz   .sb_bit_ic
    add   r12, 64
    jmp   .sb_vec_icase

.sb_confirmed_hit_ic:
    lea   rdi, [r12 + rcx]
    jmp   .sb_confirmed_hit

; --- Scalar Tail (< 64 bytes remaining) ---
.sb_scalar_tail:
    mov  rax, r13
    sub  rax, r14                   ; last valid start + 1 = buf_end - (pat_len - 1)
.sb_sc_loop:
    cmp  r12, rax
    jae  .sb_finish_file
    mov  rdi, r12
    cmp  byte [flag_icase], 0
    jne  .sb_sc_ic
    ; Case-sensitive compare
    mov  rsi, [pat_ptr]
    mov  rcx, [pat_len]
    push rdi
    repe cmpsb
    pop  rdi
    je   .sb_confirmed_hit
    inc  r12
    jmp  .sb_sc_loop
.sb_sc_ic:
    push rax
    call verify_match_icase
    pop  rax
    test edx, edx
    jnz  .sb_confirmed_hit
    inc  r12
    jmp  .sb_sc_loop

; --- Confirmed Match at rdi! Find line boundaries, output, jump past line ---
.sb_confirmed_hit:
    mov  byte [any_match], 1
    inc  qword [rsp + 24]           ; match_count++

    ; If -l (files only), print filename and stop scanning this file!
    cmp  byte [flag_files], 0
    je   .sb_not_files_only
    mov  rsi, [rsp + 16]
    call emit_cstr
    mov  al, 10
    call emit_char
    jmp  .sb_done

.sb_not_files_only:
    ; Scan backwards from rdi to find line_start (r8)
    mov  r8, rdi
    mov  rax, [rsp + 0]             ; buf_start
.sb_find_ls:
    cmp  r8, rax
    jbe  .sb_got_ls
    cmp  byte [r8 - 1], 10
    je   .sb_got_ls
    dec  r8
    jmp  .sb_find_ls
.sb_got_ls:
    ; Scan forwards from rdi + pat_len to find line_end (r9)
    mov  r9, rdi
    add  r9, [pat_len]
.sb_find_le:
    cmp  r9, r13
    jae  .sb_got_le
    cmp  byte [r9], 10
    je   .sb_got_le
    inc  r9
    jmp  .sb_find_le
.sb_got_le:
    ; If -c (count only), skip printing line and jump straight past line_end!
    cmp  byte [flag_count], 0
    jne  .sb_advance_line

    ; Compute line number lazily via AVX-512 count_newlines(last_nl_ptr, line_start)
    push rdi
    push r8
    push r9
    mov  rdi, [rsp + 32 + 24]       ; last_nl_ptr
    mov  rsi, r8                    ; line_start
    call count_newlines
    add  [rsp + 40 + 24], rax       ; cur_line_num += newlines
    pop  r9
    pop  r8
    pop  rdi
    mov  [rsp + 32], r8             ; last_nl_ptr = line_start

    ; Emit filename if flag_show_name != 0
    push rdi
    push r8
    push r9
    cmp  byte [flag_show_name], 0
    je   .sb_no_fname
    cmp  byte [flag_tty_out], 0
    je   .sb_fn_plain
    lea  rsi, [ansi_file]
    mov  rdx, ansi_file_len
    call emit_bytes
.sb_fn_plain:
    mov  rsi, [rsp + 16 + 24]
    call emit_cstr
    cmp  byte [flag_tty_out], 0
    je   .sb_fn_colon
    lea  rsi, [ansi_reset]
    mov  rdx, ansi_reset_len
    call emit_bytes
.sb_fn_colon:
    mov  al, ':'
    call emit_char
.sb_no_fname:
    ; Emit line number
    cmp  byte [flag_tty_out], 0
    je   .sb_ln_plain
    lea  rsi, [ansi_line]
    mov  rdx, ansi_line_len
    call emit_bytes
.sb_ln_plain:
    mov  rax, [rsp + 40 + 24]
    call emit_u64
    cmp  byte [flag_tty_out], 0
    je   .sb_ln_colon
    lea  rsi, [ansi_reset]
    mov  rdx, ansi_reset_len
    call emit_bytes
.sb_ln_colon:
    mov  al, ':'
    call emit_char

    ; Emit line content (with red highlight around match if TTY)
    pop  r9                         ; line_end
    pop  r8                         ; line_start
    pop  rdi                        ; match_ptr

    cmp  byte [flag_tty_out], 0
    je   .sb_line_plain

    ; Prefix: [line_start .. match_ptr)
    mov  rsi, r8
    mov  rdx, rdi
    sub  rdx, r8
    push rdi
    push r9
    call emit_bytes
    ; Red ANSI
    lea  rsi, [ansi_match]
    mov  rdx, ansi_match_len
    call emit_bytes
    ; Match: [match_ptr .. match_ptr + pat_len)
    mov  rsi, [rsp + 8]
    mov  rdx, [pat_len]
    call emit_bytes
    ; Reset ANSI
    lea  rsi, [ansi_reset]
    mov  rdx, ansi_reset_len
    call emit_bytes
    ; Suffix: [match_ptr + pat_len .. line_end)
    pop  r9
    pop  rdi
    mov  rsi, rdi
    add  rsi, [pat_len]
    mov  rdx, r9
    sub  rdx, rsi
    push r9
    call emit_bytes
    mov  al, 10
    call emit_char
    pop  r9
    jmp  .sb_advance_line

.sb_line_plain:
    mov  rsi, r8
    mov  rdx, r9
    sub  rdx, r8
    push r9
    call emit_bytes
    mov  al, 10
    call emit_char
    pop  r9

.sb_advance_line:
    lea  r12, [r9 + 1]              ; skip past '\n'
    cmp  r12, r13
    jae  .sb_finish_file
    cmp  byte [flag_icase], 0
    jne  .sb_vec_icase
    jmp  .sb_vec_cs

.sb_finish_file:
    cmp  byte [flag_count], 0
    je   .sb_done
    mov  rax, [rsp + 24]
    test rax, rax
    jz   .sb_done
    cmp  byte [flag_show_name], 0
    je   .sb_cnt_only
    mov  rsi, [rsp + 16]
    call emit_cstr
    mov  al, ':'
    call emit_char
.sb_cnt_only:
    mov  rax, [rsp + 24]
    call emit_u64
    mov  al, 10
    call emit_char

.sb_done:
    add  rsp, 48
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

; Helper: verify_match_icase(rdi = candidate) -> edx = 1 if match else 0
verify_match_icase:
    push rdi
    push rsi
    push rcx
    lea  rsi, [pat_lo]
    mov  rcx, [pat_len]
.vmi_loop:
    mov  al, [rdi]
    cmp  al, 'A'
    jb   .vmi_cmp
    cmp  al, 'Z'
    ja   .vmi_cmp
    or   al, 0x20
.vmi_cmp:
    cmp  al, [rsi]
    jne  .vmi_no
    inc  rdi
    inc  rsi
    dec  rcx
    jnz  .vmi_loop
    mov  edx, 1
    pop  rcx
    pop  rsi
    pop  rdi
    ret
.vmi_no:
    xor  edx, edx
    pop  rcx
    pop  rsi
    pop  rdi
    ret

; =============================================================================
; Process a regular file via openat + fstat + mmap + search_buffer + munmap
; process_file(rdi = path_cstr)
; =============================================================================
process_file:
    push rbx
    push r12
    push r13
    mov  r12, rdi                   ; save path

    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, r12
    mov  edx, O_RDONLY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .pf_ret
    mov  rbx, rax                   ; rbx = fd

    mov  eax, SYS_fstat
    mov  rdi, rbx
    lea  rsi, [stat_buf]
    syscall
    test rax, rax
    js   .pf_close

    mov  eax, [stat_buf + 24]       ; st_mode
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .pf_is_dir
    cmp  eax, S_IFREG
    jne  .pf_close

    mov  r13, [stat_buf + 48]       ; st_size
    test r13, r13
    jle  .pf_close

    ; mmap(NULL, st_size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov  eax, SYS_mmap
    xor  edi, edi
    mov  rsi, r13
    mov  edx, PROT_READ
    mov  r10d, MAP_PRIVATE
    mov  r8, rbx
    xor  r9d, r9d
    syscall
    cmp  rax, -4095
    jae  .pf_close

    push rax                        ; save mapped ptr
    mov  rdi, rax
    mov  rsi, r13
    mov  rdx, r12
    call search_buffer
    pop  rdi

    mov  eax, SYS_munmap
    mov  rsi, r13
    syscall
    jmp  .pf_close

.pf_is_dir:
    mov  eax, SYS_close
    mov  rdi, rbx
    syscall
    mov  rdi, r12
    call walk_dir
    jmp  .pf_ret

.pf_close:
    mov  eax, SYS_close
    mov  rdi, rbx
    syscall
.pf_ret:
    pop  r13
    pop  r12
    pop  rbx
    ret

; =============================================================================
; Recursive directory walker via getdents64 (skips .git, target, node_modules)
; walk_dir(rdi = dir_path_cstr)
; =============================================================================
walk_dir:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, DIRBUF_CAP + 4112     ; local dirbuf (16K) + child_path (4K)
    ; [rsp + 0 .. DIRBUF_CAP-1] = dirbuf
    ; [rsp + DIRBUF_CAP ..]     = child_path (4096B)

    mov  r12, rdi                   ; r12 = dir_path
    mov  byte [flag_show_name], 1

    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, r12
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .wd_done
    mov  rbx, rax                   ; rbx = dir_fd

    ; Copy dir_path into child_path and compute base length (r13)
    lea  rdi, [rsp + DIRBUF_CAP]
    mov  rsi, r12
    xor  r13d, r13d
.wd_cp_base:
    mov  al, [rsi + r13]
    mov  [rdi + r13], al
    test al, al
    jz   .wd_cp_end
    inc  r13
    cmp  r13, 3800
    jb   .wd_cp_base
    jmp  .wd_close
.wd_cp_end:
    ; Ensure trailing '/' unless dir_path already ends with '/'
    test r13, r13
    jz   .wd_read
    cmp  byte [rdi + r13 - 1], '/'
    je   .wd_read
    mov  byte [rdi + r13], '/'
    inc  r13

.wd_read:
    mov  eax, SYS_getdents64
    mov  rdi, rbx
    mov  rsi, rsp                   ; dirbuf
    mov  edx, DIRBUF_CAP
    syscall
    test rax, rax
    jle  .wd_close
    mov  r14, rax                   ; bytes read
    xor  r15d, r15d                 ; offset in dirbuf

.wd_entry:
    cmp  r15, r14
    jae  .wd_read
    lea  rsi, [rsp + r15]           ; linux_dirent64*
    movzx ecx, word [rsi + 16]      ; d_reclen
    movzx edx, byte [rsi + 18]      ; d_type
    lea  rax, [rsi + 19]            ; d_name

    ; Skip "." and ".."
    cmp  byte [rax], '.'
    jne  .wd_chk_skip
    cmp  byte [rax + 1], 0
    je   .wd_next
    cmp  byte [rax + 1], '.'
    jne  .wd_chk_skip
    cmp  byte [rax + 2], 0
    je   .wd_next

.wd_chk_skip:
    ; Skip .git, target, node_modules if directory
    cmp  edx, DT_DIR
    jne  .wd_build_child
    push rax
    push rcx
    push rdx
    mov  rdi, rax
    lea  rsi, [skip_git]
    call streq
    test eax, eax
    jnz  .wd_skip_pop
    mov  rdi, [rsp + 16]
    lea  rsi, [skip_target]
    call streq
    test eax, eax
    jnz  .wd_skip_pop
    mov  rdi, [rsp + 16]
    lea  rsi, [skip_node]
    call streq
    test eax, eax
    jnz  .wd_skip_pop
    pop  rdx
    pop  rcx
    pop  rax
    jmp  .wd_build_child

.wd_skip_pop:
    pop  rdx
    pop  rcx
    pop  rax
    jmp  .wd_next

.wd_build_child:
    ; Append d_name to child_path[r13..]
    push rcx
    push rdx
    lea  rdi, [rsp + 16 + DIRBUF_CAP + r13]
    mov  rsi, rax
.wd_cp_name:
    mov  al, [rsi]
    mov  [rdi], al
    inc  rsi
    inc  rdi
    test al, al
    jnz  .wd_cp_name

    pop  rdx
    lea  rdi, [rsp + 8 + DIRBUF_CAP]
    cmp  edx, DT_DIR
    je   .wd_recurse
    cmp  edx, DT_REG
    je   .wd_reg
    cmp  edx, DT_UNKNOWN
    jne  .wd_after_item
.wd_reg:
    call process_file
    jmp  .wd_after_item
.wd_recurse:
    call walk_dir
.wd_after_item:
    pop  rcx

.wd_next:
    add  r15, rcx
    jmp  .wd_entry

.wd_close:
    mov  eax, SYS_close
    mov  rdi, rbx
    syscall
.wd_done:
    add  rsp, DIRBUF_CAP + 4112
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

; =============================================================================
; Read stdin into anonymous mmap buffer (up to 8 MiB) and search
; =============================================================================
process_stdin:
    push rbx
    push r12
    push r13

    mov  eax, SYS_mmap
    xor  edi, edi
    mov  rsi, STDIN_CAP
    mov  edx, 3                     ; PROT_READ | PROT_WRITE
    mov  r10d, 0x22                 ; MAP_PRIVATE | MAP_ANONYMOUS
    mov  r8, -1
    xor  r9d, r9d
    syscall
    cmp  rax, -4095
    jae  .ps_ret
    mov  r12, rax                   ; buffer
    xor  r13d, r13d                 ; total bytes read

.ps_read:
    mov  rdx, STDIN_CAP
    sub  rdx, r13
    jz   .ps_search
    mov  eax, SYS_read
    xor  edi, edi                   ; stdin = 0
    lea  rsi, [r12 + r13]
    syscall
    test rax, rax
    jle  .ps_search
    add  r13, rax
    jmp  .ps_read

.ps_search:
    mov  rdi, r12
    mov  rsi, r13
    lea  rdx, [str_stdin_lbl]
    call search_buffer

    mov  eax, SYS_munmap
    mov  rdi, r12
    mov  rsi, STDIN_CAP
    syscall
.ps_ret:
    pop  r13
    pop  r12
    pop  rbx
    ret

; =============================================================================
; Entry Point (_start)
; =============================================================================
_start:
    mov  r12, [rsp]                 ; argc
    lea  r13, [rsp + 8]             ; argv

    ; Check if stdout (fd 1) is a TTY for ANSI colors
    mov  eax, SYS_ioctl
    mov  edi, 1
    mov  esi, TCGETS
    lea  rdx, [termios_buf]
    syscall
    test rax, rax
    jnz  .no_tty
    mov  byte [flag_tty_out], 1
.no_tty:

    ; Parse flags (-i, -c, -l)
    mov  rbx, 1                     ; arg index
.parse_flags:
    cmp  rbx, r12
    jae  .usage_err
    mov  rsi, [r13 + rbx*8]
    cmp  byte [rsi], '-'
    jne  .got_pattern
    cmp  byte [rsi + 1], 0
    je   .got_pattern
    inc  rsi
.flag_chars:
    mov  al, [rsi]
    test al, al
    jz   .next_arg
    cmp  al, 'i'
    jne  .chk_c
    mov  byte [flag_icase], 1
    jmp  .next_fc
.chk_c:
    cmp  al, 'c'
    jne  .chk_l
    mov  byte [flag_count], 1
    jmp  .next_fc
.chk_l:
    cmp  al, 'l'
    jne  .usage_err
    mov  byte [flag_files], 1
.next_fc:
    inc  rsi
    jmp  .flag_chars
.next_arg:
    inc  rbx
    jmp  .parse_flags

.got_pattern:
    mov  rsi, [r13 + rbx*8]
    mov  [pat_ptr], rsi
    ; Compute pat_len & populate pat_lo (max 255 bytes)
    xor  ecx, ecx
    lea  rdi, [pat_lo]
.pat_len_loop:
    mov  al, [rsi + rcx]
    test al, al
    jz   .pat_len_done
    cmp  al, 'A'
    jb   .pat_store
    cmp  al, 'Z'
    ja   .pat_store
    or   al, 0x20
.pat_store:
    mov  [rdi + rcx], al
    inc  rcx
    cmp  rcx, 255
    jb   .pat_len_loop
.pat_len_done:
    test rcx, rcx
    jz   .usage_err
    mov  [pat_len], rcx
    inc  rbx                        ; rbx = first path arg

    ; How many path args?
    mov  rax, r12
    sub  rax, rbx
    cmp  rax, 0
    je   .no_paths
    cmp  rax, 1
    ja   .multi_paths
    mov  byte [flag_show_name], 0
    jmp  .path_loop
.multi_paths:
    mov  byte [flag_show_name], 1

.path_loop:
    cmp  rbx, r12
    jae  .exit_ok
    mov  rdi, [r13 + rbx*8]
    call process_file
    inc  rbx
    jmp  .path_loop

.no_paths:
    ; If stdin is a TTY, search current directory "."; else read stdin pipe!
    mov  eax, SYS_ioctl
    xor  edi, edi
    mov  esi, TCGETS
    lea  rdx, [termios_buf]
    syscall
    test rax, rax
    jnz  .do_stdin
    mov  byte [flag_show_name], 1
    lea  rdi, [str_dot]
    call walk_dir
    jmp  .exit_ok

.do_stdin:
    mov  byte [flag_show_name], 0
    call process_stdin

.exit_ok:
    call flush_out
    vzeroupper
    mov  eax, SYS_exit_group
    movzx edi, byte [any_match]
    xor  edi, 1                     ; exit 0 if matched, 1 if no match (GNU grep convention!)
    syscall

.usage_err:
    mov  eax, SYS_write
    mov  edi, 2
    lea  rsi, [str_usage]
    mov  edx, str_usage_len
    syscall
    mov  eax, SYS_exit_group
    mov  edi, 2
    syscall
