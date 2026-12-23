; =============================================================================
; asm-tail — Zero-libc x86-64 + AVX-512BW NASM replacement for tail
; Features: -n N / -nN / -N (default 10), reverse pread64 + AVX-512BW newline
;           scan from EOF on seekable files, 1 MiB ring-buffer fallback for pipes.
; =============================================================================

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_fstat       5
%define SYS_pread64     17
%define SYS_exit_group  231
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define EINTR           -4
%define S_IFMT          0xF000
%define S_IFREG         0x8000

%define BUF_CAP         65536
%define RING_CAP        1048576     ; 1 MiB ring buffer for non-seekable pipes
%define MAX_FILES       256

section .rodata
err_prefix:     db "asm-tail: "
err_prefix_len  equ $ - err_prefix
err_open:       db ": cannot open file", 10
err_open_len    equ $ - err_open
err_num:        db "asm-tail: invalid number of lines", 10
err_num_len     equ $ - err_num
hdr_pre:        db "==> "
hdr_pre_len     equ $ - hdr_pre
hdr_post:       db " <==", 10
hdr_post_len    equ $ - hdr_post
hdr_nl:         db 10
stdin_name:     db "standard input", 0

section .bss
alignb 64
in_buf:         resb BUF_CAP + 64
alignb 64
ring_buf:       resb RING_CAP + 64
alignb 64
stat_buf:       resb 144
file_ptrs:      resq MAX_FILES
n_lines:        resq 1
n_files:        resq 1
exit_code:      resb 1

section .text
global _start

align 16
write_all:
    push rbx
    push r12
    mov  r12, rsi
    mov  rbx, rdx
.wa_l:
    test rbx, rbx
    jz   .wa_ok
    mov  eax, SYS_write
    mov  rsi, r12
    mov  rdx, rbx
    syscall
    cmp  rax, EINTR
    je   .wa_l
    test rax, rax
    jle  .wa_err
    add  r12, rax
    sub  rbx, rax
    jmp  .wa_l
.wa_ok:
    xor  eax, eax
    pop  r12
    pop  rbx
    ret
.wa_err:
    mov  rax, -1
    pop  r12
    pop  rbx
    ret

align 16
cstrlen:
    xor  rax, rax
.cs_l:
    cmp  byte [rdi + rax], 0
    je   .cs_d
    inc  rax
    jmp  .cs_l
.cs_d:
    ret

align 16
parse_uint:
    xor  rax, rax
    mov  dl, [rdi]
    test dl, dl
    jz   .pu_err
    mov  rcx, 10
.pu_l:
    movzx edx, byte [rdi]
    test dl, dl
    jz   .pu_ok
    sub  dl, '0'
    cmp  dl, 9
    ja   .pu_err
    imul rax, rcx
    add  rax, rdx
    inc  rdi
    jmp  .pu_l
.pu_ok:
    xor  edx, edx
    ret
.pu_err:
    mov  edx, 1
    ret

align 16
print_header:
    push rdi
    test esi, esi
    jz   .ph_pre
    mov  edi, 1
    lea  rsi, [hdr_nl]
    mov  edx, 1
    call write_all
.ph_pre:
    mov  edi, 1
    lea  rsi, [hdr_pre]
    mov  edx, hdr_pre_len
    call write_all
    pop  rdi
    push rdi
    call cstrlen
    mov  rdx, rax
    pop  rsi
    mov  edi, 1
    call write_all
    mov  edi, 1
    lea  rsi, [hdr_post]
    mov  edx, hdr_post_len
    jmp  write_all

align 16
print_err_open:
    push rdi
    mov  edi, 2
    lea  rsi, [err_prefix]
    mov  edx, err_prefix_len
    call write_all
    pop  rdi
    push rdi
    call cstrlen
    mov  rdx, rax
    pop  rsi
    mov  edi, 2
    call write_all
    mov  edi, 2
    lea  rsi, [err_open]
    mov  edx, err_open_len
    call write_all
    mov  byte [exit_code], 1
    ret

; scan_rev_avx512(rsi = buf, rdx = len, r8 = need_newlines)
; Scans backwards over [rsi, rsi+rdx) counting '\n' using AVX-512BW.
; Returns:
;   rax = 1 if found: rcx = index within buf of the start byte (right after the N-th '\n' from end)
;   rax = 0 if not found: r8 = updated remaining newlines needed
align 16
scan_rev_avx512:
    mov  r9d, 10
    vpbroadcastb zmm1, r9d
    mov  r10, rdx               ; end cursor (exclusive)

.sr_vloop:
    cmp  r10, 64
    jb   .sr_tail
    sub  r10, 64
    vpcmpeqb k1, zmm1, [rsi + r10]
    kmovq rdx, k1
    popcnt rcx, rdx
    cmp  rcx, r8
    jae  .sr_found_vec
    sub  r8, rcx
    jmp  .sr_vloop

.sr_found_vec:
    ; We want the r8-th set bit from the MSB (bit 63 down to 0)
    mov  rcx, r8
.sr_msb_loop:
    lzcnt rax, rdx              ; leading zeros (0..63)
    mov  r11, 63
    sub  r11, rax               ; bit index of highest set bit
    dec  rcx
    jz   .sr_found_pos
    btr  rdx, r11
    jmp  .sr_msb_loop
.sr_found_pos:
    lea  rcx, [r10 + r11 + 1]
    mov  eax, 1
    ret

.sr_tail:
    test r10, r10
    jz   .sr_not_found
    dec  r10
    cmp  byte [rsi + r10], 10
    jne  .sr_tail
    dec  r8
    jnz  .sr_tail
    lea  rcx, [r10 + 1]
    mov  eax, 1
    ret

.sr_not_found:
    xor  eax, eax
    ret

; tail_seekable(r12d = fd, r13 = file_size, r14 = n_lines)
align 16
tail_seekable:
    push rbx
    push r15

    test r13, r13
    jz   .ts_done
    test r14, r14
    jz   .ts_done

    ; Check if last byte is '\n'; if so, ignore it (don't count trailing newline as empty line)
    lea  r10, [r13 - 1]
    mov  eax, SYS_pread64
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  edx, 1
    syscall
    mov  r8, r14                ; remaining newlines to skip past
    mov  r15, r13               ; current scan end offset in file
    cmp  rax, 1
    jne  .ts_scan_loop
    cmp  byte [in_buf], 10
    jne  .ts_scan_loop
    dec  r15                    ; exclude trailing '\n' from scan

.ts_scan_loop:
    test r15, r15
    jz   .ts_stream_from_zero

    mov  rbx, r15
    cmp  rbx, BUF_CAP
    jbe  .ts_read_chunk
    mov  rbx, BUF_CAP
.ts_read_chunk:
    sub  r15, rbx               ; chunk start offset in file
    mov  eax, SYS_pread64
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  rdx, rbx
    mov  r10, r15
    syscall
    cmp  rax, EINTR
    je   .ts_retry_chunk
    test rax, rax
    jle  .ts_stream_from_zero

    lea  rsi, [in_buf]
    mov  rdx, rax
    ; r8 preserved across calls
    call scan_rev_avx512
    test eax, eax
    jnz  .ts_found
    jmp  .ts_scan_loop

.ts_retry_chunk:
    add  r15, rbx
    jmp  .ts_scan_loop

.ts_found:
    lea  r15, [r15 + rcx]       ; start offset in file
    jmp  .ts_stream

.ts_stream_from_zero:
    xor  r15, r15

.ts_stream:
    cmp  r15, r13
    jae  .ts_done
    mov  rdx, r13
    sub  rdx, r15
    cmp  rdx, BUF_CAP
    jbe  .ts_pread_out
    mov  rdx, BUF_CAP
.ts_pread_out:
    mov  eax, SYS_pread64
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  r10, r15
    syscall
    cmp  rax, EINTR
    je   .ts_stream
    test rax, rax
    jle  .ts_done
    add  r15, rax
    mov  edi, 1
    lea  rsi, [in_buf]
    mov  rdx, rax
    call write_all
    test rax, rax
    js   .ts_done
    jmp  .ts_stream

.ts_done:
    pop  r15
    pop  rbx
    ret

; tail_pipe(r12d = fd, r14 = n_lines)
; Reads into RING_CAP circular buffer, then scans backward with AVX-512BW.
align 16
tail_pipe:
    push rbx
    push r13
    push r15

    test r14, r14
    jz   .tp_done

    xor  r13, r13               ; write cursor in ring_buf (0..RING_CAP-1)
    xor  r15d, r15d             ; wrapped flag (0 or 1)

.tp_read:
    mov  rdx, RING_CAP
    sub  rdx, r13
    cmp  rdx, BUF_CAP
    jbe  .tp_do_read
    mov  rdx, BUF_CAP
.tp_do_read:
    mov  eax, SYS_read
    mov  edi, r12d
    lea  rsi, [ring_buf + r13]
    syscall
    cmp  rax, EINTR
    je   .tp_read
    test rax, rax
    jle  .tp_eof
    add  r13, rax
    cmp  r13, RING_CAP
    jb   .tp_read
    xor  r13, r13
    mov  r15d, 1
    jmp  .tp_read

.tp_eof:
    ; If never wrapped: data is [0, r13)
    test r15d, r15d
    jnz  .tp_wrapped

    test r13, r13
    jz   .tp_done
    mov  rdx, r13
    cmp  byte [ring_buf + rdx - 1], 10
    jne  .tp_nw_scan
    dec  rdx
.tp_nw_scan:
    test rdx, rdx
    jz   .tp_nw_out_zero
    lea  rsi, [ring_buf]
    mov  r8, r14
    call scan_rev_avx512
    test eax, eax
    jnz  .tp_nw_out
.tp_nw_out_zero:
    xor  ecx, ecx
.tp_nw_out:
    mov  edi, 1
    lea  rsi, [ring_buf + rcx]
    mov  rdx, r13
    sub  rdx, rcx
    call write_all
    jmp  .tp_done

.tp_wrapped:
    ; Tail segment (newer): [0, r13), head segment (older): [r13, RING_CAP)
    mov  r8, r14
    ; Check last byte (at r13-1 if r13>0, else RING_CAP-1)
    test r13, r13
    jz   .tp_w_last_end
    mov  rdx, r13
    cmp  byte [ring_buf + rdx - 1], 10
    jne  .tp_w_scan_new
    dec  rdx
    jmp  .tp_w_scan_new
.tp_w_last_end:
    xor  edx, edx

.tp_w_scan_new:
    test rdx, rdx
    jz   .tp_w_scan_old
    lea  rsi, [ring_buf]
    call scan_rev_avx512
    test eax, eax
    jnz  .tp_w_out_new
.tp_w_scan_old:
    lea  rsi, [ring_buf + r13]
    mov  rdx, RING_CAP
    sub  rdx, r13
    test r13, r13
    jnz  .tp_w_old_go
    cmp  byte [ring_buf + RING_CAP - 1], 10
    jne  .tp_w_old_go
    dec  rdx
.tp_w_old_go:
    call scan_rev_avx512
    test eax, eax
    jnz  .tp_w_out_old
    ; Not enough newlines in entire 1 MiB ring buffer: emit all
    xor  ecx, ecx
.tp_w_out_old:
    ; emit [r13 + rcx, RING_CAP), then [0, r13)
    lea  rsi, [ring_buf + r13]
    add  rsi, rcx
    mov  rdx, RING_CAP
    sub  rdx, r13
    sub  rdx, rcx
    mov  edi, 1
    call write_all
    test r13, r13
    jz   .tp_done
    mov  edi, 1
    lea  rsi, [ring_buf]
    mov  rdx, r13
    call write_all
    jmp  .tp_done

.tp_w_out_new:
    mov  edi, 1
    lea  rsi, [ring_buf + rcx]
    mov  rdx, r13
    sub  rdx, rcx
    call write_all

.tp_done:
    pop  r15
    pop  r13
    pop  rbx
    ret

; tail_fd(r12d = fd, r14 = n_lines)
align 16
tail_fd:
    mov  eax, SYS_fstat
    mov  edi, r12d
    lea  rsi, [stat_buf]
    syscall
    test rax, rax
    js   .tf_pipe
    mov  eax, [stat_buf + 24]
    and  eax, S_IFMT
    cmp  eax, S_IFREG
    jne  .tf_pipe
    mov  r13, [stat_buf + 48]   ; st_size
    jmp  tail_seekable
.tf_pipe:
    jmp  tail_pipe

_start:
    mov  qword [n_lines], 10
    mov  qword [n_files], 0
    mov  byte [exit_code], 0

    mov  r14, [rsp]
    lea  r15, [rsp + 8]
    mov  ebx, 1
    xor  r13d, r13d

.arg_loop:
    cmp  rbx, r14
    jge  .args_done
    mov  rdi, [r15 + rbx * 8]
    test r13d, r13d
    jnz  .add_file
    cmp  byte [rdi], '-'
    jne  .add_file
    mov  al, [rdi + 1]
    test al, al
    jz   .add_file
    cmp  al, '-'
    jne  .check_n
    cmp  byte [rdi + 2], 0
    jne  .bad_num
    mov  r13d, 1
    inc  rbx
    jmp  .arg_loop

.check_n:
    cmp  al, 'n'
    je   .opt_n
    cmp  al, '0'
    jb   .add_file
    cmp  al, '9'
    ja   .add_file
    lea  rdi, [rdi + 1]
    call parse_uint
    test edx, edx
    jnz  .bad_num
    mov  [n_lines], rax
    inc  rbx
    jmp  .arg_loop

.opt_n:
    cmp  byte [rdi + 2], 0
    jne  .opt_n_inline
    inc  rbx
    cmp  rbx, r14
    jge  .bad_num
    mov  rdi, [r15 + rbx * 8]
    call parse_uint
    test edx, edx
    jnz  .bad_num
    mov  [n_lines], rax
    inc  rbx
    jmp  .arg_loop

.opt_n_inline:
    lea  rdi, [rdi + 2]
    call parse_uint
    test edx, edx
    jnz  .bad_num
    mov  [n_lines], rax
    inc  rbx
    jmp  .arg_loop

.add_file:
    mov  rax, [n_files]
    cmp  rax, MAX_FILES
    jge  .skip_file
    mov  [file_ptrs + rax * 8], rdi
    inc  qword [n_files]
.skip_file:
    inc  rbx
    jmp  .arg_loop

.bad_num:
    mov  edi, 2
    lea  rsi, [err_num]
    mov  edx, err_num_len
    call write_all
    mov  edi, 1
    mov  eax, SYS_exit_group
    syscall

.args_done:
    mov  r12, [n_files]
    test r12, r12
    jnz  .run_files
    xor  r12d, r12d
    mov  r14, [n_lines]
    call tail_fd
    jmp  .exit

.run_files:
    xor  ebx, ebx
    xor  r13d, r13d             ; header printed
    mov  r15, r12               ; total files
.fl_loop:
    cmp  rbx, r15
    jge  .exit
    mov  rdi, [file_ptrs + rbx * 8]
    cmp  byte [rdi], '-'
    jne  .open_reg
    cmp  byte [rdi + 1], 0
    jne  .open_reg
    cmp  r15, 1
    jbe  .stdin_go
    lea  rdi, [stdin_name]
    mov  esi, r13d
    call print_header
    mov  r13d, 1
.stdin_go:
    xor  r12d, r12d
    mov  r14, [n_lines]
    push r13
    push r15
    call tail_fd
    pop  r15
    pop  r13
    inc  rbx
    jmp  .fl_loop

.open_reg:
    push rdi
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, [rsp]
    xor  edx, edx
    xor  r10d, r10d
    syscall
    pop  rdi
    test rax, rax
    js   .open_err
    mov  r12d, eax
    cmp  r15, 1
    jbe  .reg_go
    mov  esi, r13d
    call print_header
    mov  r13d, 1
.reg_go:
    mov  r14, [n_lines]
    push r13
    push r15
    call tail_fd
    pop  r15
    pop  r13
    mov  eax, SYS_close
    mov  edi, r12d
    syscall
    inc  rbx
    jmp  .fl_loop

.open_err:
    call print_err_open
    inc  rbx
    jmp  .fl_loop

.exit:
    movzx edi, byte [exit_code]
    mov  eax, SYS_exit_group
    syscall
