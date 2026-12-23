; =============================================================================
; asm-head — Zero-libc x86-64 + AVX-512BW NASM replacement for head
; Features: -n N / -nN / -N (default 10), AVX-512BW vpcmpeqb + kmovq + popcnt
;           newline counting at 64 B/iter, files and stdin pipes, multi-file headers.
; =============================================================================

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_exit_group  231
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define EINTR           -4

%define BUF_CAP         65536
%define MAX_FILES       256

section .rodata
err_prefix:     db "asm-head: "
err_prefix_len  equ $ - err_prefix
err_open:       db ": cannot open file", 10
err_open_len    equ $ - err_open
err_num:        db "asm-head: invalid number of lines", 10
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

; parse_uint(rdi = str) -> rax = val, edx = 0 ok / 1 err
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
    ; rdi = name, esi = need_leading_nl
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

; head_fd(edi = fd, rsi = limit_lines)
align 16
head_fd:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov  r12d, edi              ; fd
    mov  r13, rsi               ; remaining lines
    test r13, r13
    jz   .hf_done

    mov  eax, 10
    vpbroadcastb zmm1, eax

.hf_read:
    mov  eax, SYS_read
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  edx, BUF_CAP
    syscall
    cmp  rax, EINTR
    je   .hf_read
    test rax, rax
    jle  .hf_done
    mov  r14, rax               ; bytes read
    xor  r15, r15               ; offset

.hf_vloop:
    mov  rcx, r14
    sub  rcx, r15
    cmp  rcx, 64
    jb   .hf_tail

    vpcmpeqb k1, zmm1, [in_buf + r15]
    kmovq rdx, k1
    popcnt rcx, rdx
    cmp  rcx, r13
    jae  .hf_found_vec
    sub  r13, rcx
    add  r15, 64
    jmp  .hf_vloop

.hf_found_vec:
    ; r13-th newline (1-indexed) is in bitmask rdx
    mov  rcx, r13
    dec  rcx
    jz   .hf_pick_bit
.hf_strip:
    blsr rdx, rdx
    dec  rcx
    jnz  .hf_strip
.hf_pick_bit:
    tzcnt rdx, rdx
    lea  rdx, [r15 + rdx + 1]
    mov  edi, 1
    lea  rsi, [in_buf]
    call write_all
    jmp  .hf_done

.hf_tail:
    cmp  r15, r14
    jae  .hf_write_full
    cmp  byte [in_buf + r15], 10
    jne  .hf_tail_next
    dec  r13
    jz   .hf_found_tail
.hf_tail_next:
    inc  r15
    jmp  .hf_tail

.hf_found_tail:
    lea  rdx, [r15 + 1]
    mov  edi, 1
    lea  rsi, [in_buf]
    call write_all
    jmp  .hf_done

.hf_write_full:
    mov  edi, 1
    lea  rsi, [in_buf]
    mov  rdx, r14
    call write_all
    test rax, rax
    js   .hf_done
    jmp  .hf_read

.hf_done:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret

_start:
    mov  qword [n_lines], 10
    mov  qword [n_files], 0
    mov  byte [exit_code], 0

    mov  r14, [rsp]             ; argc
    lea  r15, [rsp + 8]         ; argv
    mov  ebx, 1
    xor  r13d, r13d             ; end_of_opts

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
    jz   .add_file              ; "-"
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
    ; Check -N shorthand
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
    xor  edi, edi
    mov  rsi, [n_lines]
    call head_fd
    jmp  .exit

.run_files:
    xor  ebx, ebx               ; index
    xor  r13d, r13d             ; printed_any header
.fl_loop:
    cmp  rbx, r12
    jge  .exit
    mov  rdi, [file_ptrs + rbx * 8]
    cmp  byte [rdi], '-'
    jne  .open_reg
    cmp  byte [rdi + 1], 0
    jne  .open_reg
    ; stdin
    cmp  r12, 1
    jbe  .stdin_go
    push rdi
    lea  rdi, [stdin_name]
    mov  esi, r13d
    call print_header
    mov  r13d, 1
    pop  rdi
.stdin_go:
    xor  edi, edi
    mov  rsi, [n_lines]
    call head_fd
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
    mov  r14d, eax              ; fd
    cmp  r12, 1
    jbe  .reg_go
    mov  esi, r13d
    call print_header
    mov  r13d, 1
.reg_go:
    mov  edi, r14d
    mov  rsi, [n_lines]
    call head_fd
    mov  eax, SYS_close
    mov  edi, r14d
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
