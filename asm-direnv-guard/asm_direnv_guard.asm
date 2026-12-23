; asm-direnv-guard: Zero-libc x86-64 NASM guard for direnv fish hook
; Exits 0 if DIRENV_DIR is set (non-empty) OR any ancestor dir from getcwd()
; up to / contains .envrc (raw SYS_access). Otherwise exits 1.

BITS 64
DEFAULT REL

%define SYS_access      21
%define SYS_getcwd      79
%define SYS_exit_group  231
%define F_OK            0
%define PATH_BUF_CAP    4096

section .rodata
env_key:        db "DIRENV_DIR="
env_key_len     equ $ - env_key
envrc_suffix:   db "/.envrc", 0
envrc_len       equ $ - envrc_suffix

section .bss
alignb 64
path_buf:       resb PATH_BUF_CAP + 16

section .text
global _start

_start:
    ; Stack layout: [rsp] = argc, [rsp+8] = argv[0], ..., NULL, envp[0], ...
    mov  rcx, [rsp]             ; argc
    lea  rbx, [rsp + rcx*8 + 16]; envp = &argv[argc + 1]

.env_loop:
    mov  rsi, [rbx]
    test rsi, rsi
    jz   .check_cwd             ; end of envp, DIRENV_DIR not found
    add  rbx, 8

    lea  rdi, [env_key]
    mov  ecx, env_key_len
    repe cmpsb
    jne  .env_loop
    cmp  byte [rsi], 0          ; ignore empty DIRENV_DIR=""
    je   .env_loop
    jmp  .exit_ok

.check_cwd:
    lea  rdi, [path_buf]
    mov  esi, PATH_BUF_CAP
    mov  eax, SYS_getcwd
    syscall
    cmp  rax, 2                 ; need at least "/\0"
    jl   .exit_miss
    lea  r12, [rax - 1]         ; r12 = len (without trailing NUL)
    lea  r13, [path_buf]
    cmp  byte [r13], '/'
    jne  .exit_miss

.walk_loop:
    ; Append "/.envrc\0" (or ".envrc\0" if current path ends with '/')
    lea  rdi, [r13 + r12]
    lea  rsi, [envrc_suffix]
    mov  ecx, envrc_len
    cmp  byte [rdi - 1], '/'
    jne  .append
    inc  rsi
    dec  ecx
.append:
    rep  movsb

    ; SYS_access(path_buf, F_OK)
    mov  rdi, r13
    xor  esi, esi
    mov  eax, SYS_access
    syscall
    test rax, rax
    jz   .exit_ok

    ; Stop if we just checked "/.envrc"
    cmp  r12, 1
    jbe  .exit_miss

    ; Strip trailing '/' if any, then strip last path component
.strip_slash:
    dec  r12
    cmp  r12, 1
    jbe  .walk_loop
    cmp  byte [r13 + r12], '/'
    je   .strip_slash

.find_prev_slash:
    dec  r12
    cmp  byte [r13 + r12], '/'
    jne  .find_prev_slash
    test r12, r12
    jnz  .walk_loop
    mov  r12d, 1                ; keep root "/"
    jmp  .walk_loop

.exit_ok:
    xor  edi, edi
    mov  eax, SYS_exit_group
    syscall

.exit_miss:
    mov  edi, 1
    mov  eax, SYS_exit_group
    syscall
