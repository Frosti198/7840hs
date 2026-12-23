; asm-oomd: zero-libc x86-64 NASM PSI memory pressure OOM killer daemon
; Opens /proc/pressure/memory (O_RDWR|O_NONBLOCK), registers trigger "some 150000 1000000",
; blocks in poll(POLLPRI) with 0.0 CTX/s when idle.
; On trigger, scans /proc, skips protected comms (niri, noctalia, alacritty, systemd, fish,
; dbus-broker), skips oom_score_adj==-1000, self, PID<=1, and rss==0, picks highest
; (oom_score_adj + rss_mb) victim, logs it, and sends SIGTERM -> 2s -> SIGKILL.
; Usage: asm-oomd [--dry-run] [--once]

BITS 64
default rel

; --- Linux x86-64 syscalls ---
%define SYS_read         0
%define SYS_write        1
%define SYS_close        3
%define SYS_poll         7
%define SYS_rt_sigaction 13
%define SYS_nanosleep    35
%define SYS_getpid       39
%define SYS_kill         62
%define SYS_getdents64   217
%define SYS_exit_group   231
%define SYS_openat       257

; --- Constants ---
%define AT_FDCWD         -100
%define O_RDONLY         0
%define O_RDWR           2
%define O_NONBLOCK       0x800
%define O_DIRECTORY      0x10000
%define O_CLOEXEC        0x80000

%define POLLPRI          2
%define POLLERR          8
%define POLLHUP          0x10

%define SIGINT           2
%define SIGKILL          9
%define SIGTERM          15

%define EINTR            -4
%define STDOUT           1
%define STDERR           2

%define DENT_BUF_CAP     8192
%define READ_BUF_CAP     256
%define PATH_BUF_CAP     64
%define OUT_BUF_CAP      256

section .rodata
str_dry_run:     db "--dry-run", 0
str_once:        db "--once", 0

path_psi:        db "/proc/pressure/memory", 0
psi_trigger:     db "full 800000 2000000", 0
psi_trigger_len  equ $ - psi_trigger

path_proc:       db "/proc", 0
path_proc_pfx:   db "/proc/", 0
suf_comm:        db "/comm", 0
suf_oom_adj:     db "/oom_score_adj", 0
suf_statm:       db "/statm", 0

; Protected comms (NUL-terminated)
prot_niri:       db "niri", 0
prot_noctalia:   db "noctalia", 0
prot_alacritty:  db "alacritty", 0
prot_systemd:    db "systemd", 0
prot_fish:       db "fish", 0
prot_dbus:       db "dbus-broker", 0
prot_agy:        db "agy", 0

prot_table:
    dq prot_niri, prot_noctalia, prot_alacritty, prot_systemd, prot_fish, prot_dbus, prot_agy, 0

msg_started:     db "asm-oomd: watching /proc/pressure/memory (full 800000 2000000)", 10
msg_started_len  equ $ - msg_started
msg_started_dry: db "asm-oomd: [dry-run] watching /proc/pressure/memory", 10
msg_started_dry_len equ $ - msg_started_dry
msg_err_psi:     db "asm-oomd: failed to open/arm /proc/pressure/memory", 10
msg_err_psi_len  equ $ - msg_err_psi
msg_no_victim:   db "asm-oomd: no eligible victim found", 10
msg_no_victim_len equ $ - msg_no_victim
msg_victim:      db "asm-oomd: victim pid=", 0
msg_victim_dry:  db "asm-oomd: [dry-run] victim pid=", 0
msg_comm:        db " comm=", 0
msg_score:       db " score=", 0
msg_adj:         db " (adj=", 0
msg_rss:         db " rss=", 0
msg_mib:         db " MiB)", 10, 0
msg_sigkill:     db "asm-oomd: sent SIGKILL", 10
msg_sigkill_len  equ $ - msg_sigkill

align 8
ts_cooldown:
    dq 2, 0         ; 2 seconds

section .bss
flag_dry_run:    resb 1
flag_once:       resb 1
flag_stop:       resb 1
alignb 8
self_pid:        resq 1
psi_fd:          resq 1
best_pid:        resq 1
best_score:      resq 1
best_adj:        resq 1
best_rss_mb:     resq 1
best_comm:       resb 32
cur_comm:        resb 32
pollfd:          resb 8         ; int fd, short events, short revents
sigact:          resb 32        ; struct kernel_sigaction
dent_buf:        resb DENT_BUF_CAP
read_buf:        resb READ_BUF_CAP
path_buf:        resb PATH_BUF_CAP
out_buf:         resb OUT_BUF_CAP

section .text
global _start

sig_handler:
    mov     byte [flag_stop], 1
    ret

_start:
    ; Store self PID
    mov     eax, SYS_getpid
    syscall
    mov     [self_pid], rax

    ; Parse argv
    mov     rbx, [rsp]
    lea     r12, [rsp + 8]
    cmp     rbx, 2
    jl      .args_done
    mov     r13, 1
.arg_loop:
    cmp     r13, rbx
    jge     .args_done
    mov     rdi, [r12 + r13*8]
    lea     rsi, [str_dry_run]
    call    streq
    test    eax, eax
    jz      .chk_once
    mov     byte [flag_dry_run], 1
    jmp     .next_arg
.chk_once:
    mov     rdi, [r12 + r13*8]
    lea     rsi, [str_once]
    call    streq
    test    eax, eax
    jz      .next_arg
    mov     byte [flag_once], 1
.next_arg:
    inc     r13
    jmp     .arg_loop
.args_done:

    ; If --once, run a single scan immediately and exit
    cmp     byte [flag_once], 0
    je      .daemon_init
    call    scan_and_act
    jmp     .exit_ok

.daemon_init:
    ; Install SIGTERM/SIGINT handlers (no SA_RESTART)
    lea     rax, [sig_handler]
    mov     [sigact + 0], rax
    mov     qword [sigact + 8], 0
    mov     qword [sigact + 16], 0
    mov     qword [sigact + 24], 0

    mov     eax, SYS_rt_sigaction
    mov     edi, SIGTERM
    lea     rsi, [sigact]
    xor     edx, edx
    mov     r10d, 8
    syscall

    mov     eax, SYS_rt_sigaction
    mov     edi, SIGINT
    lea     rsi, [sigact]
    xor     edx, edx
    mov     r10d, 8
    syscall

    ; Open /proc/pressure/memory (O_RDWR | O_NONBLOCK | O_CLOEXEC)
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_psi]
    mov     edx, O_RDWR | O_NONBLOCK | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .psi_fail
    mov     [psi_fd], rax

    ; Arm PSI trigger
    mov     r12, rax
    mov     eax, SYS_write
    mov     rdi, r12
    lea     rsi, [psi_trigger]
    mov     edx, psi_trigger_len
    syscall
    test    rax, rax
    js      .psi_fail

    ; Log startup
    cmp     byte [flag_dry_run], 0
    je      .log_start_real
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_started_dry]
    mov     edx, msg_started_dry_len
    syscall
    jmp     .poll_setup
.log_start_real:
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_started]
    mov     edx, msg_started_len
    syscall

.poll_setup:
    mov     eax, dword [psi_fd]
    mov     dword [pollfd + 0], eax
    mov     word [pollfd + 4], POLLPRI
    mov     word [pollfd + 6], 0

.poll_loop:
    cmp     byte [flag_stop], 0
    jne     .exit_ok

    mov     word [pollfd + 6], 0
    mov     eax, SYS_poll
    lea     rdi, [pollfd]
    mov     esi, 1
    mov     edx, -1             ; block indefinitely -> 0.0 CTX/s idle
    syscall
    cmp     rax, EINTR
    je      .poll_loop
    test    rax, rax
    jle     .poll_loop

    movzx   eax, word [pollfd + 6]
    test    eax, POLLPRI
    jz      .chk_err

    call    scan_and_act

    ; Cooldown 2s after handling a trigger
    mov     eax, SYS_nanosleep
    lea     rdi, [ts_cooldown]
    xor     esi, esi
    syscall
    jmp     .poll_loop

.chk_err:
    test    eax, POLLERR | POLLHUP
    jnz     .exit_ok
    jmp     .poll_loop

.psi_fail:
    mov     eax, SYS_write
    mov     edi, STDERR
    lea     rsi, [msg_err_psi]
    mov     edx, msg_err_psi_len
    syscall
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.exit_ok:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; --- scan_and_act(): scan /proc, pick highest (oom_score_adj + rss_mb) victim ---
scan_and_act:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     qword [best_pid], 0
    mov     rax, -999999
    mov     [best_score], rax
    mov     qword [best_adj], 0
    mov     qword [best_rss_mb], 0
    mov     byte [best_comm], 0

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_proc]
    mov     edx, O_RDONLY | O_DIRECTORY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .sa_done
    mov     r12, rax            ; /proc dirfd

.sa_read_dir:
    mov     eax, SYS_getdents64
    mov     rdi, r12
    lea     rsi, [dent_buf]
    mov     edx, DENT_BUF_CAP
    syscall
    test    rax, rax
    jle     .sa_close
    mov     r13, rax
    xor     r14d, r14d

.sa_dent_loop:
    cmp     r14, r13
    jge     .sa_read_dir
    lea     rbx, [dent_buf + r14]
    movzx   r15d, word [rbx + 16]
    add     r14, r15
    lea     rsi, [rbx + 19]     ; d_name

    ; Parse numeric PID (skip non-digits)
    call    parse_pid
    test    rax, rax
    jle     .sa_dent_loop
    cmp     rax, 1
    jle     .sa_dent_loop
    cmp     rax, [self_pid]
    je      .sa_dent_loop
    mov     r15, rax            ; candidate pid

    ; Read /proc/<pid>/comm
    mov     rdi, r15
    lea     rsi, [suf_comm]
    call    read_proc_file
    test    rax, rax
    jle     .sa_dent_loop

    ; Copy comm (strip trailing \n) to cur_comm
    lea     rsi, [read_buf]
    lea     rdi, [cur_comm]
    mov     ecx, 31
.cp_comm:
    mov     al, [rsi]
    test    al, al
    jz      .cp_comm_done
    cmp     al, 10
    je      .cp_comm_done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    loop    .cp_comm
.cp_comm_done:
    mov     byte [rdi], 0

    ; Skip protected comms
    lea     rdi, [cur_comm]
    call    is_protected_comm
    test    eax, eax
    jnz     .sa_dent_loop

    ; Read /proc/<pid>/oom_score_adj
    mov     rdi, r15
    lea     rsi, [suf_oom_adj]
    call    read_proc_file
    test    rax, rax
    jle     .sa_dent_loop
    lea     rsi, [read_buf]
    call    parse_i64
    cmp     rax, -1000
    jle     .sa_dent_loop       ; explicitly OOM-protected
    push    rax                 ; save adj

    ; Read /proc/<pid>/statm (field 2 = resident pages)
    mov     rdi, r15
    lea     rsi, [suf_statm]
    call    read_proc_file
    test    rax, rax
    jle     .sa_pop_skip
    lea     rsi, [read_buf]
    call    parse_u64           ; field 1: total vm pages
    call    parse_u64           ; field 2: resident pages
    test    rax, rax
    jz      .sa_pop_skip        ; skip kernel threads / 0 RSS
    shr     rax, 8              ; 4 KiB pages -> MiB (/ 256)
    mov     rdx, rax            ; rdx = rss_mb
    pop     rax                 ; rax = adj

    ; score = oom_score_adj + rss_mb
    lea     rcx, [rax + rdx]
    cmp     rcx, [best_score]
    jle     .sa_dent_loop

    ; Update best candidate
    mov     [best_pid], r15
    mov     [best_score], rcx
    mov     [best_adj], rax
    mov     [best_rss_mb], rdx
    lea     rsi, [cur_comm]
    lea     rdi, [best_comm]
    mov     ecx, 32
    rep     movsb
    jmp     .sa_dent_loop

.sa_pop_skip:
    pop     rax
    jmp     .sa_dent_loop

.sa_close:
    mov     eax, SYS_close
    mov     rdi, r12
    syscall

    ; Act on best candidate
    mov     r15, [best_pid]
    test    r15, r15
    jnz     .have_victim
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_no_victim]
    mov     edx, msg_no_victim_len
    syscall
    jmp     .sa_done

.have_victim:
    lea     rdi, [out_buf]
    cmp     byte [flag_dry_run], 0
    je      .v_lbl_real
    lea     rsi, [msg_victim_dry]
    jmp     .v_lbl_cp
.v_lbl_real:
    lea     rsi, [msg_victim]
.v_lbl_cp:
    call    append_cstr
    mov     rax, [best_pid]
    call    append_u64
    lea     rsi, [msg_comm]
    call    append_cstr
    lea     rsi, [best_comm]
    call    append_cstr
    lea     rsi, [msg_score]
    call    append_cstr
    mov     rax, [best_score]
    call    append_i64
    lea     rsi, [msg_adj]
    call    append_cstr
    mov     rax, [best_adj]
    call    append_i64
    lea     rsi, [msg_rss]
    call    append_cstr
    mov     rax, [best_rss_mb]
    call    append_u64
    lea     rsi, [msg_mib]
    call    append_cstr

    lea     rax, [out_buf]
    mov     rdx, rdi
    sub     rdx, rax
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [out_buf]
    syscall

    cmp     byte [flag_dry_run], 0
    jne     .sa_done

    ; SIGTERM
    mov     eax, SYS_kill
    mov     rdi, r15
    mov     esi, SIGTERM
    syscall

    ; Wait 2s
    mov     eax, SYS_nanosleep
    lea     rdi, [ts_cooldown]
    xor     esi, esi
    syscall

    ; Check if still alive, then SIGKILL
    mov     eax, SYS_kill
    mov     rdi, r15
    xor     esi, esi
    syscall
    test    rax, rax
    jnz     .sa_done
    mov     eax, SYS_kill
    mov     rdi, r15
    mov     esi, SIGKILL
    syscall
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_sigkill]
    mov     edx, msg_sigkill_len
    syscall

.sa_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- read_proc_file(rdi=pid, rsi=suffix) -> rax=bytes read into read_buf (NUL-term) ---
read_proc_file:
    push    r12
    push    rsi
    push    rdi
    lea     rdi, [path_buf]
    lea     rsi, [path_proc_pfx]
    call    append_cstr
    pop     rax                 ; pid
    call    append_u64
    pop     rsi                 ; suffix
    call    append_cstr
    mov     byte [rdi], 0

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_buf]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .rpf_fail
    mov     r12, rax

    mov     eax, SYS_read
    mov     rdi, r12
    lea     rsi, [read_buf]
    mov     edx, READ_BUF_CAP - 1
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    pop     rax
    test    rax, rax
    jle     .rpf_fail
    lea     rcx, [read_buf]
    mov     byte [rcx + rax], 0
    pop     r12
    ret
.rpf_fail:
    mov     rax, -1
    pop     r12
    ret

; --- is_protected_comm(rdi=comm) -> eax=1 if protected, else 0 ---
is_protected_comm:
    push    rbx
    push    r12
    mov     r12, rdi
    lea     rbx, [prot_table]
.ipc_loop:
    mov     rsi, [rbx]
    test    rsi, rsi
    jz      .ipc_no
    mov     rdi, r12
    call    streq
    test    eax, eax
    jnz     .ipc_yes
    add     rbx, 8
    jmp     .ipc_loop
.ipc_yes:
    mov     eax, 1
    pop     r12
    pop     rbx
    ret
.ipc_no:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; --- parse_pid(rsi=str) -> rax=pid or -1 if non-numeric ---
parse_pid:
    xor     eax, eax
    movzx   ecx, byte [rsi]
    test    cl, cl
    jz      .pp_bad
.pp_loop:
    movzx   ecx, byte [rsi]
    test    cl, cl
    jz      .pp_ok
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pp_bad
    imul    rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .pp_loop
.pp_ok:
    ret
.pp_bad:
    mov     rax, -1
    ret

; --- parse_u64(rsi=str) -> rax=val, rsi updated ---
parse_u64:
    xor     eax, eax
.pu_ws:
    movzx   ecx, byte [rsi]
    cmp     cl, ' '
    je      .pu_skip
    cmp     cl, 9
    je      .pu_skip
    jmp     .pu_d
.pu_skip:
    inc     rsi
    jmp     .pu_ws
.pu_d:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .pu_done
    imul    rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .pu_d
.pu_done:
    ret

; --- parse_i64(rsi=str) -> rax=val ---
parse_i64:
    xor     r8d, r8d
.pi_ws:
    movzx   ecx, byte [rsi]
    cmp     cl, ' '
    je      .pi_skip
    cmp     cl, 9
    je      .pi_skip
    jmp     .pi_sign
.pi_skip:
    inc     rsi
    jmp     .pi_ws
.pi_sign:
    cmp     byte [rsi], '-'
    jne     .pi_pos
    mov     r8d, 1
    inc     rsi
.pi_pos:
    call    parse_u64
    test    r8d, r8d
    jz      .pi_done
    neg     rax
.pi_done:
    ret

; --- append_i64(rdi=dst, rax=val) -> rdi updated ---
append_i64:
    test    rax, rax
    jns     append_u64
    mov     byte [rdi], '-'
    inc     rdi
    neg     rax
    jmp     append_u64

; --- append_u64(rdi=dst, rax=val) -> rdi updated ---
append_u64:
    push    rbx
    mov     rcx, 10
    sub     rsp, 32
    lea     rbx, [rsp + 32]
    test    rax, rax
    jnz     .au_loop
    mov     byte [rdi], '0'
    inc     rdi
    jmp     .au_done
.au_loop:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .au_loop
    lea     rcx, [rsp + 32]
.au_copy:
    cmp     rbx, rcx
    jge     .au_done
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    jmp     .au_copy
.au_done:
    add     rsp, 32
    pop     rbx
    ret

; --- append_cstr(rdi=dst, rsi=src) -> rdi updated ---
append_cstr:
.ac_loop:
    mov     al, [rsi]
    test    al, al
    jz      .ac_done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .ac_loop
.ac_done:
    ret

; --- streq(rdi=a, rsi=b) -> eax=1 if equal ---
streq:
.se_loop:
    mov     al, [rdi]
    mov     cl, [rsi]
    cmp     al, cl
    jne     .se_no
    test    al, al
    jz      .se_yes
    inc     rdi
    inc     rsi
    jmp     .se_loop
.se_yes:
    mov     eax, 1
    ret
.se_no:
    xor     eax, eax
    ret
