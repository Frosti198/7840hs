; asm-nice: zero-libc x86-64 NASM process priority & I/O class daemon
; Uses a compact binary FNV-1a hash table compiled from /etc/ananicy.d/ by compile_rules.py.
; Daemon mode listens on NETLINK_CONNECTOR (CN_PROC / PROC_EVENT_EXEC) with 0 idle wakeups
; and <256 KiB RSS, applying setpriority() + ioprio_set() on matching comm.
; Usage: asm-nice [--rules PATH] [--dry-run] [--once]

BITS 64
default rel

; --- Linux x86-64 syscalls ---
%define SYS_read         0
%define SYS_write        1
%define SYS_close        3
%define SYS_fstat        5
%define SYS_mmap         9
%define SYS_munmap       11
%define SYS_rt_sigaction 13
%define SYS_getpid       39
%define SYS_socket       41
%define SYS_sendto       44
%define SYS_recvfrom     45
%define SYS_bind         49
%define SYS_setpriority  141
%define SYS_getdents64   217
%define SYS_exit_group   231
%define SYS_ioprio_set   251
%define SYS_openat       257

; --- Constants ---
%define AT_FDCWD         -100
%define O_RDONLY         0
%define O_DIRECTORY      0x10000
%define O_CLOEXEC        0x80000

%define PROT_READ        1
%define MAP_PRIVATE      2

%define AF_NETLINK       16
%define SOCK_DGRAM       2
%define SOCK_CLOEXEC     0x80000
%define NETLINK_CONNECTOR 11

%define NLMSG_DONE       3
%define CN_IDX_PROC      1
%define CN_VAL_PROC      1
%define PROC_CN_MCAST_LISTEN 1
%define PROC_EVENT_EXEC  2

%define PRIO_PROCESS     0
%define IOPRIO_WHO_PROCESS 1
%define IOPRIO_CLASS_SHIFT 13

%define SIGINT           2
%define SIGTERM          15
%define EINTR            -4

%define STDOUT           1
%define STDERR           2

; Binary hash table format ("ANIC")
%define TABLE_MAGIC      0x43494E41     ; "ANIC" LE
%define TABLE_VER        1
%define HDR_SIZE         16
%define ENTRY_SIZE       32
%define NICE_UNSET       127

; Entry offsets
%define ENT_HASH         0              ; qword
%define ENT_COMM         8              ; 16 bytes
%define ENT_NICE         24             ; sbyte
%define ENT_IOCLASS      25             ; ubyte
%define ENT_IONICE       26             ; ubyte
%define ENT_CLEN         27             ; ubyte

; stat.st_size offset on Linux x86-64
%define STAT_ST_SIZE     48

%define FNV_OFFSET       0xCBF29CE484222325
%define FNV_PRIME        0x100000001B3

%define DENT_BUF_CAP     8192
%define NL_BUF_CAP       4096
%define PATH_BUF_CAP     256
%define OUT_BUF_CAP      256

section .rodata
str_rules_flag:  db "--rules", 0
str_dry_run:     db "--dry-run", 0
str_once:        db "--once", 0
env_home:        db "HOME=", 0

path_etc_rules:  db "/etc/asm-nice.bin", 0
path_home_suf:   db "/.config/asm-nice.bin", 0

path_proc:       db "/proc", 0
path_proc_pfx:   db "/proc/", 0
suf_comm:        db "/comm", 0

msg_err_rules:   db "asm-nice: failed to load rules table (/etc/asm-nice.bin or ~/.config/asm-nice.bin)", 10
msg_err_rules_len equ $ - msg_err_rules
msg_err_nl:      db "asm-nice: failed to bind/subscribe NETLINK_CONNECTOR (need root/CAP_NET_ADMIN)", 10
msg_err_nl_len   equ $ - msg_err_nl
msg_started:     db "asm-nice: listening on NETLINK_CONNECTOR (CN_PROC/EXEC)", 10
msg_started_len  equ $ - msg_started
msg_started_dry: db "asm-nice: [dry-run] listening on NETLINK_CONNECTOR", 10
msg_started_dry_len equ $ - msg_started_dry

msg_match:       db "asm-nice: pid=", 0
msg_match_dry:   db "asm-nice: [dry-run] pid=", 0
msg_comm:        db " comm=", 0
msg_nice:        db " nice=", 0
msg_io:          db " io=", 0
msg_colon:       db ":", 0
msg_nl:          db 10, 0
msg_summary:     db "asm-nice: once scan matched=", 0
msg_summary_end: db " procs", 10, 0

section .bss
flag_dry_run:    resb 1
flag_once:       resb 1
flag_stop:       resb 1
alignb 8
custom_rules:    resq 1
envp_ptr:        resq 1
table_base:      resq 1
table_size:      resq 1
table_entries:   resq 1
table_mask:      resq 1
nl_fd:           resq 1
match_count:     resq 1

sockaddr_nl:     resb 12        ; sa_family(2), pad(2), nl_pid(4), nl_groups(4)
nl_tx_buf:       resb 40        ; nlmsghdr(16) + cn_msg(20) + op(4)
nl_rx_buf:       resb NL_BUF_CAP
stat_buf:        resb 144
sigact:          resb 32
comm_buf:        resb 32
path_buf:        resb PATH_BUF_CAP
dent_buf:        resb DENT_BUF_CAP
out_buf:         resb OUT_BUF_CAP

section .text
global _start

sig_handler:
    mov     byte [flag_stop], 1
    ret

_start:
    mov     rbx, [rsp]              ; argc
    lea     r12, [rsp + 8]          ; argv
    lea     rax, [r12 + rbx*8 + 8]  ; envp
    mov     [envp_ptr], rax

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
    jz      .chk_rules
    mov     byte [flag_once], 1
    jmp     .next_arg
.chk_rules:
    mov     rdi, [r12 + r13*8]
    lea     rsi, [str_rules_flag]
    call    streq
    test    eax, eax
    jz      .next_arg
    inc     r13
    cmp     r13, rbx
    jge     .args_done
    mov     rax, [r12 + r13*8]
    mov     [custom_rules], rax
.next_arg:
    inc     r13
    jmp     .arg_loop
.args_done:

    ; Load binary rule table
    call    load_rules_table
    test    eax, eax
    jnz     .rules_ok
    mov     eax, SYS_write
    mov     edi, STDERR
    lea     rsi, [msg_err_rules]
    mov     edx, msg_err_rules_len
    syscall
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.rules_ok:
    cmp     byte [flag_once], 0
    je      .daemon_start
    call    scan_proc_once
    jmp     .exit_ok

.daemon_start:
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

    ; Open NETLINK_CONNECTOR socket
    mov     eax, SYS_socket
    mov     edi, AF_NETLINK
    mov     esi, SOCK_DGRAM | SOCK_CLOEXEC
    mov     edx, NETLINK_CONNECTOR
    syscall
    test    rax, rax
    js      .nl_fail
    mov     [nl_fd], rax

    ; bind(fd, {AF_NETLINK, 0, getpid(), CN_IDX_PROC}, 12)
    mov     eax, SYS_getpid
    syscall
    mov     r12d, eax

    mov     word [sockaddr_nl + 0], AF_NETLINK
    mov     word [sockaddr_nl + 2], 0
    mov     dword [sockaddr_nl + 4], r12d
    mov     dword [sockaddr_nl + 8], CN_IDX_PROC

    mov     eax, SYS_bind
    mov     rdi, [nl_fd]
    lea     rsi, [sockaddr_nl]
    mov     edx, 12
    syscall
    test    rax, rax
    js      .nl_fail

    ; Send PROC_CN_MCAST_LISTEN subscription message
    ; Zero nl_tx_buf
    lea     rdi, [nl_tx_buf]
    xor     eax, eax
    mov     ecx, 40
    rep     stosb

    mov     dword [nl_tx_buf + 0], 40           ; nlmsg_len
    mov     word  [nl_tx_buf + 4], NLMSG_DONE   ; nlmsg_type
    mov     dword [nl_tx_buf + 12], r12d        ; nlmsg_pid
    mov     dword [nl_tx_buf + 16], CN_IDX_PROC ; cn_msg.id.idx
    mov     dword [nl_tx_buf + 20], CN_VAL_PROC ; cn_msg.id.val
    mov     word  [nl_tx_buf + 32], 4           ; cn_msg.len
    mov     dword [nl_tx_buf + 36], PROC_CN_MCAST_LISTEN

    ; Reuse sockaddr_nl with nl_pid=0, nl_groups=0 for kernel target
    mov     dword [sockaddr_nl + 4], 0
    mov     dword [sockaddr_nl + 8], 0

    mov     eax, SYS_sendto
    mov     rdi, [nl_fd]
    lea     rsi, [nl_tx_buf]
    mov     edx, 40
    xor     r10d, r10d
    lea     r8, [sockaddr_nl]
    mov     r9d, 12
    syscall
    test    rax, rax
    js      .nl_fail

    ; Print startup line
    cmp     byte [flag_dry_run], 0
    je      .log_start_real
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_started_dry]
    mov     edx, msg_started_dry_len
    syscall
    jmp     .recv_loop
.log_start_real:
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [msg_started]
    mov     edx, msg_started_len
    syscall

.recv_loop:
    cmp     byte [flag_stop], 0
    jne     .exit_ok

    mov     eax, SYS_recvfrom
    mov     rdi, [nl_fd]
    lea     rsi, [nl_rx_buf]
    mov     edx, NL_BUF_CAP
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    syscall
    cmp     rax, EINTR
    je      .recv_loop
    cmp     rax, 60             ; minimum size for PROC_EVENT_EXEC
    jl      .recv_loop

    ; Verify nlmsg_type == NLMSG_DONE, cn_msg.id == PROC, event.what == PROC_EVENT_EXEC
    cmp     word [nl_rx_buf + 4], NLMSG_DONE
    jne     .recv_loop
    cmp     dword [nl_rx_buf + 16], CN_IDX_PROC
    jne     .recv_loop
    cmp     dword [nl_rx_buf + 20], CN_VAL_PROC
    jne     .recv_loop
    cmp     dword [nl_rx_buf + 36], PROC_EVENT_EXEC
    jne     .recv_loop

    mov     edi, dword [nl_rx_buf + 56] ; process_tgid
    test    edi, edi
    jle     .recv_loop
    call    handle_pid
    jmp     .recv_loop

.nl_fail:
    mov     eax, SYS_write
    mov     edi, STDERR
    lea     rsi, [msg_err_nl]
    mov     edx, msg_err_nl_len
    syscall
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.exit_ok:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; --- load_rules_table() -> eax=1 on success, 0 on fail ---
load_rules_table:
    mov     rdi, [custom_rules]
    test    rdi, rdi
    jz      .try_etc
    call    try_map_rules
    ret

.try_etc:
    lea     rdi, [path_etc_rules]
    call    try_map_rules
    test    eax, eax
    jnz     .lrt_ok

    ; Fallback: $HOME/.config/asm-nice.bin
    call    find_home_env
    test    rax, rax
    jz      .lrt_fail
    mov     rsi, rax
    lea     rdi, [path_buf]
    call    append_cstr
    lea     rsi, [path_home_suf]
    call    append_cstr
    mov     byte [rdi], 0
    lea     rdi, [path_buf]
    call    try_map_rules
    ret

.lrt_ok:
    mov     eax, 1
    ret
.lrt_fail:
    xor     eax, eax
    ret

; --- try_map_rules(rdi=path) -> eax=1 on success ---
try_map_rules:
    push    r12
    push    r13
    mov     eax, SYS_openat
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .tmr_fail
    mov     r12, rax

    mov     eax, SYS_fstat
    mov     rdi, r12
    lea     rsi, [stat_buf]
    syscall
    test    rax, rax
    js      .tmr_close_fail

    mov     r13, [stat_buf + STAT_ST_SIZE]
    cmp     r13, HDR_SIZE + ENTRY_SIZE
    jl      .tmr_close_fail

    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r13
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r12
    xor     r9d, r9d
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
    pop     rax
    test    rax, rax
    js      .tmr_fail

    ; Validate header
    cmp     dword [rax + 0], TABLE_MAGIC
    jne     .tmr_unmap_fail
    cmp     dword [rax + 4], TABLE_VER
    jne     .tmr_unmap_fail

    mov     ecx, dword [rax + 8]    ; mask
    mov     [table_base], rax
    mov     [table_size], r13
    mov     [table_mask], rcx
    add     rax, HDR_SIZE
    mov     [table_entries], rax
    mov     eax, 1
    jmp     .tmr_done

.tmr_unmap_fail:
    mov     rdi, rax
    mov     rsi, r13
    mov     eax, SYS_munmap
    syscall
    jmp     .tmr_fail

.tmr_close_fail:
    mov     eax, SYS_close
    mov     rdi, r12
    syscall
.tmr_fail:
    xor     eax, eax
.tmr_done:
    pop     r13
    pop     r12
    ret

; --- scan_proc_once() ---
scan_proc_once:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     qword [match_count], 0
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_proc]
    mov     edx, O_RDONLY | O_DIRECTORY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .spo_done
    mov     r12, rax

.spo_read:
    mov     eax, SYS_getdents64
    mov     rdi, r12
    lea     rsi, [dent_buf]
    mov     edx, DENT_BUF_CAP
    syscall
    test    rax, rax
    jle     .spo_close
    mov     r13, rax
    xor     r14d, r14d

.spo_loop:
    cmp     r14, r13
    jge     .spo_read
    lea     rbx, [dent_buf + r14]
    movzx   r15d, word [rbx + 16]
    add     r14, r15
    lea     rsi, [rbx + 19]
    call    parse_pid
    test    rax, rax
    jle     .spo_loop
    mov     edi, eax
    call    handle_pid
    jmp     .spo_loop

.spo_close:
    mov     eax, SYS_close
    mov     rdi, r12
    syscall

    lea     rdi, [out_buf]
    lea     rsi, [msg_summary]
    call    append_cstr
    mov     rax, [match_count]
    call    append_u64
    lea     rsi, [msg_summary_end]
    call    append_cstr
    lea     rax, [out_buf]
    mov     rdx, rdi
    sub     rdx, rax
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [out_buf]
    syscall

.spo_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- handle_pid(edi=pid) ---
handle_pid:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi               ; pid

    ; Build /proc/<pid>/comm
    lea     rdi, [path_buf]
    lea     rsi, [path_proc_pfx]
    call    append_cstr
    mov     eax, r12d
    call    append_u64
    lea     rsi, [suf_comm]
    call    append_cstr
    mov     byte [rdi], 0

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_buf]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .hp_done
    mov     r13, rax

    mov     eax, SYS_read
    mov     rdi, r13
    lea     rsi, [comm_buf]
    mov     edx, 31
    syscall
    push    rax
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
    pop     rax
    test    rax, rax
    jle     .hp_done

    ; Strip trailing newline, compute comm_len
    lea     rsi, [comm_buf]
    xor     ecx, ecx
.hp_trim:
    cmp     rcx, rax
    jge     .hp_trim_done
    mov     dl, [rsi + rcx]
    cmp     dl, 10
    je      .hp_trim_done
    test    dl, dl
    jz      .hp_trim_done
    inc     ecx
    cmp     ecx, 15
    jl      .hp_trim
.hp_trim_done:
    test    ecx, ecx
    jz      .hp_done
    mov     byte [rsi + rcx], 0
    mov     r13d, ecx               ; r13d = comm_len

    ; Lookup in hash table
    lea     rdi, [comm_buf]
    mov     esi, r13d
    call    lookup_rule
    test    rax, rax
    jz      .hp_done
    mov     rbx, rax                ; entry ptr

    inc     qword [match_count]

    ; Log match (always in --dry-run, and in --once)
    cmp     byte [flag_dry_run], 0
    jne     .hp_log
    cmp     byte [flag_once], 0
    je      .hp_apply
.hp_log:
    lea     rdi, [out_buf]
    cmp     byte [flag_dry_run], 0
    je      .hp_lbl_real
    lea     rsi, [msg_match_dry]
    jmp     .hp_lbl_cp
.hp_lbl_real:
    lea     rsi, [msg_match]
.hp_lbl_cp:
    call    append_cstr
    mov     eax, r12d
    call    append_u64
    lea     rsi, [msg_comm]
    call    append_cstr
    lea     rsi, [comm_buf]
    call    append_cstr
    movsx   rax, byte [rbx + ENT_NICE]
    cmp     eax, NICE_UNSET
    je      .hp_log_io
    push    rax
    lea     rsi, [msg_nice]
    call    append_cstr
    pop     rax
    call    append_i64
.hp_log_io:
    movzx   eax, byte [rbx + ENT_IOCLASS]
    test    eax, eax
    jz      .hp_log_end
    push    rax
    lea     rsi, [msg_io]
    call    append_cstr
    pop     rax
    call    append_u64
    lea     rsi, [msg_colon]
    call    append_cstr
    movzx   eax, byte [rbx + ENT_IONICE]
    call    append_u64
.hp_log_end:
    lea     rsi, [msg_nl]
    call    append_cstr
    lea     rax, [out_buf]
    mov     rdx, rdi
    sub     rdx, rax
    mov     eax, SYS_write
    mov     edi, STDOUT
    lea     rsi, [out_buf]
    syscall

    cmp     byte [flag_dry_run], 0
    jne     .hp_done

.hp_apply:
    ; setpriority(PRIO_PROCESS, pid, nice)
    movsx   edx, byte [rbx + ENT_NICE]
    cmp     edx, NICE_UNSET
    je      .hp_try_io
    mov     eax, SYS_setpriority
    mov     edi, PRIO_PROCESS
    mov     esi, r12d
    syscall

.hp_try_io:
    ; ioprio_set(IOPRIO_WHO_PROCESS, pid, (ioclass << 13) | ionice)
    movzx   edx, byte [rbx + ENT_IOCLASS]
    test    edx, edx
    jz      .hp_done
    shl     edx, IOPRIO_CLASS_SHIFT
    movzx   eax, byte [rbx + ENT_IONICE]
    or      edx, eax
    mov     eax, SYS_ioprio_set
    mov     edi, IOPRIO_WHO_PROCESS
    mov     esi, r12d
    syscall

.hp_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- lookup_rule(rdi=comm, esi=comm_len) -> rax=entry_ptr or 0 ---
lookup_rule:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13d, esi

    ; Compute FNV-1a 64-bit hash
    mov     rax, FNV_OFFSET
    mov     rcx, r13
    mov     rsi, r12
    mov     r8, FNV_PRIME
.fnv_loop:
    movzx   edx, byte [rsi]
    xor     rax, rdx
    imul    rax, r8
    inc     rsi
    dec     rcx
    jnz     .fnv_loop
    test    rax, rax
    jnz     .fnv_nz
    mov     eax, 1
.fnv_nz:
    mov     r14, rax                ; hash
    mov     r9, [table_mask]
    mov     r10, [table_entries]
    mov     rbx, r14
    and     rbx, r9                 ; idx = hash & mask
    xor     r11d, r11d              ; probe counter

.probe_loop:
    cmp     r11, r9
    ja      .lr_miss
    mov     rax, rbx
    shl     rax, 5                  ; * 32 (ENTRY_SIZE)
    add     rax, r10
    mov     rdx, [rax + ENT_HASH]
    test    rdx, rdx
    jz      .lr_miss                ; empty slot
    cmp     rdx, r14
    jne     .probe_next
    movzx   ecx, byte [rax + ENT_CLEN]
    cmp     ecx, r13d
    jne     .probe_next
    ; Compare comm bytes
    lea     rsi, [rax + ENT_COMM]
    mov     rdi, r12
    repe    cmpsb
    je      .lr_hit
.probe_next:
    inc     rbx
    and     rbx, r9
    inc     r11
    jmp     .probe_loop

.lr_hit:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.lr_miss:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; --- find_home_env() -> rax=ptr to value after "HOME=" or 0 ---
find_home_env:
    mov     r8, [envp_ptr]
.fhe_loop:
    mov     rax, [r8]
    test    rax, rax
    jz      .fhe_none
    cmp     dword [rax], "HOME"
    jne     .fhe_next
    cmp     byte [rax + 4], '='
    jne     .fhe_next
    add     rax, 5
    ret
.fhe_next:
    add     r8, 8
    jmp     .fhe_loop
.fhe_none:
    xor     eax, eax
    ret

; --- parse_pid(rsi=str) -> rax=pid or -1 ---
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
