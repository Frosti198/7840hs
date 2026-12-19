; Pure x86-64 NASM static ELF64 Wayland clipboard daemon & Win+V picker (zero libc, zero external .so)
; Protocol: zwlr_data_control_manager_v1 (v1/v2) over $XDG_RUNTIME_DIR/$WAYLAND_DISPLAY
; UI:       spawns /usr/bin/fuzzel --dmenu --index --minimal-lines -p "Clip> "
; Usage:    asm-clip daemon | pick | list | clear | prune | copy <id> | delete <id>

BITS 64
default rel

; --- Linux x86-64 syscall numbers ---
%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_poll        7
%define SYS_mmap        9
%define SYS_munmap      11
%define SYS_rt_sigaction 13
%define SYS_access      21
%define SYS_dup2        33
%define SYS_socket      41
%define SYS_connect     42
%define SYS_sendmsg     46
%define SYS_recvmsg     47
%define SYS_bind        49
%define SYS_listen      50
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_getuid      102
%define SYS_clock_gettime 228
%define SYS_exit_group  231
%define SYS_openat      257
%define SYS_mkdirat     258
%define SYS_unlinkat    263
%define SYS_renameat    264
%define SYS_accept4     288
%define SYS_pipe2       293

; --- Constants ---
%define AF_UNIX         1
%define SOCK_STREAM     1
%define SOCK_NONBLOCK   0x800
%define SOCK_CLOEXEC    0x80000
%define O_CLOEXEC       0x80000
%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY        1
%define O_CREAT         0x40
%define O_TRUNC         0x200

%define PROT_RW         3
%define MAP_PRIV_ANON   0x22

%define POLLIN          1
%define POLLHUP         0x10

%define SOL_SOCKET      1
%define SCM_RIGHTS      1
%define MSG_CMSG_CLOEXEC 0x40000000
%define MSG_NOSIGNAL    0x4000

%define SIGINT          2
%define SIGPIPE         13
%define SIGTERM         15
%define SIG_IGN         1

%define EINTR           -4
%define EAGAIN          -11
%define EPIPE           -32
%define EEXIST          -17

; --- Clipboard store layout ---
%define INDEX_MAGIC     0x504C4341          ; "ACLP" little-endian
%define INDEX_VER       2
%define INDEX_VER_V1    1
%define MAX_ITEMS       500
%define SLOT_SIZE       128
%define HEADER_SIZE     16
%define INDEX_MAX_BYTES (HEADER_SIZE + MAX_ITEMS * SLOT_SIZE)
%define MAX_BLOB_SIZE   (4 * 1024 * 1024)   ; 4 MiB hard cap per clipboard entry
%define DEFAULT_TTL_SEC 604800              ; 7 days = 7 * 86400 s

; Slot field offsets (128 bytes total)
%define SL_ID           0                   ; qword
%define SL_HASH         8                   ; qword
%define SL_SIZE         16                  ; dword
%define SL_KIND         20                  ; word (1=TEXT, 2=PNG)
%define SL_PREV_LEN     22                  ; word
%define SL_TS           24                  ; qword unix timestamp (sec)
%define SL_PREV         32                  ; 96 bytes (max 88 preview + NUL)

%define KIND_TEXT       1
%define KIND_PNG        2

; --- Offer MIME flags ---
%define FL_OWN          1
%define FL_UTF8         2
%define FL_UTF8_STR     4
%define FL_PLAIN        8
%define FL_PNG          16

%define WL_RX_CAP       65536
%define WL_TX_CAP       4096
%define IO_CHUNK_CAP    65536
%define MENU_BUF_CAP    131072
%define PATH_CAP        512
%define FD_Q_CAP        64
%define KNOWN_SRC_CAP   16

section .rodata
str_usage:
    db "Usage: asm-clip <daemon|pick|list|clear|prune|copy ID|delete ID>", 10
str_usage_len equ $ - str_usage

str_err_wl:      db "asm-clip: cannot connect to Wayland display", 10
str_err_wl_len equ $ - str_err_wl
str_err_proto:   db "asm-clip: compositor lacks zwlr_data_control_manager_v1 or wl_seat", 10
str_err_proto_len equ $ - str_err_proto
str_err_ipc:     db "asm-clip: daemon not running (cannot connect to asm-clip.sock)", 10
str_err_ipc_len equ $ - str_err_ipc

str_cmd_daemon:  db "daemon", 0
str_cmd_pick:    db "pick", 0
str_cmd_list:    db "list", 0
str_cmd_clear:   db "clear", 0
str_cmd_prune:   db "prune", 0
str_cmd_copy:    db "copy", 0
str_cmd_set:     db "set", 0
str_cmd_delete:  db "delete", 0

str_env_dir:     db "ASM_CLIP_DIR=", 0
str_env_sock:    db "ASM_CLIP_SOCK=", 0
str_env_fuzzel:  db "ASM_CLIP_FUZZEL=", 0
str_env_ttl:     db "ASM_CLIP_TTL_SEC=", 0
str_env_home:    db "HOME=", 0
str_env_xdg:     db "XDG_RUNTIME_DIR=", 0
str_env_wl:      db "WAYLAND_DISPLAY=", 0

str_def_wl:      db "wayland-0", 0
str_def_tmp:     db "/tmp", 0
str_run_user:    db "/run/user/", 0
str_rel_hist:    db "/ClipboardHistory", 0
str_def_hist:    db "/tmp/ClipboardHistory", 0
str_sub_blobs:   db "/blobs", 0
str_sub_idx:     db "/index.bin", 0
str_sub_idx_tmp: db "/index.bin.tmp", 0
str_sock_name:   db "/asm-clip.sock", 0
str_ext_txt:     db ".txt", 0
str_ext_png:     db ".png", 0

str_fuzzel_def:  db "/home/erolox/.local/bin/asm-menu", 0
str_arg_dmenu:   db "--dmenu", 0
str_arg_index:   db "--index", 0
str_arg_minl:    db "--minimal-lines", 0
str_arg_p:       db "-p", 0
str_arg_prompt:  db "Clip> ", 0
str_arg_ph:      db "--placeholder=История буфера пуста", 0
str_arg_sel_pref: db "--select-index=", 0

str_wl_seat:     db "wl_seat", 0
str_wl_dcm:      db "zwlr_data_control_manager_v1", 0

str_mime_own:    db "application/x-asm-clip-self", 0
str_mime_utf8:   db "text/plain;charset=utf-8", 0
str_mime_u8str:  db "UTF8_STRING", 0
str_mime_plain:  db "text/plain", 0
str_mime_png:    db "image/png", 0

str_icon_tag:    db 0, "icon", 0x1f
str_png_pref:    db "[PNG ", 0
str_unit_b:      db " B]", 0
str_unit_kb:     db " KB]", 0
str_empty_prev:  db "[пусто]"
str_empty_prev_len equ $ - str_empty_prev
str_clear_menu:  db "[ Очистить историю ]", 10
str_clear_menu_len equ $ - str_clear_menu

str_ok:          db "OK", 10, 0
str_pong:        db "PONG", 10, 0
str_err_resp:    db "ERR", 10, 0
str_ipc_set:     db "SET ", 0
str_ipc_del:     db "DEL ", 0
str_ipc_clear:   db "CLEAR", 10, 0
str_ipc_prune:   db "PRUNE", 10, 0
str_ipc_ping:    db "PING", 0

section .bss
saved_argc:      resq 1
saved_argv:      resq 1
saved_envp:      resq 1

state_dir:       resb PATH_CAP
blobs_dir:       resb PATH_CAP
index_path:      resb PATH_CAP
index_tmp_path:  resb PATH_CAP
ipc_sock_path:   resb PATH_CAP
wl_sock_path:    resb PATH_CAP
fuzzel_path:     resb PATH_CAP
tmp_path_a:      resb PATH_CAP
tmp_path_b:      resb PATH_CAP

sockaddr_buf:    resb 128
pipe_in_fds:     resd 2
pipe_out_fds:    resd 2
recv_pipe_fds:   resd 2
wait_status:     resd 1

wl_fd:           resd 1
ipc_listen_fd:   resd 1
next_wl_id:      resd 1
wl_seat_id:      resd 1
wl_dcm_id:       resd 1
wl_dev_id:       resd 1
wl_sync_done:    resd 1
wl_init_sync_id: resd 1
wl_init_sync_done: resd 1
seen_init_sel:   resd 1
ttl_seconds:     resq 1
pending_offer_id: resd 1
pending_flags:   resd 1
last_sel_idx:    resd 1
str_sel_arg_buf: resb 32
active_src_id:   resd 1
active_blob_id:  resq 1
active_kind:     resd 1

known_sources:   resd KNOWN_SRC_CAP
wl_fd_q:         resd FD_Q_CAP
wl_fd_q_head:    resd 1
wl_fd_q_tail:    resd 1

alignb 64
wl_rx_len:       resq 1
alignb 64
wl_rx_buf:       resb WL_RX_CAP
alignb 64
wl_tx_buf:       resb WL_TX_CAP
alignb 64
wl_cmsg_buf:     resb 256
ipc_rx_buf:      resb 128

alignb 64
index_buf:       resb INDEX_MAX_BYTES
alignb 64
slot_hashes:     resq MAX_ITEMS + 8          ; SoA shadow array for 8-wide AVX-512F dedup
alignb 64
io_chunk_buf:    resb IO_CHUNK_CAP
alignb 64
menu_buf:        resb MENU_BUF_CAP
num_scratch:     resb 32

section .text
global _start

_start:
    mov     r12, rsp
    mov     rax, [r12]
    mov     [saved_argc], rax
    lea     rbx, [r12 + 8]
    mov     [saved_argv], rbx
    lea     rcx, [r12 + 16 + rax*8]
    test    rax, rax
    jnz     .have_envp
    lea     rcx, [r12 + 16]
.have_envp:
    mov     [saved_envp], rcx

    ; Ignore SIGPIPE so closed client/pipe fds never kill daemon/picker
    call    ignore_sigpipe
    call    init_paths

    mov     rax, [saved_argc]
    cmp     rax, 2
    jl      .show_usage

    mov     rbx, [saved_argv]
    mov     rdi, [rbx + 8]                  ; argv[1]

    lea     rsi, [rel str_cmd_daemon]
    call    streq
    test    eax, eax
    jnz     cmd_daemon

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_pick]
    call    streq
    test    eax, eax
    jnz     cmd_pick

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_list]
    call    streq
    test    eax, eax
    jnz     cmd_list

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_clear]
    call    streq
    test    eax, eax
    jnz     cmd_clear

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_prune]
    call    streq
    test    eax, eax
    jnz     cmd_prune

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_copy]
    call    streq
    test    eax, eax
    jnz     cmd_copy_or_set

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_set]
    call    streq
    test    eax, eax
    jnz     cmd_copy_or_set

    mov     rdi, [rbx + 8]
    lea     rsi, [rel str_cmd_delete]
    call    streq
    test    eax, eax
    jnz     cmd_delete

.show_usage:
    mov     edi, 2
    lea     rsi, [rel str_usage]
    mov     edx, str_usage_len
    call    write_all
    mov     edi, 2
    jmp     exit_now

; ============================================================================
; Signal helpers
; ============================================================================
ignore_sigpipe:
    sub     rsp, 32
    mov     qword [rsp], SIG_IGN            ; sa_handler
    mov     qword [rsp + 8], 0              ; sa_flags
    mov     qword [rsp + 16], 0             ; sa_restorer
    mov     qword [rsp + 24], 0             ; sa_mask
    mov     eax, SYS_rt_sigaction
    mov     edi, SIGPIPE
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8
    syscall
    add     rsp, 32
    ret

on_term_sig:
    ; Cleanly unlink IPC socket on SIGINT / SIGTERM
    lea     rsi, [rel ipc_sock_path]
    mov     edi, AT_FDCWD
    xor     edx, edx
    mov     eax, SYS_unlinkat
    syscall
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

install_term_handlers:
    sub     rsp, 32
    lea     rax, [rel on_term_sig]
    mov     [rsp], rax
    mov     qword [rsp + 8], 0x04000000     ; SA_RESTORER (unused since handler exits)
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    mov     eax, SYS_rt_sigaction
    mov     edi, SIGINT
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8
    syscall
    mov     eax, SYS_rt_sigaction
    mov     edi, SIGTERM
    mov     rsi, rsp
    xor     edx, edx
    mov     r10d, 8
    syscall
    add     rsp, 32
    ret

exit_now:
    mov     eax, SYS_exit_group
    syscall

; ============================================================================
; Basic string / mem / I/O helpers
; ============================================================================
strlen:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     rax
    jmp     .lp
.done:
    ret

streq:
    xor     ecx, ecx
.lp:
    mov     al, [rdi + rcx]
    mov     dl, [rsi + rcx]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rcx
    jmp     .lp
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

starts_with:
    ; rdi = str, rsi = prefix -> eax = 1/0
    xor     ecx, ecx
.lp:
    mov     dl, [rsi + rcx]
    test    dl, dl
    jz      .yes
    cmp     [rdi + rcx], dl
    jne     .no
    inc     rcx
    jmp     .lp
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; AVX-512 2x ILP memcpy (128 bytes/iter) with fast 64B / 8B / 1B tails (no rep movsb startup stall)
align 16
memcpy_n:
    ; rdi = dst, rsi = src, rdx = n
    cmp     rdx, 128
    jb      .chk64
align 16
.lp128:
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 zmm1, [rsi + 64]
    vmovdqu64 [rdi], zmm0
    vmovdqu64 [rdi + 64], zmm1
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    cmp     rdx, 128
    jae     .lp128
.chk64:
    cmp     rdx, 64
    jb      .chk8
    vmovdqu64 zmm0, [rsi]
    vmovdqu64 [rdi], zmm0
    add     rsi, 64
    add     rdi, 64
    sub     rdx, 64
.chk8:
    cmp     rdx, 8
    jb      .tail1
align 16
.lp8:
    mov     rax, [rsi]
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    sub     rdx, 8
    cmp     rdx, 8
    jae     .lp8
.tail1:
    test    rdx, rdx
    jz      .done
.lp1:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     rdx
    jnz     .lp1
.done:
    ret

strcpy_lim:
    ; rdi = dst, rsi = src, rdx = cap (>0) -> rax = bytes copied excl NUL
    xor     eax, eax
    dec     rdx
    jle     .nul
.lp:
    cmp     rax, rdx
    jge     .nul
    mov     cl, [rsi + rax]
    test    cl, cl
    jz      .nul
    mov     [rdi + rax], cl
    inc     rax
    jmp     .lp
.nul:
    mov     byte [rdi + rax], 0
    ret

strcat_lim:
    ; rdi = dst, rsi = src, rdx = total cap -> rax = new total len
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    strlen
    mov     rcx, rax
    mov     rdx, r13
    sub     rdx, rcx
    cmp     rdx, 1
    jle     .ret_len
    lea     rdi, [rbx + rcx]
    mov     rsi, r12
    push    rcx
    call    strcpy_lim
    pop     rcx
    add     rax, rcx
    jmp     .out
.ret_len:
    mov     rax, rcx
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

getenv_val:
    ; rdi = "KEY=" prefix -> rax = value ptr or 0
    push    rbx
    push    r12
    mov     r12, rdi
    call    strlen
    mov     r8, rax
    mov     rbx, [saved_envp]
.lp:
    mov     rsi, [rbx]
    test    rsi, rsi
    jz      .not_found
    xor     ecx, ecx
.cmp:
    cmp     rcx, r8
    je      .matched
    mov     al, [rsi + rcx]
    cmp     al, [r12 + rcx]
    jne     .next
    inc     rcx
    jmp     .cmp
.matched:
    lea     rax, [rsi + r8]
    pop     r12
    pop     rbx
    ret
.next:
    add     rbx, 8
    jmp     .lp
.not_found:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; Divisionless u64 -> decimal using Granlund-Montgomery magic multiply (/10)
align 16
u64_to_dec:
    ; rdi = value, rsi = dst buffer -> rax = len (NUL-terminated)
    push    rbx
    mov     rax, rdi
    lea     rcx, [rel num_scratch + 31]
    mov     byte [rcx], 0
    mov     r8, rcx
    mov     rbx, 0xCCCCCCCCCCCCCCCD
    test    rax, rax
    jnz     .div_lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .copy
align 16
.div_lp:
    mov     r9, rax
    mul     rbx                             ; rdx:rax = n * magic
    shr     rdx, 3                          ; rdx = q = n / 10
    lea     r10, [rdx + rdx * 4]            ; q * 5
    add     r10, r10                        ; q * 10
    sub     r9, r10                         ; r = n - q * 10
    add     r9b, '0'
    dec     rcx
    mov     [rcx], r9b
    mov     rax, rdx
    test    rax, rax
    jnz     .div_lp
.copy:
    mov     rdx, r8
    sub     rdx, rcx                        ; len
    push    rdx
    mov     rdi, rsi
    mov     rsi, rcx
    inc     rdx                             ; incl NUL
    call    memcpy_n
    pop     rax
    pop     rbx
    ret

dec_to_u64:
    ; rdi = str -> rax = val, edx = 1 if >=1 digit parsed else 0
    xor     eax, eax
    xor     edx, edx
.lp:
    movzx   ecx, byte [rdi]
    sub     cl, '0'
    cmp     cl, 9
    ja      .done
    imul    rax, rax, 10
    movzx   ecx, cl
    add     rax, rcx
    mov     edx, 1
    inc     rdi
    jmp     .lp
.done:
    ret

write_all:
    ; edi = fd, rsi = buf, rdx = len -> rax = 0 or negative errno
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.lp:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_write
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, EINTR
    je      .lp
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.ok:
    xor     eax, eax
    jmp     .out
.err:
    test    rax, rax
    jnz     .out
    mov     rax, -5
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; 4-way ILP hardware CRC32Q (SSE4.2, 32 bytes/iter) + splitmix64 64-bit avalanche
align 16
fnv1a_64:
    ; rdi = buf, rsi = len -> rax = 64-bit hash
    mov     r8, 0x9e3779b97f4a7c15
    mov     r9, 0xbf58476d1ce4e5b9
    mov     r10, 0x94d049bb133111eb
    mov     r11, rsi
    xor     ecx, ecx
    lea     rdx, [rsi - 32]
    cmp     rsi, 32
    jb      .tail8
align 16
.lp32:
    crc32   r8,  qword [rdi + rcx]
    crc32   r9,  qword [rdi + rcx + 8]
    crc32   r10, qword [rdi + rcx + 16]
    crc32   r11, qword [rdi + rcx + 24]
    add     rcx, 32
    cmp     rcx, rdx
    jbe     .lp32
.tail8:
    lea     rdx, [rsi - 8]
    cmp     rcx, rdx
    jg      .tail1
align 16
.lp8:
    crc32   r8,  qword [rdi + rcx]
    add     rcx, 8
    cmp     rcx, rdx
    jle     .lp8
.tail1:
    cmp     rcx, rsi
    jge     .mix
.lp1:
    crc32   r8d, byte [rdi + rcx]
    inc     rcx
    cmp     rcx, rsi
    jl      .lp1
.mix:
    ; Combine 4 independent 32-bit CRC lanes + length into full 64-bit splitmix64 hash
    rol     r9, 17
    rol     r10, 31
    rol     r11, 47
    mov     rax, r8
    xor     rax, r9
    xor     rax, r10
    xor     rax, r11
    xor     rax, rsi
    mov     rdx, rax
    shr     rdx, 30
    xor     rax, rdx
    mov     rcx, 0xbf58476d1ce4e5b9
    imul    rax, rcx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     rcx, 0x94d049bb133111eb
    imul    rax, rcx
    mov     rdx, rax
    shr     rdx, 31
    xor     rax, rdx
    ret

; ============================================================================
; Path initialization
; ============================================================================
init_paths:
    push    rbx

    ; 1. state_dir: ASM_CLIP_DIR -> HOME/ClipboardHistory -> /tmp/ClipboardHistory
    lea     rdi, [rel str_env_dir]
    call    getenv_val
    test    rax, rax
    jz      .try_home_hist
    cmp     byte [rax], 0
    je      .try_home_hist
    lea     rdi, [rel state_dir]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .have_state_dir

.try_home_hist:
    lea     rdi, [rel str_env_home]
    call    getenv_val
    test    rax, rax
    jz      .fallback_state
    cmp     byte [rax], 0
    je      .fallback_state
    lea     rdi, [rel state_dir]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    lea     rdi, [rel state_dir]
    lea     rsi, [rel str_rel_hist]
    mov     edx, PATH_CAP
    call    strcat_lim
    jmp     .have_state_dir

.fallback_state:
    lea     rdi, [rel state_dir]
    lea     rsi, [rel str_def_hist]
    mov     edx, PATH_CAP
    call    strcpy_lim

.have_state_dir:
    ; Derived paths inside state_dir
    lea     rdi, [rel blobs_dir]
    lea     rsi, [rel state_dir]
    mov     edx, PATH_CAP
    call    strcpy_lim
    lea     rdi, [rel blobs_dir]
    lea     rsi, [rel str_sub_blobs]
    mov     edx, PATH_CAP
    call    strcat_lim

    lea     rdi, [rel index_path]
    lea     rsi, [rel state_dir]
    mov     edx, PATH_CAP
    call    strcpy_lim
    lea     rdi, [rel index_path]
    lea     rsi, [rel str_sub_idx]
    mov     edx, PATH_CAP
    call    strcat_lim

    lea     rdi, [rel index_tmp_path]
    lea     rsi, [rel state_dir]
    mov     edx, PATH_CAP
    call    strcpy_lim
    lea     rdi, [rel index_tmp_path]
    lea     rsi, [rel str_sub_idx_tmp]
    mov     edx, PATH_CAP
    call    strcat_lim

    ; 2. ipc_sock_path: ASM_CLIP_SOCK -> XDG_RUNTIME_DIR/asm-clip.sock -> /tmp/asm-clip.sock
    lea     rdi, [rel str_env_sock]
    call    getenv_val
    test    rax, rax
    jz      .try_runtime_ipc
    cmp     byte [rax], 0
    je      .try_runtime_ipc
    lea     rdi, [rel ipc_sock_path]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .have_ipc_sock

.try_runtime_ipc:
    lea     rdi, [rel str_env_xdg]
    call    getenv_val
    test    rax, rax
    jz      .fallback_ipc
    cmp     byte [rax], 0
    je      .fallback_ipc
    lea     rdi, [rel ipc_sock_path]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .append_sock_name
.fallback_ipc:
    lea     rdi, [rel ipc_sock_path]
    lea     rsi, [rel str_def_tmp]
    mov     edx, PATH_CAP
    call    strcpy_lim
.append_sock_name:
    lea     rdi, [rel ipc_sock_path]
    lea     rsi, [rel str_sock_name]
    mov     edx, PATH_CAP
    call    strcat_lim

.have_ipc_sock:
    ; 3. wl_sock_path: WAYLAND_DISPLAY (abs or under XDG_RUNTIME_DIR / /run/user/<uid>)
    lea     rdi, [rel str_env_wl]
    call    getenv_val
    test    rax, rax
    jz      .def_wl_name
    cmp     byte [rax], 0
    jne     .got_wl_name
.def_wl_name:
    lea     rax, [rel str_def_wl]
.got_wl_name:
    mov     rbx, rax
    cmp     byte [rbx], '/'
    jne     .wl_relative
    lea     rdi, [rel wl_sock_path]
    mov     rsi, rbx
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .have_wl_sock

.wl_relative:
    lea     rdi, [rel str_env_xdg]
    call    getenv_val
    test    rax, rax
    jz      .wl_run_user
    cmp     byte [rax], 0
    je      .wl_run_user
    lea     rdi, [rel wl_sock_path]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .wl_add_slash

.wl_run_user:
    lea     rdi, [rel wl_sock_path]
    lea     rsi, [rel str_run_user]
    mov     edx, PATH_CAP
    call    strcpy_lim
    mov     eax, SYS_getuid
    syscall
    mov     rdi, rax
    lea     rsi, [rel tmp_path_a]
    call    u64_to_dec
    lea     rdi, [rel wl_sock_path]
    lea     rsi, [rel tmp_path_a]
    mov     edx, PATH_CAP
    call    strcat_lim

.wl_add_slash:
    ; Append "/" + WAYLAND_DISPLAY
    lea     rdi, [rel wl_sock_path]
    call    strlen
    cmp     rax, PATH_CAP - 2
    jge     .have_wl_sock
    lea     rdi, [rel wl_sock_path]
    mov     byte [rdi + rax], '/'
    mov     byte [rdi + rax + 1], 0
    mov     rsi, rbx
    mov     edx, PATH_CAP
    call    strcat_lim

.have_wl_sock:
    ; 4. fuzzel_path
    lea     rdi, [rel str_env_fuzzel]
    call    getenv_val
    test    rax, rax
    jz      .def_fuzzel
    cmp     byte [rax], 0
    je      .def_fuzzel
    lea     rdi, [rel fuzzel_path]
    mov     rsi, rax
    mov     edx, PATH_CAP
    call    strcpy_lim
    jmp     .init_ttl
.def_fuzzel:
    lea     rdi, [rel fuzzel_path]
    lea     rsi, [rel str_fuzzel_def]
    mov     edx, PATH_CAP
    call    strcpy_lim
.init_ttl:
    mov     qword [ttl_seconds], DEFAULT_TTL_SEC
    lea     rdi, [rel str_env_ttl]
    call    getenv_val
    test    rax, rax
    jz      .paths_done
    mov     rdi, rax
    call    dec_to_u64
    test    edx, edx
    jz      .paths_done
    mov     [ttl_seconds], rax
.paths_done:
    pop     rbx
    ret

get_now_sec:
    sub     rsp, 16
    mov     eax, SYS_clock_gettime
    xor     edi, edi                        ; CLOCK_REALTIME = 0
    mov     rsi, rsp
    syscall
    mov     rax, [rsp]
    add     rsp, 16
    ret

ensure_store_dirs:
    ; Ensure parent (.local/state) best-effort, then state_dir and blobs_dir
    lea     rdi, [rel str_env_home]
    call    getenv_val
    test    rax, rax
    jz      .mk_state
    lea     rdi, [rel tmp_path_a]
    lea     rsi, [rel state_dir]
    mov     edx, PATH_CAP
    call    strcpy_lim
    ; Find last '/'
    lea     rdi, [rel tmp_path_a]
    call    strlen
    mov     rcx, rax
.find_sl1:
    dec     rcx
    jle     .mk_state
    cmp     byte [rdi + rcx], '/'
    jne     .find_sl1
    mov     byte [rdi + rcx], 0
    ; Create grandparent first if any
    push    rcx
    mov     rdx, rcx
.find_sl2:
    dec     rdx
    jle     .mk_p1
    cmp     byte [rdi + rdx], '/'
    jne     .find_sl2
    mov     byte [rdi + rdx], 0
    push    rdx
    mov     eax, SYS_mkdirat
    mov     edi, AT_FDCWD
    lea     rsi, [rel tmp_path_a]
    mov     edx, 0o700
    syscall
    pop     rdx
    lea     rdi, [rel tmp_path_a]
    mov     byte [rdi + rdx], '/'
.mk_p1:
    pop     rcx
    mov     eax, SYS_mkdirat
    mov     edi, AT_FDCWD
    lea     rsi, [rel tmp_path_a]
    mov     edx, 0o700
    syscall

.mk_state:
    mov     eax, SYS_mkdirat
    mov     edi, AT_FDCWD
    lea     rsi, [rel state_dir]
    mov     edx, 0o700
    syscall

    mov     eax, SYS_mkdirat
    mov     edi, AT_FDCWD
    lea     rsi, [rel blobs_dir]
    mov     edx, 0o700
    syscall
    ret

build_blob_path:
    ; rdi = id, esi = kind, rdx = dst buf (PATH_CAP)
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx

    mov     rdi, r13
    lea     rsi, [rel blobs_dir]
    mov     edx, PATH_CAP
    call    strcpy_lim

    mov     rdi, r13
    call    strlen
    mov     byte [r13 + rax], '/'
    inc     rax
    mov     byte [r13 + rax], 0

    mov     rdi, rbx
    lea     rsi, [r13 + rax]
    call    u64_to_dec

    lea     rsi, [rel str_ext_txt]
    cmp     r12d, KIND_PNG
    jne     .add_ext
    lea     rsi, [rel str_ext_png]
.add_ext:
    mov     rdi, r13
    mov     edx, PATH_CAP
    call    strcat_lim

    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Index management (atomic binary index.bin)
; ============================================================================
init_empty_index:
    lea     rdi, [rel index_buf]
    mov     dword [rdi + 0], INDEX_MAGIC
    mov     dword [rdi + 4], INDEX_VER
    mov     dword [rdi + 8], 0
    mov     dword [rdi + 12], 1
    ret

load_index:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel index_path]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .empty
    mov     ebx, eax

    xor     r12d, r12d
.rd_lp:
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [rel index_buf]
    add     rsi, r12
    mov     edx, INDEX_MAX_BYTES
    sub     edx, r12d
    jle     .rd_done
    syscall
    cmp     rax, EINTR
    je      .rd_lp
    test    rax, rax
    jle     .rd_done
    add     r12, rax
    jmp     .rd_lp
.rd_done:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall

    cmp     r12, HEADER_SIZE
    jl      .empty
    lea     rdi, [rel index_buf]
    cmp     dword [rdi + 0], INDEX_MAGIC
    jne     .empty
    cmp     dword [rdi + 12], 1
    jb      .empty

    mov     eax, [rdi + 8]
    cmp     eax, MAX_ITEMS
    ja      .empty
    mov     r13d, eax                       ; count
    imul    rax, rax, SLOT_SIZE
    add     rax, HEADER_SIZE
    cmp     r12, rax
    jl      .empty

    mov     eax, [rdi + 4]
    cmp     eax, INDEX_VER
    je      .sanitize_loaded
    cmp     eax, INDEX_VER_V1
    jne     .empty

    ; Migrate v1 -> v2 in place (shift preview +24 -> +32 backwards, stamp created_at)
    call    get_now_sec
    mov     r14, rax
    xor     ebx, ebx
.mig_lp:
    cmp     ebx, r13d
    jge     .mig_save
    imul    eax, ebx, SLOT_SIZE
    lea     rbp, [rel index_buf + HEADER_SIZE]
    add     rbp, rax
    movzx   ecx, word [rbp + 22]            ; SL_PREV_LEN
    cmp     ecx, 88
    jbe     .mig_len_ok
    mov     ecx, 88
.mig_utf8_trim:
    test    ecx, ecx
    jz      .mig_set_len
    mov     al, [rbp + 24 + rcx - 1]
    cmp     al, 0x80
    jb      .mig_set_len
    and     al, 0xC0
    cmp     al, 0xC0
    dec     ecx
    je      .mig_set_len
    jmp     .mig_utf8_trim
.mig_set_len:
    mov     word [rbp + 22], cx
.mig_len_ok:
    mov     edx, ecx
    dec     edx
.mig_cp:
    test    edx, edx
    js      .mig_done_cp
    mov     al, [rbp + 24 + rdx]
    mov     [rbp + SL_PREV + rdx], al
    dec     edx
    jmp     .mig_cp
.mig_done_cp:
    mov     byte [rbp + SL_PREV + rcx], 0
    mov     [rbp + SL_TS], r14
    inc     ebx
    jmp     .mig_lp
.mig_save:
    lea     rdi, [rel index_buf]
    mov     dword [rdi + 4], INDEX_VER
    call    save_index
.sanitize_loaded:
    ; Ensure every loaded preview is strictly valid UTF-8 (repairs legacy broken bytes)
    xor     ebx, ebx
    xor     r14d, r14d
.san_lp:
    cmp     ebx, r13d
    jge     .san_done
    imul    eax, ebx, SLOT_SIZE
    lea     rbp, [rel index_buf + HEADER_SIZE]
    add     rbp, rax
    movzx   esi, word [rbp + SL_PREV_LEN]
    cmp     esi, 88
    jbe     .san_call
    mov     esi, 88
    mov     r14d, 1
.san_call:
    lea     rdi, [rbp + SL_PREV]
    push    rsi
    call    sanitize_utf8_preview
    pop     rsi
    cmp     eax, esi
    jne     .san_mark
    test    edx, edx
    jz      .san_next
.san_mark:
    mov     word [rbp + SL_PREV_LEN], ax
    mov     r14d, 1
.san_next:
    inc     ebx
    jmp     .san_lp
.san_done:
    test    r14d, r14d
    jz      .ok
    call    save_index
.ok:
    call    sync_slot_hashes
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.empty:
    call    init_empty_index
    call    sync_slot_hashes
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Sync 64-byte aligned SoA slot_hashes[] shadow array from index_buf (+8 sentinel zeros)
align 16
sync_slot_hashes:
    lea     rdi, [rel index_buf]
    mov     ecx, [rdi + 8]
    cmp     ecx, MAX_ITEMS
    jbe     .cnt_ok
    mov     ecx, MAX_ITEMS
.cnt_ok:
    lea     rsi, [rdi + HEADER_SIZE + SL_HASH]
    lea     rdx, [rel slot_hashes]
    xor     eax, eax
align 16
.lp:
    cmp     eax, ecx
    jge     .pad
    mov     r8, [rsi]
    mov     [rdx + rax * 8], r8
    add     rsi, SLOT_SIZE
    inc     eax
    jmp     .lp
.pad:
    xor     r8d, r8d
    mov     [rdx + rax * 8], r8
    mov     [rdx + rax * 8 + 8], r8
    mov     [rdx + rax * 8 + 16], r8
    mov     [rdx + rax * 8 + 24], r8
    mov     [rdx + rax * 8 + 32], r8
    mov     [rdx + rax * 8 + 40], r8
    mov     [rdx + rax * 8 + 48], r8
    mov     [rdx + rax * 8 + 56], r8
    ret

prune_expired_and_missing:
    ; Removes entries older than ttl_seconds or missing from blobs/
    ; Returns eax = 1 if active_blob_id was pruned, else 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    call    get_now_sec
    mov     r12, rax
    mov     r13, [ttl_seconds]
    xor     ebx, ebx
    xor     r14d, r14d
    xor     r15d, r15d
.lp:
    lea     rcx, [rel index_buf]
    cmp     ebx, [rcx + 8]
    jge     .done
    imul    eax, ebx, SLOT_SIZE
    lea     rbp, [rel index_buf + HEADER_SIZE]
    add     rbp, rax

    mov     rax, r12
    sub     rax, [rbp + SL_TS]
    js      .chk_file
    cmp     rax, r13
    ja      .do_del

.chk_file:
    mov     rdi, [rbp + SL_ID]
    movzx   esi, word [rbp + SL_KIND]
    lea     rdx, [rel tmp_path_a]
    call    build_blob_path
    mov     eax, SYS_access
    lea     rdi, [rel tmp_path_a]
    xor     esi, esi
    syscall
    test    rax, rax
    jz      .keep

.do_del:
    mov     rax, [rbp + SL_ID]
    cmp     rax, [active_blob_id]
    jne     .del_slot
    mov     r15d, 1
.del_slot:
    mov     edi, ebx
    call    delete_slot_at
    mov     r14d, 1
    jmp     .lp

.keep:
    inc     ebx
    jmp     .lp

.done:
    test    r14d, r14d
    jz      .ret
    call    save_index
.ret:
    mov     eax, r15d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

save_index:
    push    rbx
    push    r12
    lea     rdi, [rel index_buf]
    mov     eax, [rdi + 8]
    cmp     eax, MAX_ITEMS
    jbe     .ok_cnt
    mov     eax, MAX_ITEMS
    mov     [rdi + 8], eax
.ok_cnt:
    call    sync_slot_hashes
    lea     rdi, [rel index_buf]
    mov     eax, [rdi + 8]
    imul    r12d, eax, SLOT_SIZE
    add     r12d, HEADER_SIZE

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel index_tmp_path]
    mov     edx, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC
    mov     r10d, 0o600
    syscall
    test    rax, rax
    js      .done
    mov     ebx, eax

    mov     edi, ebx
    lea     rsi, [rel index_buf]
    mov     edx, r12d
    call    write_all
    push    rax

    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     rax
    test    rax, rax
    js      .done

    mov     eax, SYS_renameat
    mov     edi, AT_FDCWD
    lea     rsi, [rel index_tmp_path]
    mov     edx, AT_FDCWD
    lea     r10, [rel index_path]
    syscall
.done:
    pop     r12
    pop     rbx
    ret

find_slot_by_id:
    ; rdi = id -> eax = index (0..count-1) or -1
    lea     rcx, [rel index_buf]
    mov     edx, [rcx + 8]
    xor     eax, eax
    add     rcx, HEADER_SIZE
.lp:
    cmp     eax, edx
    jge     .not_found
    cmp     [rcx + SL_ID], rdi
    je      .found
    add     rcx, SLOT_SIZE
    inc     eax
    jmp     .lp
.found:
    ret
.not_found:
    mov     eax, -1
    ret

promote_slot_to_front:
    ; edi = idx (0..count-1)
    test    edi, edi
    jle     .done
    lea     rsi, [rel index_buf]
    cmp     edi, [rsi + 8]
    jge     .done

    ; Copy slot[idx] to stack (128 bytes)
    sub     rsp, SLOT_SIZE
    imul    eax, edi, SLOT_SIZE
    lea     rsi, [rel index_buf + HEADER_SIZE]
    add     rsi, rax
    push    rdi
    mov     rdi, rsp
    add     rdi, 8
    mov     edx, SLOT_SIZE
    call    memcpy_n
    pop     rdi

    ; Shift slots idx-1 down to 0 -> 1..idx
    mov     ecx, edi
.sh_lp:
    test    ecx, ecx
    jz      .put_front
    imul    eax, ecx, SLOT_SIZE
    lea     r8, [rel index_buf + HEADER_SIZE]
    lea     rdx, [r8 + rax]                 ; dst = slot[ecx]
    lea     rsi, [rdx - SLOT_SIZE]          ; src = slot[ecx-1]
    push    rcx
    mov     rdi, rdx
    mov     edx, SLOT_SIZE
    call    memcpy_n
    pop     rcx
    dec     ecx
    jmp     .sh_lp

.put_front:
    lea     rdi, [rel index_buf + HEADER_SIZE]
    mov     rsi, rsp
    mov     edx, SLOT_SIZE
    call    memcpy_n
    add     rsp, SLOT_SIZE
.done:
    ret

delete_slot_at:
    ; edi = idx (0..count-1) -> unlinks blob and compacts index_buf
    push    rbx
    push    r12
    mov     ebx, edi
    lea     rsi, [rel index_buf]
    mov     r12d, [rsi + 8]
    cmp     ebx, 0
    jl      .done
    cmp     ebx, r12d
    jge     .done

    imul    eax, ebx, SLOT_SIZE
    lea     rcx, [rel index_buf + HEADER_SIZE]
    add     rcx, rax
    mov     rdi, [rcx + SL_ID]
    movzx   esi, word [rcx + SL_KIND]
    lea     rdx, [rel tmp_path_a]
    call    build_blob_path

    mov     eax, SYS_unlinkat
    mov     edi, AT_FDCWD
    lea     rsi, [rel tmp_path_a]
    xor     edx, edx
    syscall

    ; Shift slots [ebx+1 .. r12d-1] up by 1
    mov     ecx, ebx
.lp:
    mov     eax, ecx
    inc     eax
    cmp     eax, r12d
    jge     .dec_cnt
    imul    edx, ecx, SLOT_SIZE
    lea     r8, [rel index_buf + HEADER_SIZE]
    lea     rdi, [r8 + rdx]                 ; dst = slot[ecx]
    lea     rsi, [rdi + SLOT_SIZE]          ; src = slot[ecx+1]
    push    rcx
    mov     edx, SLOT_SIZE
    call    memcpy_n
    pop     rcx
    inc     ecx
    jmp     .lp

.dec_cnt:
    lea     rsi, [rel index_buf]
    dec     dword [rsi + 8]
.done:
    pop     r12
    pop     rbx
    ret

build_preview:
    ; rdi = raw buf, rsi = size, edx = kind, rcx = dst 104-byte buffer -> rax = prev_len
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rcx
    cmp     edx, KIND_PNG
    je      .png_prev

    ; Text preview: collapse whitespace/controls, cap <= 88 bytes on UTF-8 boundary
    xor     ebx, ebx                        ; src pos
    xor     ecx, ecx                        ; dst pos
    mov     r8d, 1                          ; prev_was_space=1 (skip leading spaces)
.txt_lp:
    cmp     rbx, r13
    jge     .txt_fin
    cmp     ecx, 88
    jge     .txt_trunc
    movzx   eax, byte [r12 + rbx]
    inc     rbx
    test    al, al
    jz      .txt_lp
    cmp     al, 0x20
    jb      .ctrl_char
    cmp     al, 0x20
    je      .space_char
    cmp     al, 0x7f
    je      .space_char
    mov     [r14 + rcx], al
    inc     ecx
    xor     r8d, r8d
    jmp     .txt_lp
.ctrl_char:
    ; Treat \r, \n, \t, etc. as space separator
.space_char:
    test    r8d, r8d
    jnz     .txt_lp
    mov     byte [r14 + rcx], ' '
    inc     ecx
    mov     r8d, 1
    jmp     .txt_lp

.txt_trunc:
    ; Walk back if cut inside a multi-byte UTF-8 sequence
    test    ecx, ecx
    jz      .txt_fin
    mov     edx, ecx
    dec     edx
    xor     r9d, r9d                        ; continuation byte count
.utf_back:
    movzx   eax, byte [r14 + rdx]
    cmp     al, 0x80
    jb      .txt_fin                        ; ASCII byte at end -> safe
    and     al, 0xC0
    cmp     al, 0x80
    jne     .utf_lead
    inc     r9d
    dec     edx
    jns     .utf_back
    xor     ecx, ecx
    jmp     .txt_fin
.utf_lead:
    ; Lead byte at [r14 + rdx], actual seq len = r9d + 1
    movzx   eax, byte [r14 + rdx]
    mov     r10d, 2
    mov     r11d, eax
    and     r11d, 0xE0
    cmp     r11d, 0xC0
    je      .chk_seq
    mov     r10d, 3
    mov     r11d, eax
    and     r11d, 0xF0
    cmp     r11d, 0xE0
    je      .chk_seq
    mov     r10d, 4
.chk_seq:
    lea     eax, [r9d + 1]
    cmp     eax, r10d
    jge     .txt_fin
    mov     ecx, edx                        ; drop incomplete trailing UTF-8 char

.txt_fin:
    ; Trim single trailing space if any
    test    ecx, ecx
    jz      .txt_nul
    cmp     byte [r14 + rcx - 1], ' '
    jne     .txt_nul
    dec     ecx
.txt_nul:
    mov     rdi, r14
    mov     esi, ecx
    call    sanitize_utf8_preview
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.png_prev:
    mov     rdi, r14
    lea     rsi, [rel str_png_pref]
    mov     edx, 96
    call    strcpy_lim
    cmp     r13, 1024
    jb      .png_bytes
    mov     rdi, r13
    shr     rdi, 10
    lea     rsi, [rel tmp_path_b]
    call    u64_to_dec
    mov     rdi, r14
    lea     rsi, [rel tmp_path_b]
    mov     edx, 96
    call    strcat_lim
    mov     rdi, r14
    lea     rsi, [rel str_unit_kb]
    mov     edx, 96
    call    strcat_lim
    jmp     .png_done
.png_bytes:
    mov     rdi, r13
    lea     rsi, [rel tmp_path_b]
    call    u64_to_dec
    mov     rdi, r14
    lea     rsi, [rel tmp_path_b]
    mov     edx, 96
    call    strcat_lim
    mov     rdi, r14
    lea     rsi, [rel str_unit_b]
    mov     edx, 96
    call    strcat_lim
.png_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

sanitize_utf8_preview:
    ; rdi = buf (modified in-place, NUL terminated), esi = len -> rax = new_len, edx = dirty(0/1)
    xor     r8d, r8d                        ; i
    xor     r9d, r9d                        ; dirty
    mov     ecx, esi
.lp:
    cmp     r8d, ecx
    jge     .done
    movzx   eax, byte [rdi + r8]
    cmp     al, 0x80
    jb      .ascii
    cmp     al, 0xC2
    jb      .bad
    cmp     al, 0xE0
    jb      .s2
    cmp     al, 0xF0
    jb      .s3
    cmp     al, 0xF5
    jae     .bad
    mov     r10d, 4
    jmp     .chk_tail
.s2:
    mov     r10d, 2
    jmp     .chk_tail
.s3:
    mov     r10d, 3
.chk_tail:
    lea     edx, [r8d + r10d]
    cmp     edx, ecx
    jg      .trunc_tail
    mov     r11d, eax
    movzx   edx, byte [rdi + r8 + 1]
    mov     eax, edx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad
    cmp     r11b, 0xE0
    jne     .chk_ed
    cmp     dl, 0xA0
    jb      .bad
.chk_ed:
    cmp     r11b, 0xED
    jne     .chk_f0
    cmp     dl, 0xA0
    jae     .bad
.chk_f0:
    cmp     r11b, 0xF0
    jne     .chk_f4
    cmp     dl, 0x90
    jb      .bad
.chk_f4:
    cmp     r11b, 0xF4
    jne     .chk_rest
    cmp     dl, 0x8F
    ja      .bad
.chk_rest:
    cmp     r10d, 3
    jl      .good
    movzx   eax, byte [rdi + r8 + 2]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad
    cmp     r10d, 4
    jl      .good
    movzx   eax, byte [rdi + r8 + 3]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad
.good:
    add     r8d, r10d
    jmp     .lp
.ascii:
    inc     r8d
    jmp     .lp
.bad:
    mov     byte [rdi + r8], '?'
    mov     r9d, 1
    inc     r8d
    jmp     .lp
.trunc_tail:
    mov     ecx, r8d
    mov     r9d, 1
.done:
    mov     byte [rdi + rcx], 0
    mov     eax, ecx
    mov     edx, r9d
    ret

store_clipboard_item:
    ; rdi = data ptr, rsi = size, edx = kind
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx

    test    r13, r13
    jz      .out

    ; Strip optional trailing NUL for TEXT offers
    cmp     r14d, KIND_TEXT
    jne     .hash_calc
.strip_nul:
    test    r13, r13
    jz      .out
    cmp     byte [r12 + r13 - 1], 0
    jne     .hash_calc
    dec     r13
    jmp     .strip_nul

.hash_calc:
    call    prune_expired_and_missing
    mov     rdi, r12
    mov     rsi, r13
    call    fnv1a_64
    mov     r15, rax                        ; 64-bit hash

    ; Check deduplication via 8-wide AVX-512F scan over alignb 64 SoA slot_hashes[]
    lea     r10, [rel index_buf]
    mov     ebx, [r10 + 8]                  ; count
    test    ebx, ebx
    jz      .insert_new
    vpbroadcastq zmm0, r15                  ; target 64-bit hash
    lea     r11, [rel slot_hashes]
    xor     r8d, r8d                        ; chunk base index (step 8)
align 16
.dedup_vec8:
    cmp     r8d, ebx
    jge     .insert_new
    vpcmpeqq k1, zmm0, [r11 + r8 * 8]
    kmovw   r9d, k1
    test    r9d, r9d
    jz      .dedup_next8
.dedup_hit_bit:
    tzcnt   eax, r9d
    add     eax, r8d
    cmp     eax, ebx
    jge     .insert_new
    ; Verify exact size & kind in AoS index_buf slot eax
    imul    ecx, eax, SLOT_SIZE
    lea     rcx, [r10 + HEADER_SIZE + rcx]
    cmp     [rcx + SL_SIZE], r13d
    jne     .dedup_clear_bit
    cmp     word [rcx + SL_KIND], r14w
    jne     .dedup_clear_bit
    ; Duplicate found at index eax: refresh timestamp, promote if needed & save
    push    rax
    push    rcx
    call    get_now_sec
    pop     rcx
    mov     [rcx + SL_TS], rax
    pop     rax
    test    eax, eax
    jz      .dedup_save
    mov     edi, eax
    call    promote_slot_to_front
.dedup_save:
    call    save_index
    jmp     .out
.dedup_clear_bit:
    blsr    r9d, r9d                        ; clear lowest set bit (BMI1)
    test    r9d, r9d
    jnz     .dedup_hit_bit
.dedup_next8:
    add     r8d, 8
    jmp     .dedup_vec8

.insert_new:
    ; Evict oldest if full
    lea     rcx, [rel index_buf]
    mov     eax, [rcx + 8]
    cmp     eax, MAX_ITEMS
    jl      .alloc_id
    mov     edi, MAX_ITEMS - 1
    call    delete_slot_at

.alloc_id:
    lea     rcx, [rel index_buf]
    mov     ebx, [rcx + 12]                 ; next_seq (uint32)
    inc     dword [rcx + 12]
    mov     rbx, rbx                        ; zero-extended qword ID

    ; Write blob to disk BEFORE inserting into index
    mov     rdi, rbx
    mov     esi, r14d
    lea     rdx, [rel tmp_path_a]
    call    build_blob_path

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel tmp_path_a]
    mov     edx, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC
    mov     r10d, 0o600
    syscall
    test    rax, rax
    js      .out
    push    rax                             ; blob_fd
    mov     edi, eax
    mov     rsi, r12
    mov     rdx, r13
    call    write_all
    pop     rdi
    push    rax
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .out

    ; Shift existing slots [count-1 .. 0] down by 1
    lea     rcx, [rel index_buf]
    mov     eax, [rcx + 8]
    test    eax, eax
    jz      .fill_slot0
    mov     ecx, eax
    dec     ecx
.sh_lp:
    imul    edx, ecx, SLOT_SIZE
    lea     r8, [rel index_buf + HEADER_SIZE]
    lea     rsi, [r8 + rdx]
    lea     rdi, [rsi + SLOT_SIZE]
    push    rcx
    mov     edx, SLOT_SIZE
    call    memcpy_n
    pop     rcx
    dec     ecx
    jns     .sh_lp

.fill_slot0:
    lea     rcx, [rel index_buf]
    inc     dword [rcx + 8]
    lea     rbp, [rel index_buf + HEADER_SIZE]
    ; Zero slot 0
    xor     eax, eax
    mov     rdi, rbp
    mov     ecx, SLOT_SIZE / 8
    cld
    rep     stosq

    mov     [rbp + SL_ID], rbx
    mov     [rbp + SL_HASH], r15
    mov     [rbp + SL_SIZE], r13d
    mov     [rbp + SL_KIND], r14w
    call    get_now_sec
    mov     [rbp + SL_TS], rax

    mov     rdi, r12
    mov     rsi, r13
    mov     edx, r14d
    lea     rcx, [rbp + SL_PREV]
    call    build_preview
    mov     [rbp + SL_PREV_LEN], ax

    call    save_index

.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Wayland wire helpers & SCM_RIGHTS fd queue
; ============================================================================
wl_fd_push:
    ; edi = fd
    mov     eax, [wl_fd_q_tail]
    lea     ecx, [eax + 1]
    and     ecx, FD_Q_CAP - 1
    cmp     ecx, [wl_fd_q_head]
    je      .full
    lea     rdx, [rel wl_fd_q]
    mov     [rdx + rax*4], edi
    mov     [wl_fd_q_tail], ecx
    ret
.full:
    mov     eax, SYS_close
    syscall
    ret

wl_fd_pop:
    ; -> eax = fd or -1
    mov     eax, [wl_fd_q_head]
    cmp     eax, [wl_fd_q_tail]
    je      .empty
    lea     rdx, [rel wl_fd_q]
    mov     ecx, [rdx + rax*4]
    inc     eax
    and     eax, FD_Q_CAP - 1
    mov     [wl_fd_q_head], eax
    mov     eax, ecx
    ret
.empty:
    mov     eax, -1
    ret

wl_alloc_id:
    mov     eax, [next_wl_id]
    inc     dword [next_wl_id]
    ret

wl_put_str:
    ; rdi = dst cursor inside wl_tx_buf, rsi = NUL-terminated str -> rax = new dst cursor
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, rsi
    call    strlen
    inc     eax                             ; include trailing NUL
    mov     [rbx], eax
    add     rbx, 4
    ; Copy eax bytes
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, eax
    push    rax
    call    memcpy_n
    pop     rax
    ; Zero padding up to 4-byte boundary
    mov     ecx, eax
    and     ecx, 3
    jz      .aligned
    mov     edx, 4
    sub     edx, ecx
    lea     rdi, [rbx + rax]
.pad_lp:
    mov     byte [rdi], 0
    inc     rdi
    dec     edx
    jnz     .pad_lp
    add     eax, 3
    and     eax, ~3
.aligned:
    lea     rax, [rbx + rax]
    pop     r12
    pop     rbx
    ret

wl_send_msg:
    ; edi = payload len (from wl_tx_buf), esi = pass_fd (-1 if none) -> eax = 0 or <0
    push    rbx
    sub     rsp, 80                         ; iovec (16) + msghdr (56) + align
    mov     eax, edi
    shl     eax, 16
    or      [wl_tx_buf + 4], eax            ; patch size into hdr dword 1

    ; iovec at [rsp + 0]
    lea     rax, [rel wl_tx_buf]
    mov     [rsp + 0], rax
    mov     eax, edi
    mov     [rsp + 8], rax

    ; msghdr at [rsp + 16] (zeroed)
    xor     eax, eax
    lea     rdi, [rsp + 16]
    mov     ecx, 7
    cld
    rep     stosq
    mov     qword [rsp + 16 + 16], rsp      ; msg_iov
    mov     qword [rsp + 16 + 24], 1        ; msg_iovlen

    test    esi, esi
    js      .do_send
    ; Attach SCM_RIGHTS cmsg (24 bytes)
    lea     rcx, [rel wl_cmsg_buf]
    mov     qword [rcx + 0], 20             ; cmsg_len = 16 + 4
    mov     dword [rcx + 8], SOL_SOCKET
    mov     dword [rcx + 12], SCM_RIGHTS
    mov     [rcx + 16], esi
    mov     dword [rcx + 20], 0
    mov     [rsp + 16 + 32], rcx            ; msg_control
    mov     qword [rsp + 16 + 40], 24       ; msg_controllen

.do_send:
    mov     eax, SYS_sendmsg
    mov     edi, [wl_fd]
    lea     rsi, [rsp + 16]
    mov     edx, MSG_NOSIGNAL
    syscall
    cmp     rax, EINTR
    je      .do_send
    test    rax, rax
    js      .err
    xor     eax, eax
.err:
    add     rsp, 80
    pop     rbx
    ret

wl_send_destroy:
    ; edi = obj_id, esi = destroy opcode
    lea     rax, [rel wl_tx_buf]
    mov     [rax + 0], edi
    mov     [rax + 4], esi
    mov     edi, 8
    mov     esi, -1
    jmp     wl_send_msg

wl_recv_chunk:
    ; Reads from wl_fd into wl_rx_buf + wl_rx_len, drains SCM_RIGHTS fds -> rax = bytes or <=0
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 80
    mov     rax, [wl_rx_len]
    cmp     rax, WL_RX_CAP
    jge     .full
    lea     rcx, [rel wl_rx_buf]
    add     rcx, rax
    mov     [rsp + 0], rcx
    mov     rdx, WL_RX_CAP
    sub     rdx, rax
    mov     [rsp + 8], rdx

    xor     eax, eax
    lea     rdi, [rsp + 16]
    mov     ecx, 7
    cld
    rep     stosq
    mov     [rsp + 16 + 16], rsp            ; msg_iov
    mov     qword [rsp + 16 + 24], 1
    lea     rcx, [rel wl_cmsg_buf]
    mov     [rsp + 16 + 32], rcx
    mov     qword [rsp + 16 + 40], 256

.again:
    mov     eax, SYS_recvmsg
    mov     edi, [wl_fd]
    lea     rsi, [rsp + 16]
    mov     edx, MSG_CMSG_CLOEXEC
    syscall
    cmp     rax, EINTR
    je      .again
    test    rax, rax
    jle     .out

    add     [wl_rx_len], rax
    push    rax

    ; Parse cmsg fd array if msg_controllen >= 16
    mov     rbx, [rsp + 8 + 16 + 40]        ; msg_controllen
    lea     r12, [rel wl_cmsg_buf]
    lea     r13, [r12 + rbx]
.cmsg_lp:
    lea     rax, [r12 + 16]
    cmp     rax, r13
    ja      .cmsg_done
    mov     r14, [r12 + 0]                  ; cmsg_len
    cmp     r14, 16
    jb      .cmsg_done
    lea     rax, [r12 + r14]
    cmp     rax, r13
    ja      .cmsg_done
    cmp     dword [r12 + 8], SOL_SOCKET
    jne     .cmsg_next
    cmp     dword [r12 + 12], SCM_RIGHTS
    jne     .cmsg_next
    mov     r15, 16
.fd_lp:
    lea     rax, [r15 + 4]
    cmp     rax, r14
    ja      .cmsg_next
    mov     edi, [r12 + r15]
    push    r12
    push    r13
    push    r14
    push    r15
    call    wl_fd_push
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    add     r15, 4
    jmp     .fd_lp
.cmsg_next:
    mov     rax, r14
    add     rax, 7
    and     rax, ~7
    add     r12, rax
    jmp     .cmsg_lp
.cmsg_done:
    pop     rax
    jmp     .out
.full:
    mov     rax, 1
.out:
    add     rsp, 80
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

wl_consume_rx:
    ; rdi = consumed bytes
    mov     rax, [wl_rx_len]
    sub     rax, rdi
    mov     [wl_rx_len], rax
    test    rax, rax
    jle     .zero
    lea     rsi, [rel wl_rx_buf]
    add     rsi, rdi
    lea     rdi, [rel wl_rx_buf]
    mov     rdx, rax
    jmp     memcpy_n
.zero:
    mov     qword [wl_rx_len], 0
    ret

; ============================================================================
; Clipboard transfer: receive from Wayland offer & send to target fd
; ============================================================================
capture_offer_blob:
    ; edi = offer_id, rsi = mime ptr, edx = kind -> creates pipe, requests receive, saves blob
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, edi
    mov     r12, rsi
    mov     r14d, edx

    mov     eax, SYS_pipe2
    lea     rdi, [rel recv_pipe_fds]
    mov     esi, O_CLOEXEC
    syscall
    test    rax, rax
    js      .destroy_offer

    ; Build offer.receive(mime, fd) on wl_tx_buf (opcode 0)
    lea     rax, [rel wl_tx_buf]
    mov     [rax + 0], ebx
    mov     dword [rax + 4], 0
    lea     rdi, [rax + 8]
    mov     rsi, r12
    call    wl_put_str
    lea     rcx, [rel wl_tx_buf]
    sub     rax, rcx
    mov     edi, eax
    mov     esi, [recv_pipe_fds + 4]        ; write end of pipe
    call    wl_send_msg
    push    rax

    ; Close write end in our process immediately so EOF reaches pfd[0] when source finishes
    mov     eax, SYS_close
    mov     edi, [recv_pipe_fds + 4]
    syscall
    pop     rax
    test    rax, rax
    js      .close_rd_fail

    ; mmap MAX_BLOB_SIZE + 4096 scratch buffer
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     esi, MAX_BLOB_SIZE + 4096
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      .close_rd_fail
    mov     r15, rax                        ; mmap buf
    xor     r13d, r13d                      ; total bytes read
    xor     ebp, ebp                        ; oversize flag

    ; pollfd[2] on stack: [0]=pfd[0], [1]=wl_fd
    sub     rsp, 16
.poll_lp:
    mov     eax, [recv_pipe_fds + 0]
    mov     [rsp + 0], eax
    mov     word [rsp + 4], POLLIN
    mov     word [rsp + 6], 0
    mov     eax, [wl_fd]
    mov     [rsp + 8], eax
    mov     word [rsp + 12], POLLIN
    mov     word [rsp + 14], 0

    mov     eax, SYS_poll
    mov     rdi, rsp
    mov     esi, 2
    mov     edx, 1500                       ; 1.5s timeout guard
    syscall
    cmp     rax, EINTR
    je      .poll_lp
    test    rax, rax
    jle     .transfer_done

    ; Drain wl_fd into wl_rx_buf if readable (prevents compositor buffer stall)
    test    word [rsp + 14], POLLIN
    jz      .chk_pipe
    call    wl_recv_chunk
.chk_pipe:
    movzx   eax, word [rsp + 6]
    test    eax, POLLIN
    jz      .chk_hup
    ; Read from pipe
.rd_more:
    mov     rdx, MAX_BLOB_SIZE + 4096
    sub     rdx, r13
    cmp     rdx, 4096
    jge     .do_rd
    ; Discard overflow safely
    mov     ebp, 1
    lea     rsi, [rel io_chunk_buf]
    mov     edx, IO_CHUNK_CAP
    jmp     .sys_rd
.do_rd:
    lea     rsi, [r15 + r13]
.sys_rd:
    mov     eax, SYS_read
    mov     edi, [recv_pipe_fds + 0]
    syscall
    cmp     rax, EINTR
    je      .rd_more
    test    rax, rax
    jz      .transfer_done                  ; EOF
    js      .transfer_done
    test    ebp, ebp
    jnz     .poll_lp
    add     r13, rax
    cmp     r13, MAX_BLOB_SIZE
    jbe     .poll_lp
    mov     ebp, 1
    jmp     .poll_lp

.chk_hup:
    test    word [rsp + 6], POLLHUP | 0x08  ; POLLHUP | POLLERR
    jnz     .transfer_done
    jmp     .poll_lp

.transfer_done:
    add     rsp, 16
    mov     eax, SYS_close
    mov     edi, [recv_pipe_fds + 0]
    syscall

    test    ebp, ebp
    jnz     .unmap_only
    test    r13, r13
    jz      .unmap_only

    mov     rdi, r15
    mov     rsi, r13
    mov     edx, r14d
    call    store_clipboard_item

.unmap_only:
    mov     eax, SYS_munmap
    mov     rdi, r15
    mov     esi, MAX_BLOB_SIZE + 4096
    syscall
    jmp     .destroy_offer

.close_rd_fail:
    mov     eax, SYS_close
    mov     edi, [recv_pipe_fds + 0]
    syscall
.destroy_offer:
    mov     edi, ebx
    mov     esi, 1                          ; zwlr_data_control_offer_v1.destroy
    call    wl_send_destroy
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

record_known_source:
    ; edi = source_id
    xor     ecx, ecx
.lp:
    cmp     ecx, KNOWN_SRC_CAP
    jge     .out
    lea     rdx, [rel known_sources]
    cmp     dword [rdx + rcx*4], 0
    je      .put
    inc     ecx
    jmp     .lp
.put:
    mov     [rdx + rcx*4], edi
.out:
    ret

is_known_source_and_maybe_drop:
    ; edi = obj_id, esi = destroy_flag -> eax = 1 if known source
    xor     ecx, ecx
.lp:
    cmp     ecx, KNOWN_SRC_CAP
    jge     .no
    lea     rdx, [rel known_sources]
    cmp     [rdx + rcx*4], edi
    je      .yes
    inc     ecx
    jmp     .lp
.yes:
    test    esi, esi
    jz      .ret1
    mov     dword [rdx + rcx*4], 0
.ret1:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

serve_source_send:
    ; edi = source_id, esi = target_fd
    push    rbx
    push    r12
    mov     ebx, esi
    cmp     edi, [active_src_id]
    jne     .close_fd
    mov     rdi, [active_blob_id]
    test    rdi, rdi
    jz      .close_fd
    mov     esi, [active_kind]
    lea     rdx, [rel tmp_path_a]
    call    build_blob_path

    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [rel tmp_path_a]
    mov     edx, O_RDONLY | O_CLOEXEC
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .close_fd
    mov     r12d, eax

.cp_lp:
    mov     eax, SYS_read
    mov     edi, r12d
    lea     rsi, [rel io_chunk_buf]
    mov     edx, IO_CHUNK_CAP
    syscall
    cmp     rax, EINTR
    je      .cp_lp
    test    rax, rax
    jle     .close_src
    mov     edi, ebx
    lea     rsi, [rel io_chunk_buf]
    mov     rdx, rax
    call    write_all
    test    rax, rax
    jns     .cp_lp

.close_src:
    mov     eax, SYS_close
    mov     edi, r12d
    syscall
.close_fd:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     r12
    pop     rbx
    ret

activate_selection_id:
    ; rdi = id -> eax = 1 ok, 0 not found
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    call    find_slot_by_id
    test    eax, eax
    js      .not_found
    mov     ebx, eax

    ; Grab kind before promoting
    imul    eax, ebx, SLOT_SIZE
    lea     rcx, [rel index_buf + HEADER_SIZE]
    movzx   r13d, word [rcx + rax + SL_KIND]

    mov     edi, ebx
    call    promote_slot_to_front
    call    save_index

    mov     [active_blob_id], r12
    mov     [active_kind], r13d

    ; Create zwlr_data_control_source_v1 (manager opcode 0)
    call    wl_alloc_id
    mov     ebx, eax
    mov     edi, ebx
    call    record_known_source

    lea     rcx, [rel wl_tx_buf]
    mov     eax, [wl_dcm_id]
    mov     [rcx + 0], eax
    mov     dword [rcx + 4], 0              ; create_data_source
    mov     [rcx + 8], ebx
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg

    ; Offer MIME types matching kind
    cmp     r13d, KIND_PNG
    je      .offer_png
    lea     rsi, [rel str_mime_utf8]
    call    send_source_offer
    lea     rsi, [rel str_mime_plain]
    call    send_source_offer
    lea     rsi, [rel str_mime_u8str]
    call    send_source_offer
    jmp     .offer_self
.offer_png:
    lea     rsi, [rel str_mime_png]
    call    send_source_offer
.offer_self:
    lea     rsi, [rel str_mime_own]
    call    send_source_offer

    ; Update active_src_id BEFORE set_selection
    mov     [active_src_id], ebx
    lea     rcx, [rel wl_tx_buf]
    mov     eax, [wl_dev_id]
    mov     [rcx + 0], eax
    mov     dword [rcx + 4], 0              ; set_selection
    mov     [rcx + 8], ebx
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg

    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

send_source_offer:
    ; ebx = source_id, rsi = mime_str
    lea     rcx, [rel wl_tx_buf]
    mov     [rcx + 0], ebx
    mov     dword [rcx + 4], 0              ; source.offer
    lea     rdi, [rcx + 8]
    call    wl_put_str
    lea     rcx, [rel wl_tx_buf]
    sub     rax, rcx
    mov     edi, eax
    mov     esi, -1
    jmp     wl_send_msg

; ============================================================================
; Wayland event dispatcher
; ============================================================================
wl_dispatch_events:
    ; Processes all complete messages currently buffered in wl_rx_buf
    ; Returns rax = 0 ok, -1 fatal error/finished
    push    rbx
    push    r12
    push    r13
    push    r14
.loop:
    mov     rax, [wl_rx_len]
    cmp     rax, 8
    jl      .done_ok
    lea     r12, [rel wl_rx_buf]
    mov     ebx, [r12 + 0]                  ; obj_id
    mov     ecx, [r12 + 4]
    mov     r13d, ecx
    shr     r13d, 16                        ; msg_size
    movzx   r14d, cx                        ; opcode
    cmp     r13d, 8
    jl      .fatal
    mov     eax, r13d
    cmp     rax, [wl_rx_len]
    jg      .done_ok

    ; Dispatch by object ID
    cmp     ebx, 1
    je      .on_display
    cmp     ebx, 2
    je      .on_registry
    cmp     ebx, 3
    je      .on_sync_cb
    cmp     ebx, [wl_init_sync_id]
    je      .on_init_sync_cb
    cmp     ebx, [wl_dev_id]
    je      .on_device
    cmp     ebx, [pending_offer_id]
    je      .on_offer

    ; Check known data_source objects
    mov     edi, ebx
    xor     esi, esi
    call    is_known_source_and_maybe_drop
    test    eax, eax
    jnz     .on_source
    jmp     .advance

.on_display:
    cmp     r14d, 0                         ; wl_display.error
    je      .fatal
    jmp     .advance

.on_registry:
    cmp     r14d, 0                         ; wl_registry.global(name, interface, version)
    jne     .advance
    cmp     r13d, 20
    jl      .advance
    mov     esi, [r12 + 8]                  ; global name
    mov     edx, [r12 + 12]                 ; str len incl NUL
    lea     rdi, [r12 + 16]                 ; interface str
    mov     eax, edx
    add     eax, 3
    and     eax, ~3
    mov     r8d, [r12 + 16 + rax]           ; version

    ; Check wl_seat
    cmp     dword [wl_seat_id], 0
    jne     .chk_dcm
    push    rsi
    push    r8
    lea     rsi, [rel str_wl_seat]
    call    streq
    pop     r8
    pop     rsi
    test    eax, eax
    jz      .chk_dcm
    call    wl_alloc_id
    mov     [wl_seat_id], eax
    mov     edi, esi                        ; name
    lea     rsi, [rel str_wl_seat]
    mov     edx, 1                          ; bind wl_seat v1
    mov     ecx, eax
    call    wl_bind_global
    jmp     .advance

.chk_dcm:
    cmp     dword [wl_dcm_id], 0
    jne     .advance
    push    rsi
    push    r8
    lea     rsi, [rel str_wl_dcm]
    call    streq
    pop     r8
    pop     rsi
    test    eax, eax
    jz      .advance
    cmp     r8d, 2
    jbe     .ver_ok
    mov     r8d, 2
.ver_ok:
    call    wl_alloc_id
    mov     [wl_dcm_id], eax
    mov     edi, esi
    lea     rsi, [rel str_wl_dcm]
    mov     edx, r8d
    mov     ecx, eax
    call    wl_bind_global
    jmp     .advance

.on_sync_cb:
    cmp     r14d, 0
    jne     .advance
    mov     dword [wl_sync_done], 1
    jmp     .advance

.on_init_sync_cb:
    cmp     r14d, 0
    jne     .advance
    mov     dword [wl_init_sync_done], 1
    jmp     .advance

.on_device:
    cmp     r14d, 0                         ; data_offer(new_id)
    je      .dev_data_offer
    cmp     r14d, 1                         ; selection(id)
    je      .dev_selection
    cmp     r14d, 2                         ; finished
    je      .fatal
    cmp     r14d, 3                         ; primary_selection(id)
    je      .dev_primary
    jmp     .advance

.dev_data_offer:
    cmp     r13d, 12
    jl      .advance
    ; Destroy orphaned pending offer if any
    mov     edi, [pending_offer_id]
    test    edi, edi
    jz      .set_pend
    mov     esi, 1
    call    wl_send_destroy
.set_pend:
    mov     eax, [r12 + 8]
    mov     [pending_offer_id], eax
    mov     dword [pending_flags], 0
    jmp     .advance

.dev_primary:
    cmp     r13d, 12
    jl      .advance
    mov     edi, [r12 + 8]
    cmp     edi, [pending_offer_id]
    jne     .prim_destr
    mov     dword [pending_offer_id], 0
    mov     dword [pending_flags], 0
.prim_destr:
    test    edi, edi
    jz      .advance
    mov     esi, 1
    call    wl_send_destroy
    jmp     .advance

.dev_selection:
    cmp     r13d, 12
    jl      .advance
    mov     ebx, [r12 + 8]                  ; offer_id
    xor     r8d, r8d
    cmp     ebx, [pending_offer_id]
    jne     .sel_chk
    mov     r8d, [pending_flags]
    mov     dword [pending_offer_id], 0
    mov     dword [pending_flags], 0
.sel_chk:
    test    ebx, ebx
    jz      .advance
    mov     dword [seen_init_sel], 1
    test    r8d, FL_OWN
    jnz     .sel_skip_destroy
    test    r8d, FL_UTF8
    jnz     .sel_utf8
    test    r8d, FL_UTF8_STR
    jnz     .sel_u8str
    test    r8d, FL_PLAIN
    jnz     .sel_plain
    test    r8d, FL_PNG
    jnz     .sel_png
.sel_skip_destroy:
    mov     edi, ebx
    mov     esi, 1
    call    wl_send_destroy
    jmp     .advance

.sel_utf8:
    lea     rsi, [rel str_mime_utf8]
    mov     edx, KIND_TEXT
    jmp     .do_cap
.sel_u8str:
    lea     rsi, [rel str_mime_u8str]
    mov     edx, KIND_TEXT
    jmp     .do_cap
.sel_plain:
    lea     rsi, [rel str_mime_plain]
    mov     edx, KIND_TEXT
    jmp     .do_cap
.sel_png:
    lea     rsi, [rel str_mime_png]
    mov     edx, KIND_PNG
.do_cap:
    ; Consume this message from wl_rx_buf BEFORE capture_offer_blob polls wl_fd
    mov     edi, r13d
    push    rbx
    push    rsi
    push    rdx
    call    wl_consume_rx
    pop     rdx
    pop     rsi
    pop     rdi                             ; offer_id
    call    capture_offer_blob
    jmp     .loop

.on_offer:
    cmp     r14d, 0                         ; offer(mime_type)
    jne     .advance
    cmp     r13d, 12
    jl      .advance
    lea     rdi, [r12 + 8 + 4]              ; string payload after uint32 length
    lea     rsi, [rel str_mime_own]
    call    streq
    test    eax, eax
    jz      .chk_utf8
    or      dword [pending_flags], FL_OWN
    jmp     .advance
.chk_utf8:
    lea     rdi, [r12 + 12]
    lea     rsi, [rel str_mime_utf8]
    call    streq
    test    eax, eax
    jz      .chk_u8s
    or      dword [pending_flags], FL_UTF8
    jmp     .advance
.chk_u8s:
    lea     rdi, [r12 + 12]
    lea     rsi, [rel str_mime_u8str]
    call    streq
    test    eax, eax
    jz      .chk_pln
    or      dword [pending_flags], FL_UTF8_STR
    jmp     .advance
.chk_pln:
    lea     rdi, [r12 + 12]
    lea     rsi, [rel str_mime_plain]
    call    streq
    test    eax, eax
    jz      .chk_png
    or      dword [pending_flags], FL_PLAIN
    jmp     .advance
.chk_png:
    lea     rdi, [r12 + 12]
    lea     rsi, [rel str_mime_png]
    call    streq
    test    eax, eax
    jz      .advance
    or      dword [pending_flags], FL_PNG
    jmp     .advance

.on_source:
    cmp     r14d, 0                         ; source.send(mime, fd)
    je      .src_send
    cmp     r14d, 1                         ; source.cancelled
    je      .src_cancel
    jmp     .advance
.src_send:
    call    wl_fd_pop
    test    eax, eax
    js      .advance
    mov     edi, ebx
    mov     esi, eax
    call    serve_source_send
    jmp     .advance
.src_cancel:
    cmp     ebx, [active_src_id]
    jne     .drop_src
    mov     dword [active_src_id], 0
.drop_src:
    mov     edi, ebx
    mov     esi, 1                          ; drop from known_sources
    call    is_known_source_and_maybe_drop
    mov     edi, ebx
    mov     esi, 1                          ; source.destroy
    call    wl_send_destroy
    jmp     .advance

.advance:
    mov     edi, r13d
    call    wl_consume_rx
    jmp     .loop

.done_ok:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fatal:
    mov     eax, -1
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

wl_bind_global:
    ; edi = global name, rsi = interface str, edx = version, ecx = new_id
    push    rbx
    push    r12
    push    r13
    mov     ebx, edx
    mov     r12d, ecx
    lea     rax, [rel wl_tx_buf]
    mov     dword [rax + 0], 2              ; wl_registry id
    mov     dword [rax + 4], 0              ; opcode 0 = bind
    mov     [rax + 8], edi                  ; name
    lea     rdi, [rax + 12]
    call    wl_put_str                      ; string interface
    mov     [rax], ebx                      ; version
    mov     [rax + 4], r12d                 ; new_id
    add     rax, 8
    lea     rcx, [rel wl_tx_buf]
    sub     rax, rcx
    mov     edi, eax
    mov     esi, -1
    call    wl_send_msg
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; IPC server client handler (SET <id> | CLEAR | DEL <id> | PING)
; ============================================================================
handle_ipc_client:
    ; edi = client fd
    push    rbx
    push    r12
    mov     ebx, edi

    ; Short poll(300ms) for command
    sub     rsp, 8
    mov     [rsp + 0], ebx
    mov     word [rsp + 4], POLLIN
    mov     word [rsp + 6], 0
    mov     eax, SYS_poll
    mov     rdi, rsp
    mov     esi, 1
    mov     edx, 300
    syscall
    add     rsp, 8
    test    rax, rax
    jle     .close

    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [rel ipc_rx_buf]
    mov     edx, 120
    syscall
    test    rax, rax
    jle     .close
    lea     rcx, [rel ipc_rx_buf]
    mov     byte [rcx + rax], 0

    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_set]
    call    starts_with
    test    eax, eax
    jnz     .cmd_set

    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_del]
    call    starts_with
    test    eax, eax
    jnz     .cmd_del

    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_clear]
    call    starts_with
    test    eax, eax
    jnz     .cmd_clr

    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_prune]
    call    starts_with
    test    eax, eax
    jnz     .cmd_prune

    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_ping]
    call    starts_with
    test    eax, eax
    jz      .err

    mov     edi, ebx
    lea     rsi, [rel str_pong]
    mov     edx, 5
    call    write_all
    jmp     .close

.cmd_set:
    lea     rdi, [rel ipc_rx_buf + 4]
    call    dec_to_u64
    test    edx, edx
    jz      .err
    mov     rdi, rax
    call    activate_selection_id
    test    eax, eax
    jz      .err
    jmp     .ok

.cmd_del:
    lea     rdi, [rel ipc_rx_buf + 4]
    call    dec_to_u64
    test    edx, edx
    jz      .err
    push    rax
    mov     rdi, rax
    call    find_slot_by_id
    test    eax, eax
    js      .del_not_found
    mov     edi, eax
    call    delete_slot_at
    call    save_index
    pop     rax
    cmp     rax, [active_blob_id]
    jne     .ok
    call    release_active_selection
    jmp     .ok
.del_not_found:
    pop     rax
    jmp     .err

.cmd_clr:
    call    clear_all_items
    call    release_active_selection
    jmp     .ok

.cmd_prune:
    call    prune_expired_and_missing
    test    eax, eax
    jz      .ok
    call    release_active_selection
    jmp     .ok

.ok:
    mov     edi, ebx
    lea     rsi, [rel str_ok]
    mov     edx, 3
    call    write_all
    jmp     .close

.err:
    mov     edi, ebx
    lea     rsi, [rel str_err_resp]
    mov     edx, 4
    call    write_all

.close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     r12
    pop     rbx
    ret

release_active_selection:
    cmp     dword [active_src_id], 0
    je      .done
    lea     rcx, [rel wl_tx_buf]
    mov     eax, [wl_dev_id]
    mov     [rcx + 0], eax
    mov     dword [rcx + 4], 0              ; set_selection(NULL)
    mov     dword [rcx + 8], 0
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg
    mov     edi, [active_src_id]
    mov     esi, 1
    call    is_known_source_and_maybe_drop
    mov     edi, [active_src_id]
    mov     esi, 1
    call    wl_send_destroy
    mov     dword [active_src_id], 0
    mov     qword [active_blob_id], 0
.done:
    ret

clear_all_items:
    push    rbx
.lp:
    lea     rcx, [rel index_buf]
    cmp     dword [rcx + 8], 0
    jle     .done
    xor     edi, edi
    call    delete_slot_at
    jmp     .lp
.done:
    call    save_index
    pop     rbx
    ret

; ============================================================================
; Subcommand: daemon
; ============================================================================
cmd_daemon:
    call    install_term_handlers
    call    ensure_store_dirs
    call    load_index
    call    prune_expired_and_missing

    ; 1. Connect Wayland socket
    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM | SOCK_CLOEXEC
    xor     edx, edx
    syscall
    test    rax, rax
    js      .wl_fail
    mov     [wl_fd], eax

    lea     rdi, [rel sockaddr_buf]
    xor     eax, eax
    mov     ecx, 14
    cld
    rep     stosq
    mov     word [sockaddr_buf], AF_UNIX
    lea     rdi, [rel sockaddr_buf + 2]
    lea     rsi, [rel wl_sock_path]
    mov     edx, 108
    call    strcpy_lim
    add     eax, 2                          ; exact sun_len = 2 + strlen + NUL
    inc     eax
    mov     edx, eax
    mov     eax, SYS_connect
    mov     edi, [wl_fd]
    lea     rsi, [rel sockaddr_buf]
    syscall
    test    rax, rax
    js      .wl_fail

    ; 2. Bind & listen IPC UNIX socket
    mov     eax, SYS_unlinkat
    mov     edi, AT_FDCWD
    lea     rsi, [rel ipc_sock_path]
    xor     edx, edx
    syscall

    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC
    xor     edx, edx
    syscall
    test    rax, rax
    js      .ipc_fail
    mov     [ipc_listen_fd], eax

    lea     rdi, [rel sockaddr_buf]
    xor     eax, eax
    mov     ecx, 14
    cld
    rep     stosq
    mov     word [sockaddr_buf], AF_UNIX
    lea     rdi, [rel sockaddr_buf + 2]
    lea     rsi, [rel ipc_sock_path]
    mov     edx, 108
    call    strcpy_lim
    add     eax, 3
    mov     edx, eax
    mov     eax, SYS_bind
    mov     edi, [ipc_listen_fd]
    lea     rsi, [rel sockaddr_buf]
    syscall
    test    rax, rax
    js      .ipc_fail

    mov     eax, SYS_listen
    mov     edi, [ipc_listen_fd]
    mov     esi, 8
    syscall
    test    rax, rax
    js      .ipc_fail

    ; 3. Wayland initial handshake: get_registry(2) + sync(3)
    mov     dword [next_wl_id], 4
    lea     rax, [rel wl_tx_buf]
    mov     dword [rax + 0], 1              ; wl_display
    mov     dword [rax + 4], 1              ; get_registry
    mov     dword [rax + 8], 2              ; new_id = 2
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg

    lea     rax, [rel wl_tx_buf]
    mov     dword [rax + 0], 1              ; wl_display
    mov     dword [rax + 4], 0              ; sync
    mov     dword [rax + 8], 3              ; callback = 3
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg

.hs_lp:
    cmp     dword [wl_sync_done], 0
    jne     .hs_done
    call    wl_recv_chunk
    test    rax, rax
    jle     .wl_fail
    call    wl_dispatch_events
    test    rax, rax
    js      .wl_fail
    jmp     .hs_lp

.hs_done:
    cmp     dword [wl_seat_id], 0
    je      .proto_fail
    cmp     dword [wl_dcm_id], 0
    je      .proto_fail

    ; 4. get_data_device(new_id, seat_id)
    call    wl_alloc_id
    mov     [wl_dev_id], eax
    lea     rcx, [rel wl_tx_buf]
    mov     edx, [wl_dcm_id]
    mov     [rcx + 0], edx
    mov     dword [rcx + 4], 1              ; get_data_device
    mov     [rcx + 8], eax
    mov     edx, [wl_seat_id]
    mov     [rcx + 12], edx
    mov     edi, 16
    mov     esi, -1
    call    wl_send_msg

    ; 4b. Wait one Wayland sync after get_data_device to check initial compositor selection;
    ; if empty (fresh PC boot or daemon restart after owning selection), restore slot[0]!
    call    wl_alloc_id
    mov     [wl_init_sync_id], eax
    lea     rcx, [rel wl_tx_buf]
    mov     dword [rcx + 0], 1              ; wl_display
    mov     dword [rcx + 4], 0              ; sync
    mov     [rcx + 8], eax
    mov     edi, 12
    mov     esi, -1
    call    wl_send_msg

.init_hs_lp:
    cmp     dword [wl_init_sync_done], 0
    jne     .init_hs_done
    call    wl_recv_chunk
    test    rax, rax
    jle     .wl_fail
    call    wl_dispatch_events
    test    rax, rax
    js      .wl_fail
    jmp     .init_hs_lp

.init_hs_done:
    cmp     dword [seen_init_sel], 0
    jne     .enter_poll
    lea     rcx, [rel index_buf]
    cmp     dword [rcx + 8], 0
    jle     .enter_poll
    mov     rdi, [rcx + HEADER_SIZE + SL_ID]
    call    activate_selection_id

.enter_poll:
    ; 5. Main zero-CPU poll loop on [wl_fd, ipc_listen_fd] (10m wakeup for 7-day TTL prune)
    sub     rsp, 16
.main_lp:
    mov     eax, [wl_fd]
    mov     [rsp + 0], eax
    mov     word [rsp + 4], POLLIN
    mov     word [rsp + 6], 0
    mov     eax, [ipc_listen_fd]
    mov     [rsp + 8], eax
    mov     word [rsp + 12], POLLIN
    mov     word [rsp + 14], 0

    mov     eax, SYS_poll
    mov     rdi, rsp
    mov     esi, 2
    mov     edx, 600000                     ; 10 minutes TTL check
    syscall
    cmp     rax, EINTR
    je      .main_lp
    test    rax, rax
    js      .main_exit
    jnz     .chk_wl
    call    prune_expired_and_missing
    test    eax, eax
    jz      .main_lp
    call    release_active_selection
    jmp     .main_lp

.chk_wl:
    test    word [rsp + 6], POLLIN
    jz      .chk_wl_hup
    call    wl_recv_chunk
    test    rax, rax
    jle     .main_exit
    call    wl_dispatch_events
    test    rax, rax
    js      .main_exit
    jmp     .chk_ipc
.chk_wl_hup:
    test    word [rsp + 6], POLLHUP | 0x08
    jnz     .main_exit

.chk_ipc:
    test    word [rsp + 14], POLLIN
    jz      .main_lp
.acc_lp:
    mov     eax, SYS_accept4
    mov     edi, [ipc_listen_fd]
    xor     esi, esi
    xor     edx, edx
    mov     r10d, SOCK_CLOEXEC
    syscall
    cmp     rax, EINTR
    je      .acc_lp
    test    rax, rax
    js      .main_lp
    mov     edi, eax
    call    handle_ipc_client
    jmp     .acc_lp

.main_exit:
    add     rsp, 16
    call    on_term_sig

.wl_fail:
    mov     edi, 2
    lea     rsi, [rel str_err_wl]
    mov     edx, str_err_wl_len
    call    write_all
    mov     edi, 1
    jmp     exit_now

.proto_fail:
    mov     edi, 2
    lea     rsi, [rel str_err_proto]
    mov     edx, str_err_proto_len
    call    write_all
    mov     edi, 1
    jmp     exit_now

.ipc_fail:
    mov     edi, 1
    jmp     exit_now

; ============================================================================
; IPC client helper
; ============================================================================
send_ipc_cmd:
    ; rdi = cmd string, esi = cmd len -> eax = 0 on OK else -1
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi

    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM | SOCK_CLOEXEC
    xor     edx, edx
    syscall
    test    rax, rax
    js      .err
    mov     ebx, eax

    lea     rdi, [rel sockaddr_buf]
    xor     eax, eax
    mov     ecx, 14
    cld
    rep     stosq
    mov     word [sockaddr_buf], AF_UNIX
    lea     rdi, [rel sockaddr_buf + 2]
    lea     rsi, [rel ipc_sock_path]
    mov     edx, 108
    call    strcpy_lim
    add     eax, 3
    mov     edx, eax
    mov     eax, SYS_connect
    mov     edi, ebx
    lea     rsi, [rel sockaddr_buf]
    syscall
    test    rax, rax
    js      .close_err

    mov     edi, ebx
    mov     rsi, r12
    mov     edx, r13d
    call    write_all
    test    rax, rax
    js      .close_err

    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [rel ipc_rx_buf]
    mov     edx, 63
    syscall
    push    rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     rax
    cmp     rax, 2
    jl      .err
    cmp     word [ipc_rx_buf], 'OK'
    jne     .err
    xor     eax, eax
    jmp     .out

.close_err:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
.err:
    mov     eax, -1
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Subcommand: pick (Win+V fuzzel dmenu UI)
; ============================================================================
cmd_pick:
    mov     dword [last_sel_idx], -1
.pick_loop:
    lea     rdi, [rel str_ipc_prune]
    mov     esi, 6
    call    send_ipc_cmd
    call    load_index
    call    prune_expired_and_missing
    lea     rcx, [rel index_buf]
    mov     r12d, [rcx + 8]                 ; count
    cmp     dword [last_sel_idx], 0
    jl      .build_menu
    test    r12d, r12d
    jz      .exit_ok
    cmp     [last_sel_idx], r12d
    jl      .build_menu
    lea     eax, [r12d - 1]
    mov     [last_sel_idx], eax
.build_menu:

    ; Build menu_buf
    lea     r13, [rel menu_buf]             ; cursor
    lea     r14, [r13 + MENU_BUF_CAP - 512]
    xor     ebx, ebx
.build_lp:
    cmp     ebx, r12d
    jge     .built
    cmp     r13, r14
    jge     .built
    imul    eax, ebx, SLOT_SIZE
    lea     rbp, [rel index_buf + HEADER_SIZE]
    add     rbp, rax

    movzx   edx, word [rbp + SL_PREV_LEN]
    test    edx, edx
    jnz     .copy_prev
    mov     rdi, r13
    lea     rsi, [rel str_empty_prev]
    mov     edx, str_empty_prev_len
    push    rdx
    call    memcpy_n
    pop     rdx
    add     r13, rdx
    jmp     .chk_png_icon
.copy_prev:
    mov     rdi, r13
    lea     rsi, [rbp + SL_PREV]
    push    rdx
    call    memcpy_n
    pop     rdx
    add     r13, rdx
.chk_png_icon:

    ; Append \0icon\x1f<blob.png> for PNG items
    cmp     word [rbp + SL_KIND], KIND_PNG
    jne     .put_nl
    mov     rdi, r13
    lea     rsi, [rel str_icon_tag]
    mov     edx, 6                          ; \0 + "icon" + \x1f
    call    memcpy_n
    add     r13, 6

    mov     rdi, [rbp + SL_ID]
    mov     esi, KIND_PNG
    lea     rdx, [rel tmp_path_a]
    call    build_blob_path
    lea     rdi, [rel tmp_path_a]
    call    strlen
    mov     rdi, r13
    lea     rsi, [rel tmp_path_a]
    mov     edx, eax
    push    rax
    call    memcpy_n
    pop     rax
    add     r13, rax

.put_nl:
    mov     byte [r13], 10
    inc     r13
.skip_nl:
    inc     ebx
    jmp     .build_lp

.built:
    test    r12d, r12d
    jz      .no_clr_row
    mov     rdi, r13
    lea     rsi, [rel str_clear_menu]
    mov     edx, str_clear_menu_len
    call    memcpy_n
    add     r13, str_clear_menu_len
.no_clr_row:
    lea     rax, [rel menu_buf]
    sub     r13, rax                        ; menu_len

    mov     eax, SYS_pipe2
    lea     rdi, [rel pipe_in_fds]
    mov     esi, O_CLOEXEC
    syscall
    test    rax, rax
    js      .fail
    mov     eax, SYS_pipe2
    lea     rdi, [rel pipe_out_fds]
    mov     esi, O_CLOEXEC
    syscall
    test    rax, rax
    js      .fail

    mov     eax, SYS_fork
    syscall
    test    rax, rax
    js      .fail
    jz      .child

    ; --- Parent ---
    mov     r14d, eax                       ; child pid
    mov     eax, SYS_close
    mov     edi, [pipe_in_fds + 0]
    syscall
    mov     eax, SYS_close
    mov     edi, [pipe_out_fds + 4]
    syscall

    test    r13, r13
    jz      .close_in_wr
    mov     edi, [pipe_in_fds + 4]
    lea     rsi, [rel menu_buf]
    mov     rdx, r13
    call    write_all
.close_in_wr:
    mov     eax, SYS_close
    mov     edi, [pipe_in_fds + 4]
    syscall

    ; Read selected index from fuzzel stdout
    xor     ebx, ebx
.rd_out:
    mov     eax, SYS_read
    mov     edi, [pipe_out_fds + 0]
    lea     rsi, [rel num_scratch]
    add     rsi, rbx
    mov     edx, 31
    sub     edx, ebx
    jle     .rd_out_done
    syscall
    cmp     rax, EINTR
    je      .rd_out
    test    rax, rax
    jle     .rd_out_done
    add     ebx, eax
    jmp     .rd_out
.rd_out_done:
    lea     rcx, [rel num_scratch]
    mov     byte [rcx + rbx], 0
    mov     eax, SYS_close
    mov     edi, [pipe_out_fds + 0]
    syscall

    mov     eax, SYS_wait4
    mov     edi, r14d
    lea     rsi, [rel wait_status]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .fail
    mov     eax, [wait_status]
    test    eax, 0x7f                       ; killed by signal -> exit 0
    jnz     .exit_ok
    shr     eax, 8
    and     eax, 0xff
    mov     r15d, eax                       ; WEXITSTATUS

    cmp     r15d, 11                        ; custom-2 (Ctrl+Shift+Delete): clear all
    je      cmd_clear

    test    r12d, r12d
    jz      .exit_ok

    cmp     r15d, 10                        ; custom-1 (Shift+Delete): delete selected item
    je      .pick_delete_one
    test    r15d, r15d
    jnz     .exit_ok                        ; Esc / cancel

    lea     rdi, [rel num_scratch]
    call    dec_to_u64
    test    edx, edx
    jz      .exit_ok
    cmp     rax, r12
    je      cmd_clear                       ; Selected "[ Очистить историю ]"
    jg      .exit_ok

    imul    eax, eax, SLOT_SIZE
    lea     rcx, [rel index_buf + HEADER_SIZE]
    mov     rdi, [rcx + rax + SL_ID]
    call    send_set_id
    test    eax, eax
    js      .ipc_err
.exit_ok:
    xor     edi, edi
    jmp     exit_now

.pick_delete_one:
    lea     rdi, [rel num_scratch]
    call    dec_to_u64
    test    edx, edx
    jz      .pick_loop
    cmp     rax, r12
    jge     .pick_loop
    mov     [last_sel_idx], eax
    imul    eax, eax, SLOT_SIZE
    lea     rcx, [rel index_buf + HEADER_SIZE]
    mov     rdi, [rcx + rax + SL_ID]
    call    delete_id_ipc_or_offline
    jmp     .pick_loop

.ipc_err:
    mov     edi, 2
    lea     rsi, [rel str_err_ipc]
    mov     edx, str_err_ipc_len
    call    write_all
    mov     edi, 1
    jmp     exit_now

.fail:
    mov     edi, 1
    jmp     exit_now

.child:
    mov     eax, SYS_dup2
    mov     edi, [pipe_in_fds + 0]
    xor     esi, esi                        ; stdin
    syscall
    mov     eax, SYS_dup2
    mov     edi, [pipe_out_fds + 4]
    mov     esi, 1                          ; stdout
    syscall

    mov     eax, SYS_close
    mov     edi, [pipe_in_fds + 0]
    syscall
    mov     eax, SYS_close
    mov     edi, [pipe_in_fds + 4]
    syscall
    mov     eax, SYS_close
    mov     edi, [pipe_out_fds + 0]
    syscall
    mov     eax, SYS_close
    mov     edi, [pipe_out_fds + 4]
    syscall

    ; Build argv on stack
    sub     rsp, 64
    lea     rax, [rel fuzzel_path]
    mov     [rsp + 0], rax
    lea     rax, [rel str_arg_dmenu]
    mov     [rsp + 8], rax
    lea     rax, [rel str_arg_index]
    mov     [rsp + 16], rax
    lea     rax, [rel str_arg_minl]
    mov     [rsp + 24], rax
    lea     rax, [rel str_arg_p]
    mov     [rsp + 32], rax
    lea     rax, [rel str_arg_prompt]
    mov     [rsp + 40], rax
    test    r12d, r12d
    jz      .empty_ph
    cmp     dword [last_sel_idx], 0
    jl      .no_extra_arg
    lea     rdi, [rel str_sel_arg_buf]
    lea     rsi, [rel str_arg_sel_pref]
    mov     edx, 32
    call    strcpy_lim
    mov     edi, [last_sel_idx]
    lea     rsi, [rel str_sel_arg_buf]
    add     rsi, rax
    call    u64_to_dec
    lea     rax, [rel str_sel_arg_buf]
    mov     [rsp + 48], rax
    mov     qword [rsp + 56], 0
    jmp     .do_exec
.no_extra_arg:
    mov     qword [rsp + 48], 0
    jmp     .do_exec
.empty_ph:
    lea     rax, [rel str_arg_ph]
    mov     [rsp + 48], rax
    mov     qword [rsp + 56], 0
.do_exec:
    mov     eax, SYS_execve
    lea     rdi, [rel fuzzel_path]
    mov     rsi, rsp
    mov     rdx, [saved_envp]
    syscall
    mov     edi, 127
    mov     eax, SYS_exit
    syscall

send_set_id:
    ; rdi = id -> eax = 0 or -1
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_set]
    mov     edx, 120
    call    strcpy_lim
    mov     rdi, rbx
    lea     rsi, [rel ipc_rx_buf + 4]
    call    u64_to_dec
    lea     rcx, [rel ipc_rx_buf + 4]
    add     rcx, rax
    mov     byte [rcx], 10
    mov     byte [rcx + 1], 0
    lea     esi, [eax + 5]
    lea     rdi, [rel ipc_rx_buf]
    call    send_ipc_cmd
    pop     rbx
    ret

; ============================================================================
; Subcommands: list, clear, copy/set, delete
; ============================================================================
cmd_list:
    lea     rdi, [rel str_ipc_prune]
    mov     esi, 6
    call    send_ipc_cmd
    call    load_index
    call    prune_expired_and_missing
    lea     rcx, [rel index_buf]
    mov     r12d, [rcx + 8]
    xor     ebx, ebx
.lp:
    cmp     ebx, r12d
    jge     .done
    imul    eax, ebx, SLOT_SIZE
    lea     rbp, [rel index_buf + HEADER_SIZE]
    add     rbp, rax

    ; Build "<id>\t<kind>\t<size>\t<preview>\n" into wl_tx_buf
    mov     rdi, [rbp + SL_ID]
    lea     rsi, [rel wl_tx_buf]
    call    u64_to_dec
    lea     r13, [rel wl_tx_buf]
    add     r13, rax
    mov     byte [r13], 9                   ; '\t'
    inc     r13
    mov     byte [r13], 'T'
    cmp     word [rbp + SL_KIND], KIND_PNG
    jne     .kind_ok
    mov     byte [r13], 'P'
.kind_ok:
    inc     r13
    mov     byte [r13], 9
    inc     r13

    mov     edi, [rbp + SL_SIZE]
    mov     rsi, r13
    call    u64_to_dec
    add     r13, rax
    mov     byte [r13], 9
    inc     r13

    movzx   edx, word [rbp + SL_PREV_LEN]
    mov     rdi, r13
    lea     rsi, [rbp + SL_PREV]
    push    rdx
    call    memcpy_n
    pop     rdx
    add     r13, rdx
    mov     byte [r13], 10
    inc     r13

    lea     rsi, [rel wl_tx_buf]
    mov     rdx, r13
    sub     rdx, rsi
    mov     edi, 1
    call    write_all
    inc     ebx
    jmp     .lp
.done:
    xor     edi, edi
    jmp     exit_now

cmd_clear:
    lea     rdi, [rel str_ipc_clear]
    mov     esi, 6
    call    send_ipc_cmd
    test    eax, eax
    jns     .ok
    ; Fallback offline clear
    call    ensure_store_dirs
    call    load_index
    call    clear_all_items
.ok:
    xor     edi, edi
    jmp     exit_now

cmd_prune:
    lea     rdi, [rel str_ipc_prune]
    mov     esi, 6
    call    send_ipc_cmd
    test    eax, eax
    jns     .done
    call    ensure_store_dirs
    call    load_index
    call    prune_expired_and_missing
.done:
    xor     edi, edi
    jmp     exit_now

cmd_copy_or_set:
    mov     rax, [saved_argc]
    cmp     rax, 3
    jl      .err
    mov     rbx, [saved_argv]
    mov     rdi, [rbx + 16]                 ; argv[2]
    call    dec_to_u64
    test    edx, edx
    jz      .err
    mov     rdi, rax
    call    send_set_id
    test    eax, eax
    js      .ipc_fail
    xor     edi, edi
    jmp     exit_now
.ipc_fail:
    mov     edi, 2
    lea     rsi, [rel str_err_ipc]
    mov     edx, str_err_ipc_len
    call    write_all
.err:
    mov     edi, 1
    jmp     exit_now

delete_id_ipc_or_offline:
    ; rdi = id -> eax = 0 ok, -1 err
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rel ipc_rx_buf]
    lea     rsi, [rel str_ipc_del]
    mov     edx, 120
    call    strcpy_lim
    mov     rdi, rbx
    lea     rsi, [rel ipc_rx_buf + 4]
    call    u64_to_dec
    lea     rcx, [rel ipc_rx_buf + 4]
    add     rcx, rax
    mov     byte [rcx], 10
    mov     byte [rcx + 1], 0
    lea     esi, [eax + 5]
    lea     rdi, [rel ipc_rx_buf]
    call    send_ipc_cmd
    test    eax, eax
    jns     .ok
    call    load_index
    mov     rdi, rbx
    call    find_slot_by_id
    test    eax, eax
    js      .err
    mov     edi, eax
    call    delete_slot_at
    call    save_index
.ok:
    xor     eax, eax
    pop     rbx
    ret
.err:
    mov     eax, -1
    pop     rbx
    ret

cmd_delete:
    mov     rax, [saved_argc]
    cmp     rax, 3
    jl      .err
    mov     rbx, [saved_argv]
    mov     rdi, [rbx + 16]
    call    dec_to_u64
    test    edx, edx
    jz      .err
    mov     rdi, rax
    call    delete_id_ipc_or_offline
    test    eax, eax
    js      .err
    xor     edi, edi
    jmp     exit_now
.err:
    mov     edi, 1
    jmp     exit_now
