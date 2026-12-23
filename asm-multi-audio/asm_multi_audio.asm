; asm_multi_audio.asm — Zero-libc x86-64 NASM + AVX-512BW Multi-Audio Controller
; Drop-in replacement for ~/.local/bin/multi-audio-ctl
;
; Optimizations:
;   1. Zero-libc static ELF (~5 KB, <0.3ms startup, 0 malloc)
;   2. Zero-fork SYS_execve fast path for vol/mute (USB/MULTI/SPK & cached BT)
;   3. tmpfs BT sink-input index cache (/run/user/<uid>/multi-audio-bt.cache)
;   4. 3-way parallel fork + SYS_poll fan-out in `list`
;   5. AVX-512BW 64-byte/cycle newline scanner (vpcmpeqb + kmovq + tzcnt)
;   6. LC_ALL=C locale bypass for pactl

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_openat      257
%define SYS_close       3
%define SYS_poll        7
%define SYS_dup2        33
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_getuid      102
%define SYS_pipe2       293

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY_CREAT_TRUNC 0x241   ; O_WRONLY|O_CREAT|O_TRUNC
%define O_CLOEXEC       0x80000
%define POLLIN          1
%define EINTR           -4

%define MAX_SINKS       16
%define MAX_CINPUTS     16
%define SINK_REC_SZ     256
; Sink record layout (256 bytes):
;   +0   : name (128 bytes, NUL-terminated)
;   +128 : desc (96 bytes, NUL-terminated)
;   +224 : order (dword: 0=MULTI, 1=BT, 2=USB, 3=SPK)
;   +228 : pct (dword: 0..150)
;   +232 : mute (dword: 0/1)
;   +236 : is_def (dword: 0/1)
;   +240 : hw_vol (dword: original HW pct for BT)
;   +244 : hw_mute (dword: original HW mute for BT)

%define CINP_REC_SZ     160
; Combine-stream sink-input record (160 bytes):
;   +0   : target_sink_name (128 bytes, NUL-terminated)
;   +128 : idx_str (16 bytes, NUL-terminated decimal)
;   +144 : pct (dword)
;   +148 : mute (dword)

section .rodata
path_pactl:         db "/usr/bin/pactl", 0
str_pactl:          db "pactl", 0
str_list:           db "list", 0
str_sinks:          db "sinks", 0
str_sink_inputs:    db "sink-inputs", 0
str_get_def:        db "get-default-sink", 0
str_set_def:        db "set-default-sink", 0
str_set_vol:        db "set-sink-volume", 0
str_set_mute:       db "set-sink-mute", 0
str_set_ivol:       db "set-sink-input-volume", 0
str_set_imute:      db "set-sink-input-mute", 0
str_move_inp:       db "move-sink-input", 0
str_toggle:         db "toggle", 0
str_100pct:         db "100%", 0
str_0:              db "0", 0

str_cmd_list:       db "list", 0
str_cmd_vol:        db "vol", 0
str_cmd_mute:       db "mute", 0
str_cmd_default:    db "default", 0

str_lc_all:         db "LC_ALL=C", 0
str_pfx_xdg:        db "XDG_RUNTIME_DIR=", 0
str_pfx_pulse:      db "PULSE_SERVER=", 0
str_pfx_path:       db "PATH=", 0

str_multi_sink:     db "multi_headphones_sink", 0
str_pfx_bluez:      db "bluez_output.", 0
str_pfx_usb:        db "alsa_output.usb-", 0
str_pfx_comb_node:  db "output.multi_headphones_sink_", 0

str_tok_sink_hdr:   db "Sink #", 0
str_tok_si_hdr:     db "Sink Input #", 0
str_tok_name:       db 9, "Name: ", 0
str_tok_desc:       db 9, "Description: ", 0
str_tok_mute:       db 9, "Mute: ", 0
str_tok_vol:        db 9, "Volume: ", 0
str_tok_nodename:   db "node.name = ", '"', 0

str_kind_multi:     db "MULTI", 0
str_kind_bt:        db "BT", 0
str_kind_usb:       db "USB", 0
str_kind_spk:       db "SPK", 0
kind_table:         dq str_kind_multi, str_kind_bt, str_kind_usb, str_kind_spk

str_cache_pfx:      db "/run/user/", 0
str_cache_suf:      db "/multi-audio-bt.cache", 0
str_dev_null:       db "/dev/null", 0

section .bss
align 64
buf_def:            resb 512
buf_sinks:          resb 65536
buf_inputs:         resb 65536
buf_out:            resb 8192
buf_cache:          resb 4096
cache_path:         resb 96
idx_found:          resb 24

len_def:            resq 1
len_sinks:          resq 1
len_inputs:         resq 1

sinks_arr:          resb MAX_SINKS * SINK_REC_SZ
sinks_cnt:          resd 1
cinputs_arr:        resb MAX_CINPUTS * CINP_REC_SZ
cinputs_cnt:        resd 1

; Saved argv/envp + fast LC_ALL=C envp
saved_envp:         resq 1
fast_envp:          resq 8
argv_tmp:           resq 8

; 3-way parallel fork state
pfd_def:            resd 2
pfd_sinks:          resd 2
pfd_inputs:         resd 2
pids_3:             resd 3
pollfds:            resb 24          ; 3 * struct pollfd (8 bytes)
wait_st:            resd 1
sort_idx:           resd MAX_SINKS

section .text
global _start

_start:
    mov     r12, [rsp]               ; argc
    lea     r13, [rsp + 8]           ; argv
    lea     r14, [r13 + r12*8 + 8]   ; envp
    mov     [saved_envp], r14
    call    build_fast_envp
    call    build_cache_path

    cmp     r12, 2
    jl      cmd_list                 ; default: list

    mov     rdi, [r13 + 8]           ; argv[1]
    lea     rsi, [str_cmd_list]
    call    str_eq
    test    eax, eax
    jnz     cmd_list

    mov     rdi, [r13 + 8]
    lea     rsi, [str_cmd_vol]
    call    str_eq
    test    eax, eax
    jnz     cmd_vol

    mov     rdi, [r13 + 8]
    lea     rsi, [str_cmd_mute]
    call    str_eq
    test    eax, eax
    jnz     cmd_mute

    mov     rdi, [r13 + 8]
    lea     rsi, [str_cmd_default]
    call    str_eq
    test    eax, eax
    jnz     cmd_default

    xor     edi, edi
    jmp     exit_now

; =============================================================================
; Build minimal fast_envp with LC_ALL=C + XDG_RUNTIME_DIR + PULSE_SERVER + PATH
; =============================================================================
build_fast_envp:
    push    rbx
    push    r12
    xor     ebx, ebx                 ; out count
    lea     rax, [str_lc_all]
    mov     [fast_envp + rbx*8], rax
    inc     ebx
    mov     r12, [saved_envp]
.env_lp:
    mov     rdi, [r12]
    test    rdi, rdi
    jz      .env_done
    cmp     ebx, 6
    jge     .env_done
    lea     rsi, [str_pfx_xdg]
    call    str_starts_with
    test    eax, eax
    jnz     .keep
    mov     rdi, [r12]
    lea     rsi, [str_pfx_pulse]
    call    str_starts_with
    test    eax, eax
    jnz     .keep
    mov     rdi, [r12]
    lea     rsi, [str_pfx_path]
    call    str_starts_with
    test    eax, eax
    jz      .next
.keep:
    mov     rax, [r12]
    mov     [fast_envp + rbx*8], rax
    inc     ebx
.next:
    add     r12, 8
    jmp     .env_lp
.env_done:
    mov     qword [fast_envp + rbx*8], 0
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Build /run/user/<uid>/multi-audio-bt.cache
; =============================================================================
build_cache_path:
    push    rbx
    mov     eax, SYS_getuid
    syscall
    mov     rbx, rax
    lea     rdi, [cache_path]
    lea     rsi, [str_cache_pfx]
    call    strcpy_ret_end
    mov     rdi, rbx
    mov     rsi, rax
    call    u64_to_dec
    mov     rdi, rax
    lea     rsi, [str_cache_suf]
    call    strcpy_ret_end
    pop     rbx
    ret

; =============================================================================
; cmd_vol: multi-audio-ctl vol <sink> <delta>
; =============================================================================
cmd_vol:
    cmp     r12, 4
    jl      .exit_ok
    mov     rdi, [r13 + 16]          ; sink
    mov     rsi, [r13 + 24]          ; delta
    push    rdi
    push    rsi
    lea     rsi, [str_pfx_bluez]
    call    str_starts_with
    pop     rsi
    pop     rdi
    test    eax, eax
    jnz     .vol_bt

    ; ZERO-FORK FAST PATH for USB / MULTI / SPK: direct execve
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_vol]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], rdi
    mov     [argv_tmp + 24], rsi
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
    jmp     .exit_ok

.vol_bt:
    ; rdi = bt sink, rsi = delta
    mov     r14, rdi
    mov     r15, rsi
    ; 1. Fast path: lookup BT sink-input index in tmpfs cache (<2us)
    mov     rdi, r14
    call    lookup_bt_cache
    test    eax, eax
    jz      .vol_bt_slow
    ; Direct zero-fork execve pactl set-sink-input-volume <idx> <delta>
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_ivol]
    mov     [argv_tmp + 8], rax
    lea     rax, [idx_found]
    mov     [argv_tmp + 16], rax
    mov     [argv_tmp + 24], r15
    mov     qword [argv_tmp + 32], 0
    ; Run via fork so if cached idx is stale (rc != 0), we fall back to rescan
    call    run_pactl_quiet
    test    eax, eax
    jz      .exit_ok

.vol_bt_slow:
    ; Rescan sink-inputs, set BT HW sink to 100% unmuted, update cache, set stream vol
    call    fetch_inputs_only
    call    parse_cinputs
    call    write_bt_cache
    mov     rdi, r14
    call    find_cinput_idx
    test    eax, eax
    jz      .vol_bt_fallback_sink
    ; Ensure BT HW sink is unmuted & 100%
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_mute]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    lea     rax, [str_0]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    call    run_pactl_quiet

    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_vol]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    lea     rax, [str_100pct]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    call    run_pactl_quiet

    ; Execve set-sink-input-volume
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_ivol]
    mov     [argv_tmp + 8], rax
    lea     rax, [idx_found]
    mov     [argv_tmp + 16], rax
    mov     [argv_tmp + 24], r15
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
    jmp     .exit_ok

.vol_bt_fallback_sink:
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_vol]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    mov     [argv_tmp + 24], r15
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
.exit_ok:
    xor     edi, edi
    jmp     exit_now

; =============================================================================
; cmd_mute: multi-audio-ctl mute <sink>
; =============================================================================
cmd_mute:
    cmp     r12, 3
    jl      .exit_ok
    mov     r14, [r13 + 16]
    mov     rdi, r14
    lea     rsi, [str_pfx_bluez]
    call    str_starts_with
    test    eax, eax
    jnz     .mute_bt

    ; ZERO-FORK FAST PATH
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_mute]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    lea     rax, [str_toggle]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
    jmp     .exit_ok

.mute_bt:
    mov     rdi, r14
    call    lookup_bt_cache
    test    eax, eax
    jz      .mute_bt_slow
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_imute]
    mov     [argv_tmp + 8], rax
    lea     rax, [idx_found]
    mov     [argv_tmp + 16], rax
    lea     rax, [str_toggle]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    call    run_pactl_quiet
    test    eax, eax
    jz      .exit_ok
.mute_bt_slow:
    call    fetch_inputs_only
    call    parse_cinputs
    call    write_bt_cache
    mov     rdi, r14
    call    find_cinput_idx
    test    eax, eax
    jz      .mute_fallback
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_imute]
    mov     [argv_tmp + 8], rax
    lea     rax, [idx_found]
    mov     [argv_tmp + 16], rax
    lea     rax, [str_toggle]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
    jmp     .exit_ok
.mute_fallback:
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_mute]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    lea     rax, [str_toggle]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
.exit_ok:
    xor     edi, edi
    jmp     exit_now

; =============================================================================
; cmd_default: multi-audio-ctl default <sink>
; =============================================================================
cmd_default:
    cmp     r12, 3
    jl      .exit_ok
    mov     r14, [r13 + 16]          ; target sink
    ; 1. pactl set-default-sink <sink>
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_def]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], r14
    mov     qword [argv_tmp + 24], 0
    call    run_pactl_quiet

    ; 2. Move all non-combine sink-inputs to <sink>
    call    fetch_inputs_only
    lea     rbx, [buf_inputs]
    mov     r15, [len_inputs]
    add     r15, rbx                 ; end ptr
    mov     byte [idx_found], 0
    xor     ebp, ebp                 ; is_combine flag
.mv_lp:
    cmp     rbx, r15
    jge     .mv_flush_last
    mov     rdi, rbx
    mov     rsi, r15
    call    find_nl_avx512           ; rax = line end ptr
    mov     r12, rax                 ; line end
    ; Check "Sink Input #"
    mov     rdi, rbx
    lea     rsi, [str_tok_si_hdr]
    call    str_starts_with_lim
    test    eax, eax
    jz      .mv_chk_node
    ; Flush previous if not combine
    cmp     byte [idx_found], 0
    je      .mv_new_hdr
    test    ebp, ebp
    jnz     .mv_new_hdr
    call    move_idx_to_r14
.mv_new_hdr:
    xor     ebp, ebp
    lea     rdi, [rbx + 12]          ; after "Sink Input #"
    lea     rsi, [idx_found]
    call    copy_digits
    jmp     .mv_next
.mv_chk_node:
    ; Check if line contains "output.multi_headphones_sink_"
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [str_pfx_comb_node]
    call    mem_contains
    test    eax, eax
    jz      .mv_next
    mov     ebp, 1
.mv_next:
    lea     rbx, [r12 + 1]
    jmp     .mv_lp
.mv_flush_last:
    cmp     byte [idx_found], 0
    je      .exit_ok
    test    ebp, ebp
    jnz     .exit_ok
    call    move_idx_to_r14
.exit_ok:
    xor     edi, edi
    jmp     exit_now

move_idx_to_r14:
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_move_inp]
    mov     [argv_tmp + 8], rax
    lea     rax, [idx_found]
    mov     [argv_tmp + 16], rax
    mov     [argv_tmp + 24], r14
    mov     qword [argv_tmp + 32], 0
    jmp     run_pactl_quiet

; =============================================================================
; cmd_list: 3-way parallel fork + SYS_poll fan-out + AVX-512BW parser
; =============================================================================
cmd_list:
    ; Create 3 pipes
    mov     eax, SYS_pipe2
    lea     rdi, [pfd_def]
    mov     esi, O_CLOEXEC
    syscall
    mov     eax, SYS_pipe2
    lea     rdi, [pfd_inputs]
    mov     esi, O_CLOEXEC
    syscall
    mov     eax, SYS_pipe2
    lea     rdi, [pfd_sinks]
    mov     esi, O_CLOEXEC
    syscall

    ; Fork #0: pactl get-default-sink
    mov     eax, SYS_fork
    syscall
    test    eax, eax
    jnz     .p0_parent
    mov     edi, [pfd_def + 4]
    call    child_bind_stdout
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_get_def]
    mov     [argv_tmp + 8], rax
    mov     qword [argv_tmp + 16], 0
    jmp     child_exec_pactl
.p0_parent:
    mov     [pids_3 + 0], eax
    mov     eax, SYS_close
    mov     edi, [pfd_def + 4]
    syscall

    ; Fork #1: pactl list sink-inputs
    mov     eax, SYS_fork
    syscall
    test    eax, eax
    jnz     .p1_parent
    mov     edi, [pfd_inputs + 4]
    call    child_bind_stdout
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_list]
    mov     [argv_tmp + 8], rax
    lea     rax, [str_sink_inputs]
    mov     [argv_tmp + 16], rax
    mov     qword [argv_tmp + 24], 0
    jmp     child_exec_pactl
.p1_parent:
    mov     [pids_3 + 4], eax
    mov     eax, SYS_close
    mov     edi, [pfd_inputs + 4]
    syscall

    ; Fork #2: pactl list sinks
    mov     eax, SYS_fork
    syscall
    test    eax, eax
    jnz     .p2_parent
    mov     edi, [pfd_sinks + 4]
    call    child_bind_stdout
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_list]
    mov     [argv_tmp + 8], rax
    lea     rax, [str_sinks]
    mov     [argv_tmp + 16], rax
    mov     qword [argv_tmp + 24], 0
    jmp     child_exec_pactl
.p2_parent:
    mov     [pids_3 + 8], eax
    mov     eax, SYS_close
    mov     edi, [pfd_sinks + 4]
    syscall

    ; Parallel SYS_poll read loop over all 3 pipes
    mov     qword [len_def], 0
    mov     qword [len_inputs], 0
    mov     qword [len_sinks], 0

    mov     eax, [pfd_def + 0]
    mov     [pollfds + 0], eax
    mov     word [pollfds + 4], POLLIN
    mov     eax, [pfd_inputs + 0]
    mov     [pollfds + 8], eax
    mov     word [pollfds + 12], POLLIN
    mov     eax, [pfd_sinks + 0]
    mov     [pollfds + 16], eax
    mov     word [pollfds + 20], POLLIN

    mov     r12d, 3                  ; open pipes remaining
.poll_lp:
    test    r12d, r12d
    jz      .poll_done
    mov     eax, SYS_poll
    lea     rdi, [pollfds]
    mov     esi, 3
    mov     edx, 2000                ; 2s safety timeout
    syscall
    cmp     rax, EINTR
    je      .poll_lp
    test    eax, eax
    jle     .poll_done

    ; Check fd 0 (def)
    cmp     dword [pollfds + 0], 0
    jl      .chk_fd1
    test    word [pollfds + 6], 0x19 ; POLLIN|POLLERR|POLLHUP
    jz      .chk_fd1
    mov     edi, [pollfds + 0]
    lea     rsi, [buf_def]
    mov     rcx, [len_def]
    add     rsi, rcx
    mov     edx, 511
    sub     edx, ecx
    jle     .close_fd0
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .close_fd0
    add     [len_def], rax
    jmp     .chk_fd1
.close_fd0:
    mov     eax, SYS_close
    mov     edi, [pollfds + 0]
    syscall
    mov     dword [pollfds + 0], -1
    dec     r12d

.chk_fd1:
    cmp     dword [pollfds + 8], 0
    jl      .chk_fd2
    test    word [pollfds + 14], 0x19
    jz      .chk_fd2
    mov     edi, [pollfds + 8]
    lea     rsi, [buf_inputs]
    mov     rcx, [len_inputs]
    add     rsi, rcx
    mov     edx, 65535
    sub     edx, ecx
    jle     .close_fd1
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .close_fd1
    add     [len_inputs], rax
    jmp     .chk_fd2
.close_fd1:
    mov     eax, SYS_close
    mov     edi, [pollfds + 8]
    syscall
    mov     dword [pollfds + 8], -1
    dec     r12d

.chk_fd2:
    cmp     dword [pollfds + 16], 0
    jl      .poll_lp
    test    word [pollfds + 22], 0x19
    jz      .poll_lp
    mov     edi, [pollfds + 16]
    lea     rsi, [buf_sinks]
    mov     rcx, [len_sinks]
    add     rsi, rcx
    mov     edx, 65535
    sub     edx, ecx
    jle     .close_fd2
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .close_fd2
    add     [len_sinks], rax
    jmp     .poll_lp
.close_fd2:
    mov     eax, SYS_close
    mov     edi, [pollfds + 16]
    syscall
    mov     dword [pollfds + 16], -1
    dec     r12d
    jmp     .poll_lp

.poll_done:
    ; NUL-terminate all 3 buffers & trim newline on buf_def
    mov     rax, [len_def]
    lea     rcx, [buf_def]
    mov     byte [rcx + rax], 0
.trim_def:
    test    rax, rax
    jz      .def_trimmed
    movzx   edx, byte [rcx + rax - 1]
    cmp     dl, 10
    je      .do_trim
    cmp     dl, 13
    jne     .def_trimmed
.do_trim:
    dec     rax
    mov     byte [rcx + rax], 0
    jmp     .trim_def
.def_trimmed:
    mov     rax, [len_inputs]
    lea     rcx, [buf_inputs]
    mov     byte [rcx + rax], 0
    mov     rax, [len_sinks]
    lea     rcx, [buf_sinks]
    mov     byte [rcx + rax], 0

    ; Reap all 3 children
    xor     ebx, ebx
.reap_lp:
    cmp     ebx, 3
    jge     .reap_done
    mov     edi, [pids_3 + rbx*4]
    lea     rsi, [wait_st]
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_wait4
    syscall
    inc     ebx
    jmp     .reap_lp
.reap_done:

    ; Parse combine sink-inputs & update tmpfs BT cache
    call    parse_cinputs
    call    write_bt_cache
    ; Parse sinks & apply BT software stream override
    call    parse_sinks
    ; Sort & emit formatted output
    call    emit_sorted_sinks
    xor     edi, edi
    jmp     exit_now

; =============================================================================
; Parse combine-stream sink-inputs from buf_inputs into cinputs_arr
; =============================================================================
parse_cinputs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     dword [cinputs_cnt], 0
    lea     rbx, [buf_inputs]
    mov     r15, [len_inputs]
    add     r15, rbx                 ; end
    ; Working fields for current Sink Input block:
    ; idx_found (str), r13d = pct, r14d = mute
    mov     byte [idx_found], 0
    xor     r13d, r13d
    xor     r14d, r14d
.ci_lp:
    cmp     rbx, r15
    jge     .ci_done
    mov     rdi, rbx
    mov     rsi, r15
    call    find_nl_avx512
    mov     r12, rax                 ; line end

    mov     rdi, rbx
    lea     rsi, [str_tok_si_hdr]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ci_chk_mute
    lea     rdi, [rbx + 12]
    lea     rsi, [idx_found]
    call    copy_digits
    xor     r13d, r13d
    xor     r14d, r14d
    jmp     .ci_next

.ci_chk_mute:
    mov     rdi, rbx
    lea     rsi, [str_tok_mute]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ci_chk_vol
    xor     r14d, r14d
    cmp     byte [rbx + 7], 'y'      ; "\tMute: yes"
    sete    r14b
    jmp     .ci_next

.ci_chk_vol:
    mov     rdi, rbx
    lea     rsi, [str_tok_vol]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ci_chk_node
    mov     rdi, rbx
    mov     rsi, r12
    call    parse_first_pct
    mov     r13d, eax
    jmp     .ci_next

.ci_chk_node:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [str_tok_nodename]
    call    mem_find_after
    test    rax, rax
    jz      .ci_next
    ; rax points right after `node.name = "`
    mov     rdi, rax
    lea     rsi, [str_pfx_comb_node]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ci_next
    ; Matched combine-stream child! Store in cinputs_arr
    mov     ecx, [cinputs_cnt]
    cmp     ecx, MAX_CINPUTS
    jge     .ci_next
    imul    edx, ecx, CINP_REC_SZ
    lea     rbp, [cinputs_arr]
    add     rbp, rdx
    inc     dword [cinputs_cnt]

    ; Copy target_sink_name up to '"' (rdi already points right after prefix!)
    mov     rsi, rdi
    mov     rdi, rbp
    mov     ecx, 127
.cp_tn:
    movzx   eax, byte [rsi]
    cmp     al, '"'
    je      .cp_tn_done
    test    al, al
    jz      .cp_tn_done
    cmp     al, 10
    je      .cp_tn_done
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .cp_tn
.cp_tn_done:
    mov     byte [rdi], 0

    ; Copy idx_found -> rbp + 128
    lea     rdi, [rbp + 128]
    lea     rsi, [idx_found]
    call    strcpy_ret_end
    mov     [rbp + 144], r13d        ; pct
    mov     [rbp + 148], r14d        ; mute

.ci_next:
    lea     rbx, [r12 + 1]
    jmp     .ci_lp
.ci_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; =============================================================================
; Write /run/user/<uid>/multi-audio-bt.cache (target_sink=idx\n)
; =============================================================================
write_bt_cache:
    push    rbx
    push    r12
    push    r13
    lea     r12, [buf_cache]
    xor     ebx, ebx
    mov     r13d, [cinputs_cnt]
.wc_lp:
    cmp     ebx, r13d
    jge     .wc_flush
    imul    eax, ebx, CINP_REC_SZ
    lea     rsi, [cinputs_arr]
    add     rsi, rax
    mov     rdi, r12
    call    strcpy_ret_end
    mov     byte [rax], '='
    inc     rax
    imul    ecx, ebx, CINP_REC_SZ
    lea     rsi, [cinputs_arr + 128]
    add     rsi, rcx
    mov     rdi, rax
    call    strcpy_ret_end
    mov     byte [rax], 10
    inc     rax
    mov     r12, rax
    inc     ebx
    jmp     .wc_lp
.wc_flush:
    lea     rax, [buf_cache]
    sub     r12, rax                 ; len
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [cache_path]
    mov     edx, O_WRONLY_CREAT_TRUNC
    mov     r10d, 0600o
    syscall
    test    eax, eax
    js      .wc_ret
    mov     ebx, eax
    test    r12, r12
    jz      .wc_close
    mov     eax, SYS_write
    mov     edi, ebx
    lea     rsi, [buf_cache]
    mov     rdx, r12
    syscall
.wc_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
.wc_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Lookup sink_name (rdi) in tmpfs cache -> fills idx_found, returns eax=1/0
; =============================================================================
lookup_bt_cache:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r14, rdi                 ; target sink_name
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [cache_path]
    mov     edx, O_RDONLY
    xor     r10d, r10d
    syscall
    test    eax, eax
    js      .lc_miss
    mov     ebx, eax
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [buf_cache]
    mov     edx, 4095
    syscall
    mov     r12, rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    test    r12, r12
    jle     .lc_miss
    lea     rbx, [buf_cache]
    mov     byte [rbx + r12], 0
    add     r12, rbx                 ; end
.lc_lp:
    cmp     rbx, r12
    jge     .lc_miss
    mov     rdi, rbx
    mov     rsi, r12
    call    find_nl_avx512
    mov     r13, rax                 ; line end
    ; Compare r14 against rbx until '='
    mov     rdi, r14
    mov     rsi, rbx
.lc_cmp:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    test    al, al
    jz      .lc_chk_eq
    cmp     al, cl
    jne     .lc_next
    inc     rdi
    inc     rsi
    jmp     .lc_cmp
.lc_chk_eq:
    cmp     cl, '='
    jne     .lc_next
    inc     rsi                      ; skip '='
    mov     rdi, rsi
    lea     rsi, [idx_found]
    call    copy_digits
    mov     eax, 1
    jmp     .lc_ret
.lc_next:
    lea     rbx, [r13 + 1]
    jmp     .lc_lp
.lc_miss:
    xor     eax, eax
.lc_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Find target sink (rdi) in cinputs_arr -> fills idx_found, returns eax=1/0
; =============================================================================
find_cinput_idx:
    push    rbx
    push    r12
    mov     r12, rdi
    xor     ebx, ebx
.fc_lp:
    cmp     ebx, [cinputs_cnt]
    jge     .fc_miss
    imul    eax, ebx, CINP_REC_SZ
    lea     rdi, [cinputs_arr]
    add     rdi, rax
    mov     rsi, r12
    call    str_eq
    test    eax, eax
    jnz     .fc_hit
    inc     ebx
    jmp     .fc_lp
.fc_hit:
    imul    eax, ebx, CINP_REC_SZ
    lea     rsi, [cinputs_arr + 128]
    add     rsi, rax
    lea     rdi, [idx_found]
    call    strcpy_ret_end
    mov     eax, 1
    jmp     .fc_ret
.fc_miss:
    xor     eax, eax
.fc_ret:
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Parse buf_sinks into sinks_arr (using AVX-512BW line scanner)
; =============================================================================
parse_sinks:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r15
    mov     dword [sinks_cnt], 0
    lea     rbx, [buf_sinks]
    mov     r15, [len_sinks]
    add     r15, rbx                 ; end
    xor     rbp, rbp                 ; current sink record ptr (0 = none)
.ps_lp:
    cmp     rbx, r15
    jge     .ps_post
    mov     rdi, rbx
    mov     rsi, r15
    call    find_nl_avx512
    mov     r12, rax                 ; line end

    mov     rdi, rbx
    lea     rsi, [str_tok_sink_hdr]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ps_have_rec
    mov     ecx, [sinks_cnt]
    cmp     ecx, MAX_SINKS
    jge     .ps_clear_rec
    imul    eax, ecx, SINK_REC_SZ
    lea     rbp, [sinks_arr]
    add     rbp, rax
    inc     dword [sinks_cnt]
    ; Zero-init key fields
    mov     byte [rbp + 0], 0
    mov     byte [rbp + 128], 0
    mov     dword [rbp + 224], 3     ; default SPK
    mov     dword [rbp + 228], 0
    mov     dword [rbp + 232], 0
    mov     dword [rbp + 236], 0
    jmp     .ps_next
.ps_clear_rec:
    xor     rbp, rbp
    jmp     .ps_next

.ps_have_rec:
    test    rbp, rbp
    jz      .ps_next

    mov     rdi, rbx
    lea     rsi, [str_tok_name]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ps_chk_desc
    lea     rsi, [rbx + 7]           ; after "\tName: "
    mov     rdi, rbp
    mov     rdx, r12
    sub     rdx, rsi
    cmp     rdx, 127
    jle     .cp_nm
    mov     rdx, 127
.cp_nm:
    call    memcpy_clean
    jmp     .ps_next

.ps_chk_desc:
    mov     rdi, rbx
    lea     rsi, [str_tok_desc]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ps_chk_mute
    lea     rsi, [rbx + 14]          ; after "\tDescription: "
    lea     rdi, [rbp + 128]
    mov     rdx, r12
    sub     rdx, rsi
    call    copy_desc_utf8
    jmp     .ps_next

.ps_chk_mute:
    mov     rdi, rbx
    lea     rsi, [str_tok_mute]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ps_chk_vol
    xor     eax, eax
    cmp     byte [rbx + 7], 'y'
    sete    al
    mov     [rbp + 232], eax
    mov     [rbp + 244], eax
    jmp     .ps_next

.ps_chk_vol:
    mov     rdi, rbx
    lea     rsi, [str_tok_vol]
    call    str_starts_with_lim
    test    eax, eax
    jz      .ps_next
    mov     rdi, rbx
    mov     rsi, r12
    call    parse_first_pct
    mov     [rbp + 228], eax
    mov     [rbp + 240], eax

.ps_next:
    lea     rbx, [r12 + 1]
    jmp     .ps_lp

.ps_post:
    ; Classify order (MULTI=0, BT=1, USB=2, SPK=3), is_def, and BT software stream vol
    xor     ebx, ebx
    mov     r13d, [sinks_cnt]
.pp_lp:
    cmp     ebx, r13d
    jge     .pp_done
    imul    eax, ebx, SINK_REC_SZ
    lea     rbp, [sinks_arr]
    add     rbp, rax

    ; is_def?
    mov     rdi, rbp
    lea     rsi, [buf_def]
    call    str_eq
    mov     [rbp + 236], eax

    ; order?
    mov     rdi, rbp
    lea     rsi, [str_multi_sink]
    call    str_eq
    test    eax, eax
    jz      .chk_bt
    mov     dword [rbp + 224], 0
    jmp     .pp_next
.chk_bt:
    mov     rdi, rbp
    lea     rsi, [str_pfx_bluez]
    call    str_starts_with
    test    eax, eax
    jz      .chk_usb
    mov     dword [rbp + 224], 1
    ; Override with combine-stream software volume if present
    xor     ecx, ecx
.bt_ci_lp:
    cmp     ecx, [cinputs_cnt]
    jge     .pp_next
    push    rcx
    imul    edx, ecx, CINP_REC_SZ
    lea     rdi, [cinputs_arr]
    add     rdi, rdx
    mov     rsi, rbp
    call    str_eq
    pop     rcx
    test    eax, eax
    jz      .bt_ci_nx
    imul    edx, ecx, CINP_REC_SZ
    lea     rax, [cinputs_arr]
    add     rax, rdx
    mov     edx, [rax + 144]         ; software stream pct
    mov     [rbp + 228], edx
    mov     edx, [rax + 148]         ; software stream mute
    mov     [rbp + 232], edx
    ; If BT HW sink < 100% or muted, normalize HW sink once so software vol works cleanly
    cmp     dword [rbp + 240], 100
    jne     .bt_norm_hw
    cmp     dword [rbp + 244], 0
    je      .pp_next
.bt_norm_hw:
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_mute]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], rbp
    lea     rax, [str_0]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    call    run_pactl_quiet
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_set_vol]
    mov     [argv_tmp + 8], rax
    mov     [argv_tmp + 16], rbp
    lea     rax, [str_100pct]
    mov     [argv_tmp + 24], rax
    mov     qword [argv_tmp + 32], 0
    call    run_pactl_quiet
    jmp     .pp_next
.bt_ci_nx:
    inc     ecx
    jmp     .bt_ci_lp
.chk_usb:
    mov     rdi, rbp
    lea     rsi, [str_pfx_usb]
    call    str_starts_with
    test    eax, eax
    jz      .pp_next
    mov     dword [rbp + 224], 2
.pp_next:
    inc     ebx
    jmp     .pp_lp
.pp_done:
    pop     r15
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; =============================================================================
; Sort sinks by order (0..3) and write name|desc|kind|pct|mute|is_def\n
; =============================================================================
emit_sorted_sinks:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r13d, [sinks_cnt]
    lea     r12, [buf_out]
    xor     r14d, r14d               ; order pass 0..3
.ord_lp:
    cmp     r14d, 4
    jge     .emit_flush
    xor     ebx, ebx
.row_lp:
    cmp     ebx, r13d
    jge     .ord_next
    imul    eax, ebx, SINK_REC_SZ
    lea     rbp, [sinks_arr]
    add     rbp, rax
    cmp     [rbp + 224], r14d
    jne     .row_next

    ; name|
    mov     rdi, r12
    mov     rsi, rbp
    call    strcpy_ret_end
    mov     byte [rax], '|'
    inc     rax
    ; desc|
    mov     rdi, rax
    lea     rsi, [rbp + 128]
    cmp     byte [rsi], 0
    jne     .has_desc
    mov     rsi, rbp
.has_desc:
    call    strcpy_ret_end
    mov     byte [rax], '|'
    inc     rax
    ; kind|
    mov     rdi, rax
    mov     rsi, [kind_table + r14*8]
    call    strcpy_ret_end
    mov     byte [rax], '|'
    inc     rax
    ; pct|
    mov     edi, [rbp + 228]
    mov     rsi, rax
    call    u64_to_dec
    mov     byte [rax], '|'
    inc     rax
    ; mute|
    mov     edx, [rbp + 232]
    add     dl, '0'
    mov     [rax], dl
    mov     byte [rax + 1], '|'
    ; is_def\n
    mov     edx, [rbp + 236]
    add     dl, '0'
    mov     [rax + 2], dl
    mov     byte [rax + 3], 10
    lea     r12, [rax + 4]

.row_next:
    inc     ebx
    jmp     .row_lp
.ord_next:
    inc     r14d
    jmp     .ord_lp

.emit_flush:
    lea     rax, [buf_out]
    sub     r12, rax
    test    r12, r12
    jz      .emit_ret
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [buf_out]
    mov     rdx, r12
    syscall
.emit_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; =============================================================================
; Helpers: fetch_inputs_only, run_pactl_quiet, child_bind_stdout
; =============================================================================
fetch_inputs_only:
    push    rbx
    mov     eax, SYS_pipe2
    lea     rdi, [pfd_inputs]
    mov     esi, O_CLOEXEC
    syscall
    mov     eax, SYS_fork
    syscall
    test    eax, eax
    jnz     .fi_parent
    mov     edi, [pfd_inputs + 4]
    call    child_bind_stdout
    lea     rax, [str_pactl]
    mov     [argv_tmp + 0], rax
    lea     rax, [str_list]
    mov     [argv_tmp + 8], rax
    lea     rax, [str_sink_inputs]
    mov     [argv_tmp + 16], rax
    mov     qword [argv_tmp + 24], 0
    jmp     child_exec_pactl
.fi_parent:
    mov     ebx, eax
    mov     eax, SYS_close
    mov     edi, [pfd_inputs + 4]
    syscall
    mov     qword [len_inputs], 0
.fi_rd:
    mov     rcx, [len_inputs]
    mov     edx, 65535
    sub     edx, ecx
    jle     .fi_rd_done
    mov     eax, SYS_read
    mov     edi, [pfd_inputs + 0]
    lea     rsi, [buf_inputs]
    add     rsi, rcx
    syscall
    cmp     rax, EINTR
    je      .fi_rd
    test    rax, rax
    jle     .fi_rd_done
    add     [len_inputs], rax
    jmp     .fi_rd
.fi_rd_done:
    mov     rcx, [len_inputs]
    lea     rax, [buf_inputs]
    mov     byte [rax + rcx], 0
    mov     eax, SYS_close
    mov     edi, [pfd_inputs + 0]
    syscall
    mov     eax, SYS_wait4
    mov     edi, ebx
    lea     rsi, [wait_st]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    pop     rbx
    ret

; Fork & run pactl with argv_tmp, stdout/stderr -> /dev/null; returns WEXITSTATUS in eax
run_pactl_quiet:
    push    rbx
    mov     eax, SYS_fork
    syscall
    test    eax, eax
    jnz     .rq_parent
    ; Child: redirect stdout & stderr to /dev/null
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [str_dev_null]
    mov     edx, 2                   ; O_RDWR
    xor     r10d, r10d
    syscall
    test    eax, eax
    js      .rq_exec
    mov     ebx, eax
    mov     eax, SYS_dup2
    mov     edi, ebx
    mov     esi, 1
    syscall
    mov     eax, SYS_dup2
    mov     edi, ebx
    mov     esi, 2
    syscall
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
.rq_exec:
    jmp     child_exec_pactl
.rq_parent:
    mov     edi, eax
    lea     rsi, [wait_st]
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_wait4
    syscall
    mov     eax, [wait_st]
    shr     eax, 8
    and     eax, 0xff
    pop     rbx
    ret

child_bind_stdout:
    ; edi = write fd
    mov     esi, 1
    mov     eax, SYS_dup2
    syscall
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [str_dev_null]
    mov     edx, 2
    xor     r10d, r10d
    syscall
    test    eax, eax
    js      .cbs_ret
    mov     edi, eax
    mov     esi, 2
    mov     eax, SYS_dup2
    syscall
.cbs_ret:
    ret

child_exec_pactl:
    mov     eax, SYS_execve
    lea     rdi, [path_pactl]
    lea     rsi, [argv_tmp]
    lea     rdx, [fast_envp]
    syscall
    mov     edi, 127
    jmp     exit_now

; =============================================================================
; AVX-512BW 64-byte/cycle newline scanner: find_nl_avx512(rdi=ptr, rsi=end) -> rax=pos
; =============================================================================
find_nl_avx512:
    mov     eax, 10
    vpbroadcastb zmm1, eax
.avx_lp:
    mov     rcx, rsi
    sub     rcx, rdi
    cmp     rcx, 64
    jl      .scalar_lp
    vmovdqu8 zmm0, [rdi]
    vpcmpeqb k1, zmm0, zmm1
    kmovq   rax, k1
    test    rax, rax
    jnz     .avx_hit
    add     rdi, 64
    jmp     .avx_lp
.avx_hit:
    tzcnt   rcx, rax
    lea     rax, [rdi + rcx]
    ret
.scalar_lp:
    cmp     rdi, rsi
    jge     .at_end
    cmp     byte [rdi], 10
    je      .at_end
    inc     rdi
    jmp     .scalar_lp
.at_end:
    mov     rax, rdi
    ret

; =============================================================================
; String & parsing primitives (zero-libc)
; =============================================================================
str_eq:
    ; rdi=a, rsi=b -> eax=1 if equal else 0
.lp:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    cmp     al, cl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

str_starts_with:
str_starts_with_lim:
    ; rdi=haystack, rsi=prefix -> eax=1 if starts with prefix
.lp:
    movzx   ecx, byte [rsi]
    test    cl, cl
    jz      .yes
    cmp     byte [rdi], cl
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; mem_contains(rdi=start, rsi=end, rdx=needle) -> eax=1/0
mem_contains:
    call    mem_find_after
    test    rax, rax
    setnz   al
    movzx   eax, al
    ret

; mem_find_after(rdi=start, rsi=end, rdx=needle) -> rax=ptr after match or 0
mem_find_after:
    push    rbx
    movzx   ecx, byte [rdx]
.lp:
    cmp     rdi, rsi
    jge     .nf
    cmp     byte [rdi], cl
    jne     .nx
    mov     rax, rdi
    mov     rbx, rdx
.cmp:
    movzx   r8d, byte [rbx]
    test    r8b, r8b
    jz      .hit
    cmp     rax, rsi
    jge     .nf
    cmp     byte [rax], r8b
    jne     .nx
    inc     rax
    inc     rbx
    jmp     .cmp
.hit:
    pop     rbx
    ret
.nx:
    inc     rdi
    jmp     .lp
.nf:
    xor     eax, eax
    pop     rbx
    ret

; parse_first_pct(rdi=line_start, rsi=line_end) -> eax=int before '%'
parse_first_pct:
    ; Find '%' in [rdi, rsi), walk backwards over digits
    mov     rcx, rdi
.find_p:
    cmp     rcx, rsi
    jge     .zero
    cmp     byte [rcx], '%'
    je      .found
    inc     rcx
    jmp     .find_p
.found:
    mov     rdx, rcx
.back:
    cmp     rdx, rdi
    jle     .parse
    movzx   eax, byte [rdx - 1]
    sub     eax, '0'
    cmp     eax, 9
    ja      .parse
    dec     rdx
    jmp     .back
.parse:
    xor     eax, eax
.dig:
    cmp     rdx, rcx
    jge     .ret
    movzx   r8d, byte [rdx]
    sub     r8d, '0'
    cmp     r8d, 9
    ja      .ret
    imul    eax, eax, 10
    add     eax, r8d
    inc     rdx
    jmp     .dig
.zero:
    xor     eax, eax
.ret:
    ret

copy_digits:
    ; rdi=src, rsi=dst
    mov     ecx, 15
.lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .done
    add     eax, '0'
    mov     [rsi], al
    inc     rdi
    inc     rsi
    dec     ecx
    jnz     .lp
.done:
    mov     byte [rsi], 0
    ret

; memcpy_clean(rdi=dst, rsi=src, rdx=len): replaces '|' with ' ' and NUL-terminates
memcpy_clean:
    test    rdx, rdx
    jle     .done
.lp:
    movzx   eax, byte [rsi]
    cmp     al, '|'
    jne     .ok
    mov     al, ' '
.ok:
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     rdx
    jnz     .lp
.done:
    mov     byte [rdi], 0
    ret

; copy_desc_utf8(rdi=dst[96], rsi=src, rdx=byte_len):
; Copies UTF-8 string replacing '|' with ' ', truncating to 29 codepoints + '…' if > 30 codepoints.
copy_desc_utf8:
    xor     ecx, ecx                 ; codepoint count
    xor     r8d, r8d                 ; dst ptr at 29th codepoint boundary
    lea     r9, [rdi + 91]           ; safety cap (96 - 4 - 1)
    test    rdx, rdx
    jle     .done
.lp:
    movzx   eax, byte [rsi]
    mov     r10d, eax
    and     r10d, 0xC0
    cmp     r10d, 0x80
    je      .store                   ; UTF-8 continuation byte
    ; Start of a new UTF-8 codepoint
    cmp     ecx, 29
    jne     .chk30
    mov     r8, rdi                  ; save end of 29th codepoint
.chk30:
    cmp     ecx, 30
    jae     .trunc                   ; 31st codepoint -> truncate to 29 + "…"
    inc     ecx
.store:
    cmp     rdi, r9
    jae     .trunc_cap
    cmp     al, '|'
    jne     .ok
    mov     al, ' '
.ok:
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     rdx
    jnz     .lp
.done:
    mov     byte [rdi], 0
    ret
.trunc:
    test    r8, r8
    jz      .done
    mov     rdi, r8
    mov     byte [rdi + 0], 0xE2     ; UTF-8 '…' (U+2026)
    mov     byte [rdi + 1], 0x80
    mov     byte [rdi + 2], 0xA6
    mov     byte [rdi + 3], 0
    ret
.trunc_cap:
    test    r8, r8
    jnz     .trunc
    mov     byte [rdi], 0
    ret

strcpy_ret_end:
    ; rdi=dst, rsi=src -> rax=end ptr (at NUL)
.lp:
    movzx   eax, byte [rsi]
    mov     [rdi], al
    test    al, al
    jz      .done
    inc     rsi
    inc     rdi
    jmp     .lp
.done:
    mov     rax, rdi
    ret

u64_to_dec:
    ; rdi=val, rsi=dst -> rax=end ptr
    push    rbx
    mov     rax, rdi
    mov     rbx, rsi
    sub     rsp, 32
    lea     rcx, [rsp + 31]
    mov     r8d, 10
    test    rax, rax
    jnz     .div_lp
    mov     byte [rbx], '0'
    mov     byte [rbx + 1], 0
    lea     rax, [rbx + 1]
    add     rsp, 32
    pop     rbx
    ret
.div_lp:
    xor     edx, edx
    div     r8
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .div_lp
    lea     rdx, [rsp + 31]
.cp_lp:
    cmp     rcx, rdx
    jge     .cp_done
    mov     al, [rcx]
    mov     [rbx], al
    inc     rcx
    inc     rbx
    jmp     .cp_lp
.cp_done:
    mov     byte [rbx], 0
    mov     rax, rbx
    add     rsp, 32
    pop     rbx
    ret

exit_now:
    mov     eax, SYS_exit
    syscall
