; asm-llm-launch: Zero-libc x86-64 + AVX-512BW NASM drop-in replacement for ~/.local/bin/llm-launch
; Preserves CLI: menu|bonsai|nanbeige|q6|qwen4|open|stop|status

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_poll        7
%define SYS_nanosleep   35
%define SYS_socket      41
%define SYS_connect     42
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_kill        62
%define SYS_mkdir       83
%define SYS_unlink      87
%define SYS_setsid      112
%define SYS_getpid      110
%define SYS_dup2        33
%define SYS_getdents64  217
%define SYS_openat      257
%define SYS_pipe2       293

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_WRONLY        1
%define O_CREAT         64
%define O_TRUNC         512
%define O_DIRECTORY     0x10000
%define O_CLOEXEC       0x80000

%define AF_INET         2
%define SOCK_STREAM     1
%define SOCK_NONBLOCK   0x800
%define POLLOUT         4

%define SIGKILL         9
%define SIGTERM         15

%define MAX_ENV         256
%define CMDLINE_CAP     4096
%define DIR_BUF_SIZE    8192

section .rodata
    bmoe_root:          db "/home/erolox/bmoe-7840hs", 0
    log_file:           db "/home/erolox/bmoe-7840hs/server.log", 0
    url_str:            db "http://127.0.0.1:8765", 0
    dev_null:           db "/dev/null", 0
    proc_path:          db "/proc", 0

    script_bonsai:      db "/home/erolox/bmoe-7840hs/start-bonsai.sh", 0
    script_puli:        db "/home/erolox/bmoe-7840hs/start-puli.sh", 0
    script_nanbeige:    db "/home/erolox/bmoe-7840hs/start-nanbeige.sh", 0
    script_qwen4:       db "/home/erolox/bmoe-7840hs/start-qwen4.sh", 0
    extra_env_q6:       db "BMOE_MODEL=/home/erolox/models/Nanbeige4.3-3B-Q6_K.gguf", 0

    name_bonsai:        db "Bonsai-780M 27B", 0
    name_puli:          db "Loyal Puli 30B (780M)", 0
    name_nanbeige:      db "Nanbeige 4.3 3B (IQ4_NL)", 0
    name_q6:            db "Nanbeige 4.3 3B (Q6_K)", 0
    name_qwen4:         db "Qwen4 35B-A3B MoE", 0

    env_xdg_runtime:    db "XDG_RUNTIME_DIR=", 0
    env_home:           db "HOME=", 0
    env_no_open:        db "LLM_NO_OPEN=", 0
    default_runtime:    db "/tmp", 0
    default_home:       db "/home/erolox", 0
    sub_local_llm:      db "/local-llm", 0
    sub_server_pid:     db "/server.pid", 0
    sub_model_name:     db "/model.name", 0
    sub_asm_menu:       db "/.local/bin/asm-menu", 0

    bin_notify:         db "/usr/bin/notify-send", 0
    bin_xdg_open:       db "/usr/bin/xdg-open", 0
    arg_dash_a:         db "-a", 0
    arg_app_name:       db "Local LLM", 0
    arg_dash_p:         db "-p", 0

    cmd_menu:           db "menu", 0
    cmd_bonsai:         db "bonsai", 0
    cmd_puli:           db "puli", 0
    cmd_nanbeige:       db "nanbeige", 0
    cmd_q6:             db "q6", 0
    cmd_qwen4:          db "qwen4", 0
    cmd_open:           db "open", 0
    cmd_stop:           db "stop", 0
    cmd_status:         db "status", 0

    str_running:        db "running", 10, 0
    str_stopped:        db "stopped", 10, 0
    str_stopped_cap:    db "Stopped", 10, 0
    str_usage:          db "Usage: llm-launch [menu|bonsai|puli|nanbeige|q6|qwen4|open|stop|status]", 10, 0
    str_prompt_pre:     db "LLM [", 0
    str_prompt_suf:     db "] > ", 0

    str_notify_start_p: db "Запуск ", 0
    str_notify_start_s: db "...", 0
    str_notify_start_b: db "Поднимаю сервер на http://127.0.0.1:8765", 0
    str_notify_done_p:  db "Готово: ", 0
    str_notify_done_b:  db "Открываю http://127.0.0.1:8765", 0
    str_notify_err_p:   db "Ошибка запуска ", 0
    str_notify_err_b:   db "Смотри /home/erolox/bmoe-7840hs/server.log", 0
    str_notify_stop_t:  db "LLM-сервер остановлен", 0
    str_notify_stop_b:  db "RAM и VRAM освобождены", 0

    menu_items:
        db "[BONSAI] Bonsai-780M 27B (Свой движок | 68 pp / 12.7 tg | 370 KB)", 10
        db "[PULI]   Loyal Puli 30B (Свой движок | 11 pp / 10.0 tg | O(1) KV)", 10
        db "[FAST]   Nanbeige 4.3 3B (IQ4_NL | ROCm0 + WMMA | 194 tok/s)", 10
        db "[HQ]     Nanbeige 4.3 3B (Q6_K   | ROCm0 + WMMA | Качество)", 10
        db "[MOE]    Qwen4 35B-A3B MoE (IQ3_XXS | Zen4 AVX-512)", 10
        db "[WEB]    Открыть WebUI (http://127.0.0.1:8765)", 10
        db "[STOP]   Остановить сервер (освободить RAM/VRAM)", 10
    menu_items_len equ $ - menu_items

    pat_bmoe:           db "bmoe-server", 0
    pat_llama:          db "llama-server", 0
    pat_bonsai:         db "bonsai-780m", 0
    pat_puli:           db "puli-780m", 0
    pat_port:           db "--port 8765", 0
    pat_port_nul:       db "--port", 0

    key_bonsai:         db "BONSAI", 0
    key_puli:           db "PULI", 0
    key_iq4:            db "IQ4_NL", 0
    key_q6:             db "Q6_K", 0
    key_qwen4:          db "Qwen4", 0
    key_webui:          db "WebUI", 0
    key_stop:           db "Остановить", 0

    http_probe_1:       db "GET / HTTP/1.0", 13, 10, "Host: 127.0.0.1:8765", 13, 10, 13, 10
    http_probe_1_len equ $ - http_probe_1
    http_probe_2:       db "GET /v1/models HTTP/1.0", 13, 10, "Host: 127.0.0.1:8765", 13, 10, 13, 10
    http_probe_2_len equ $ - http_probe_2

    str_cmdline_sfx:    db "/cmdline", 0
    str_proc_pfx:       db "/proc/", 0

    ; sockaddr_in for 127.0.0.1:8765 (port 0x223D -> network order 0x3D22)
    align 4
    sockaddr_llm:
        dw AF_INET
        dw 0x3D22               ; htons(8765)
        db 127, 0, 0, 1
        dq 0

    ts_200ms:
        dq 0
        dq 200000000

    ts_250ms:
        dq 0
        dq 250000000

section .bss
    alignb 64
    cmdline_buf:        resb CMDLINE_CAP + 64
    dir_buf:            resb DIR_BUF_SIZE
    state_dir:          resb 512
    pid_file:           resb 560
    model_file:         resb 560
    home_dir:           resb 512
    asm_menu_path:      resb 560
    small_buf:          resb 512
    prompt_buf:         resb 560
    choice_buf:         resb 512
    notify_title_buf:   resb 256
    proc_cmd_path:      resb 64
    pid_str_buf:        resb 32
    http_resp_buf:      resb 512
    envp_save:          resq 1
    no_open_flag:       resb 1
    alignb 8
    child_envp:         resq MAX_ENV
    child_argv:         resq 8
    pollfd_buf:         resb 8
    match_pids:         resq 64
    match_count:        resq 1
    own_pid:            resq 1

section .text
    global _start

; ---------------------------------------------------------------------------
; String helpers
; ---------------------------------------------------------------------------
strlen:
    xor rax, rax
.l: cmp byte [rdi + rax], 0
    je .d
    inc rax
    jmp .l
.d: ret

streq:
    xor rcx, rcx
.l: mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp al, dl
    jne .ne
    test al, al
    jz .eq
    inc rcx
    jmp .l
.eq: xor eax, eax
    ret
.ne: mov eax, 1
    ret

; rdi = dst, rsi = src -> rdi = end ptr (pointing at trailing NUL)
stpcpy:
.l: mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .d
    inc rdi
    inc rsi
    jmp .l
.d: ret

; rdi = haystack, rsi = hlen, rdx = needle (NUL-terminated) -> rax = 1 if found else 0
; Uses AVX-512BW to scan 64 bytes at a time for needle[0]
memstr_avx512:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi            ; haystack
    mov r13, rsi            ; hlen
    mov r14, rdx            ; needle

    mov rdi, r14
    call strlen
    mov r15, rax            ; nlen
    test r15, r15
    jz .found
    cmp r13, r15
    jb .not_found

    mov rbx, r13
    sub rbx, r15
    inc rbx                 ; number of valid start positions

    movzx eax, byte [r14]
    vpbroadcastb zmm0, eax  ; broadcast needle[0]

    xor rcx, rcx            ; offset
.vec_loop:
    mov rax, rbx
    sub rax, rcx
    cmp rax, 64
    jb .tail

    vpcmpeqb k1, zmm0, [r12 + rcx]
    kmovq rax, k1
    test rax, rax
    jz .vec_next
.bit_loop:
    tzcnt rdx, rax
    lea rdi, [r12 + rcx]
    add rdi, rdx            ; candidate ptr
    ; verify rest of needle
    mov r8, 1
.cmp_loop:
    cmp r8, r15
    jae .found
    mov r9b, [rdi + r8]
    cmp r9b, [r14 + r8]
    jne .bit_next
    inc r8
    jmp .cmp_loop
.bit_next:
    blsr rax, rax
    jnz .bit_loop
.vec_next:
    add rcx, 64
    jmp .vec_loop

.tail:
    cmp rcx, rbx
    jae .not_found
    mov al, [r12 + rcx]
    cmp al, [r14]
    jne .tail_next
    lea rdi, [r12 + rcx]
    mov r8, 1
.tcmp:
    cmp r8, r15
    jae .found
    mov r9b, [rdi + r8]
    cmp r9b, [r14 + r8]
    jne .tail_next
    inc r8
    jmp .tcmp
.tail_next:
    inc rcx
    jmp .tail

.found:
    mov eax, 1
    jmp .out
.not_found:
    xor eax, eax
.out:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi = s, rsi = prefix -> rax = pointer after prefix, or 0
starts_with:
    xor rcx, rcx
.l: mov dl, [rsi + rcx]
    test dl, dl
    jz .yes
    cmp dl, [rdi + rcx]
    jne .no
    inc rcx
    jmp .l
.yes:
    lea rax, [rdi + rcx]
    ret
.no:
    xor eax, eax
    ret

; rdi = key ("FOO=") -> rax = value ptr or 0
getenv_val:
    push rbx
    mov rbx, [envp_save]
    mov r8, rdi
.l: mov rdi, [rbx]
    test rdi, rdi
    jz .none
    mov rsi, r8
    call starts_with
    test rax, rax
    jnz .ret
    add rbx, 8
    jmp .l
.none:
    xor eax, eax
.ret:
    pop rbx
    ret

; rdi = buf, rsi = len -> rax = parsed positive int or 0
parse_uint:
    xor rax, rax
    xor rcx, rcx
    xor r8d, r8d            ; saw digit
.skip_ws:
    cmp rcx, rsi
    jae .done
    movzx edx, byte [rdi + rcx]
    cmp dl, ' '
    je .ws
    cmp dl, 9
    je .ws
    cmp dl, 10
    je .ws
    cmp dl, 13
    je .ws
    jmp .digits
.ws:
    inc rcx
    jmp .skip_ws
.digits:
    cmp rcx, rsi
    jae .done
    movzx edx, byte [rdi + rcx]
    sub dl, '0'
    cmp dl, 9
    ja .done
    mov r8d, 1
    imul rax, rax, 10
    movzx edx, dl
    add rax, rdx
    inc rcx
    jmp .digits
.done:
    test r8d, r8d
    jnz .ok
    xor eax, eax
.ok:
    ret

; rax = unsigned int, rdi = buf -> writes ASCII digits + NUL, returns len in rax
fmt_uint:
    push rbx
    mov rbx, rdi
    sub rsp, 32
    lea rcx, [rsp + 31]
    mov byte [rcx], 0
    mov r8, 10
    test rax, rax
    jnz .loop
    dec rcx
    mov byte [rcx], '0'
    jmp .copy
.loop:
    test rax, rax
    jz .copy
    xor rdx, rdx
    div r8
    add dl, '0'
    dec rcx
    mov [rcx], dl
    jmp .loop
.copy:
    xor rax, rax
.cp:
    mov dl, [rcx + rax]
    mov [rbx + rax], dl
    test dl, dl
    jz .done
    inc rax
    jmp .cp
.done:
    add rsp, 32
    pop rbx
    ret

; rdi = path, rsi = buf, rdx = cap -> rax = bytes read (or <0)
read_file_all:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx

    mov eax, SYS_openat
    mov rsi, rdi
    mov rdi, AT_FDCWD
    xor edx, edx            ; O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .err
    mov rbx, rax            ; fd

    xor r8, r8              ; total
.rloop:
    mov rdx, r13
    sub rdx, r8
    jz .close
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [r12 + r8]
    syscall
    test rax, rax
    jle .close
    add r8, rax
    jmp .rloop
.close:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov rax, r8
    jmp .out
.err:
    mov rax, -1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; rdi = path, rsi = data, rdx = len -> rax = 0 ok / -1 err
write_file_all:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx

    mov eax, SYS_openat
    mov rsi, rdi
    mov rdi, AT_FDCWD
    mov edx, O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, 0644o
    syscall
    test rax, rax
    js .err
    mov rbx, rax

    xor r8, r8
.wloop:
    cmp r8, r13
    jae .close_ok
    mov eax, SYS_write
    mov rdi, rbx
    lea rsi, [r12 + r8]
    mov rdx, r13
    sub rdx, r8
    syscall
    test rax, rax
    jle .close_err
    add r8, rax
    jmp .wloop
.close_ok:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    xor eax, eax
    jmp .out
.close_err:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.err:
    mov rax, -1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; fd in rdi, buf in rsi, len in rdx
write_fd_all:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
    xor r8, r8
.l: cmp r8, r13
    jae .ok
    mov eax, SYS_write
    mov rdi, rbx
    lea rsi, [r12 + r8]
    mov rdx, r13
    sub rdx, r8
    syscall
    test rax, rax
    jle .ok
    add r8, rax
    jmp .l
.ok:
    pop r13
    pop r12
    pop rbx
    ret

print_cstr:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 1
    jmp write_fd_all

print_err_cstr:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 2
    jmp write_fd_all

; ---------------------------------------------------------------------------
; /proc AVX-512BW scanner for (bmoe-server|llama-server|bonsai-780m).*--port 8765
; Populates match_pids[0..match_count-1], returns match_count in rax.
; ---------------------------------------------------------------------------
scan_proc_llm:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [match_count], 0

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [proc_path]
    mov edx, O_RDONLY | O_DIRECTORY | O_CLOEXEC
    xor r10d, r10d
    syscall
    test rax, rax
    js .done_zero
    mov r12, rax            ; dir fd

.dent_loop:
    mov eax, SYS_getdents64
    mov rdi, r12
    lea rsi, [dir_buf]
    mov edx, DIR_BUF_SIZE
    syscall
    test rax, rax
    jle .close_dir
    mov r13, rax            ; bytes read
    xor r14, r14            ; offset

.entry_loop:
    cmp r14, r13
    jae .dent_loop
    lea rbx, [dir_buf + r14]
    movzx r15d, word [rbx + 16]     ; d_reclen
    lea rdi, [rbx + 19]             ; d_name

    ; Check first byte is digit
    movzx eax, byte [rdi]
    sub al, '0'
    cmp al, 9
    ja .next_entry

    ; Verify entire d_name is digits and parse pid
    xor rax, rax
    xor rcx, rcx
.pid_chk:
    movzx edx, byte [rdi + rcx]
    test dl, dl
    jz .pid_ok
    sub dl, '0'
    cmp dl, 9
    ja .next_entry
    imul rax, rax, 10
    movzx edx, dl
    add rax, rdx
    inc rcx
    jmp .pid_chk
.pid_ok:
    test rax, rax
    jz .next_entry
    cmp rax, [own_pid]
    je .next_entry
    push rax                ; save candidate pid

    ; Build /proc/<pid>/cmdline
    lea rdi, [proc_cmd_path]
    lea rsi, [str_proc_pfx]
    call stpcpy
    lea rsi, [rbx + 19]
    call stpcpy
    lea rsi, [str_cmdline_sfx]
    call stpcpy

    ; Read cmdline
    lea rdi, [proc_cmd_path]
    lea rsi, [cmdline_buf]
    mov rdx, CMDLINE_CAP
    call read_file_all
    pop r8                  ; r8 = candidate pid
    test rax, rax
    jle .next_entry

    ; Replace NUL bytes with spaces (matching pgrep -f)
    mov rcx, rax
    push rax                ; save len
    xor r9, r9
.nul_rep:
    cmp r9, rcx
    jae .nul_done
    cmp byte [cmdline_buf + r9], 0
    jne .nr_n
    mov byte [cmdline_buf + r9], ' '
.nr_n:
    inc r9
    jmp .nul_rep
.nul_done:
    pop r9                  ; r9 = cmdline len
    mov byte [cmdline_buf + r9], 0

    ; Check --port 8765 first (rare in random processes, fast reject via AVX-512BW)
    lea rdi, [cmdline_buf]
    mov rsi, r9
    lea rdx, [pat_port]
    push r8
    push r9
    call memstr_avx512
    pop r9
    pop r8
    test eax, eax
    jz .next_entry

    ; Check server names
    lea rdi, [cmdline_buf]
    mov rsi, r9
    lea rdx, [pat_bmoe]
    push r8
    push r9
    call memstr_avx512
    pop r9
    pop r8
    test eax, eax
    jnz .matched

    lea rdi, [cmdline_buf]
    mov rsi, r9
    lea rdx, [pat_llama]
    push r8
    push r9
    call memstr_avx512
    pop r9
    pop r8
    test eax, eax
    jnz .matched

    lea rdi, [cmdline_buf]
    mov rsi, r9
    lea rdx, [pat_bonsai]
    push r8
    push r9
    call memstr_avx512
    pop r9
    pop r8
    test eax, eax
    jnz .matched

    lea rdi, [cmdline_buf]
    mov rsi, r9
    lea rdx, [pat_puli]
    push r8
    push r9
    call memstr_avx512
    pop r9
    pop r8
    test eax, eax
    jz .next_entry

.matched:
    mov rax, [match_count]
    cmp rax, 64
    jae .next_entry
    mov [match_pids + rax * 8], r8
    inc rax
    mov [match_count], rax

.next_entry:
    add r14, r15
    jmp .entry_loop

.close_dir:
    mov eax, SYS_close
    mov rdi, r12
    syscall
    mov rax, [match_count]
    jmp .out
.done_zero:
    xor eax, eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Returns 1 if server running, 0 if not
; Never trust raw pid_file (PID reuse after reboot can match niri/other apps!)
is_running:
    call scan_proc_llm
    test rax, rax
    jnz .yes
    xor eax, eax
    ret
.yes:
    mov eax, 1
    ret

; ---------------------------------------------------------------------------
; Notifications & detached xdg-open
; ---------------------------------------------------------------------------
; rdi = title, rsi = body
notify:
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi

    mov eax, SYS_fork
    syscall
    test rax, rax
    js .done
    jz .child
    jmp .done               ; fire-and-forget
.child:
    mov eax, SYS_setsid
    syscall
    ; redirect stdin/out/err to /dev/null
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    mov edx, O_WRONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .exec
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    xor esi, esi
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 1
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.exec:
    lea rax, [bin_notify]
    mov [child_argv + 0], rax
    lea rax, [arg_dash_a]
    mov [child_argv + 8], rax
    lea rax, [arg_app_name]
    mov [child_argv + 16], rax
    mov [child_argv + 24], r12
    mov [child_argv + 32], r13
    mov qword [child_argv + 40], 0
    mov eax, SYS_execve
    lea rdi, [bin_notify]
    lea rsi, [child_argv]
    mov rdx, [envp_save]
    syscall
    mov eax, SYS_exit
    xor edi, edi
    syscall
.done:
    pop r13
    pop r12
    ret

open_url:
    mov eax, SYS_fork
    syscall
    test rax, rax
    js .done
    jz .child
    jmp .done
.child:
    mov eax, SYS_setsid
    syscall
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    mov edx, O_WRONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .exec
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    xor esi, esi
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 1
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.exec:
    lea rax, [bin_xdg_open]
    mov [child_argv + 0], rax
    lea rax, [url_str]
    mov [child_argv + 8], rax
    mov qword [child_argv + 16], 0
    mov eax, SYS_execve
    lea rdi, [bin_xdg_open]
    lea rsi, [child_argv]
    mov rdx, [envp_save]
    syscall
    mov eax, SYS_exit
    xor edi, edi
    syscall
.done:
    ret

; ---------------------------------------------------------------------------
; stop_server (safe: only kills verified LLM server PIDs via scan_proc_llm!)
; ---------------------------------------------------------------------------
stop_server:
    push rbx
    ; 1. Clean up stale pid/model files (NEVER blindly kill raw PID from file!)
    mov eax, SYS_unlink
    lea rdi, [pid_file]
    syscall
    mov eax, SYS_unlink
    lea rdi, [model_file]
    syscall

    ; 2. Kill all verified LLM server processes (--port 8765 + server binary)
    call scan_proc_llm
    mov rcx, rax
    xor rbx, rbx
.kloop:
    cmp rbx, rcx
    jae .wait_loop_init
    mov rdi, [match_pids + rbx * 8]
    mov esi, SIGTERM
    mov eax, SYS_kill
    syscall
    inc rbx
    jmp .kloop

.wait_loop_init:
    mov rbx, 10
.wloop:
    test rbx, rbx
    jz .force_kill
    call scan_proc_llm
    test rax, rax
    jz .done
    mov eax, SYS_nanosleep
    lea rdi, [ts_200ms]
    xor esi, esi
    syscall
    dec rbx
    jmp .wloop

.force_kill:
    ; Escalate to SIGKILL for any verified LLM server still holding VRAM
    call scan_proc_llm
    mov rcx, rax
    test rcx, rcx
    jz .done
    xor rbx, rbx
.k9loop:
    cmp rbx, rcx
    jae .wait9_init
    mov rdi, [match_pids + rbx * 8]
    mov esi, SIGKILL
    mov eax, SYS_kill
    syscall
    inc rbx
    jmp .k9loop
.wait9_init:
    mov rbx, 5
.w9loop:
    test rbx, rbx
    jz .done
    call scan_proc_llm
    test rax, rax
    jz .done
    mov eax, SYS_nanosleep
    lea rdi, [ts_200ms]
    xor esi, esi
    syscall
    dec rbx
    jmp .w9loop
.done:
    pop rbx
    ret

; ---------------------------------------------------------------------------
; TCP HTTP probe to 127.0.0.1:8765
; rdi = req_ptr, rsi = req_len -> rax = 1 if HTTP 2xx/3xx else 0
; ---------------------------------------------------------------------------
http_probe:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi

    mov eax, SYS_socket
    mov edi, AF_INET
    mov esi, SOCK_STREAM | SOCK_NONBLOCK | O_CLOEXEC
    xor edx, edx
    syscall
    test rax, rax
    js .fail
    mov rbx, rax

    mov eax, SYS_connect
    mov rdi, rbx
    lea rsi, [sockaddr_llm]
    mov edx, 16
    syscall
    test rax, rax
    jz .send
    cmp rax, -115           ; -EINPROGRESS
    jne .close_fail

    ; poll for POLLOUT up to 1000ms
    mov [pollfd_buf + 0], ebx
    mov word [pollfd_buf + 4], POLLOUT
    mov word [pollfd_buf + 6], 0
    mov eax, SYS_poll
    lea rdi, [pollfd_buf]
    mov esi, 1
    mov edx, 1000
    syscall
    test rax, rax
    jle .close_fail

.send:
    mov eax, SYS_write
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    syscall
    test rax, rax
    jle .close_fail

    ; poll for POLLIN up to 1000ms
    mov [pollfd_buf + 0], ebx
    mov word [pollfd_buf + 4], 1    ; POLLIN
    mov word [pollfd_buf + 6], 0
    mov eax, SYS_poll
    lea rdi, [pollfd_buf]
    mov esi, 1
    mov edx, 1000
    syscall
    test rax, rax
    jle .close_fail

    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [http_resp_buf]
    mov edx, 64
    syscall
    cmp rax, 12
    jb .close_fail

    ; Check "HTTP/1.x 2" or "HTTP/1.x 3"
    mov al, [http_resp_buf + 9]
    cmp al, '2'
    je .ok
    cmp al, '3'
    je .ok
.close_fail:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.fail:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret
.ok:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov eax, 1
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; start_profile(rdi=name, rsi=script, rdx=extra_env_or_0)
; ---------------------------------------------------------------------------
start_profile:
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi            ; name
    mov r13, rsi            ; script
    mov r14, rdx            ; extra_env or 0

    call stop_server

    ; notify("Запуск <name>...", "Поднимаю сервер на http://127.0.0.1:8765")
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_start_p]
    call stpcpy
    mov rsi, r12
    call stpcpy
    lea rsi, [str_notify_start_s]
    call stpcpy
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_start_b]
    call notify

    ; Fork daemon child
    mov eax, SYS_fork
    syscall
    test rax, rax
    js .fail_notify
    jnz .parent

    ; Child: setsid, redirect stdin<-/dev/null, stdout/err->LOG_FILE
    mov eax, SYS_setsid
    syscall

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    xor edx, edx            ; O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .skip_in
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    xor esi, esi
    syscall
    cmp rbx, 2
    jbe .skip_in
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.skip_in:
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [log_file]
    mov edx, O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, 0644o
    syscall
    test rax, rax
    js .skip_out
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 1
    syscall
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .skip_out
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.skip_out:
    ; Build envp (copy parent envp + optional extra_env)
    mov rbx, [envp_save]
    xor rcx, rcx
.ecopy:
    cmp rcx, MAX_ENV - 2
    jae .edone
    mov rax, [rbx + rcx * 8]
    test rax, rax
    jz .edone
    mov [child_envp + rcx * 8], rax
    inc rcx
    jmp .ecopy
.edone:
    test r14, r14
    jz .enull
    mov [child_envp + rcx * 8], r14
    inc rcx
.enull:
    mov qword [child_envp + rcx * 8], 0

    mov [child_argv + 0], r13
    mov qword [child_argv + 8], 0

    mov eax, SYS_execve
    mov rdi, r13
    lea rsi, [child_argv]
    lea rdx, [child_envp]
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

.parent:
    mov rbx, rax            ; child pid
    ; Write PID_FILE
    lea rdi, [pid_str_buf]
    mov rax, rbx
    call fmt_uint
    mov rdx, rax
    mov byte [pid_str_buf + rdx], 10
    inc rdx
    lea rdi, [pid_file]
    lea rsi, [pid_str_buf]
    call write_file_all

    ; Write MODEL_FILE
    mov rdi, r12
    call strlen
    mov rdx, rax
    lea rdi, [small_buf]
    mov rsi, r12
    call stpcpy
    mov byte [rdi], 10
    inc rdx
    lea rdi, [model_file]
    lea rsi, [small_buf]
    call write_file_all

    ; wait_ready 240
    mov rbx, 240
.wait_loop:
    test rbx, rbx
    jz .fail_notify
    call is_running
    test eax, eax
    jz .fail_notify
    lea rdi, [http_probe_1]
    mov rsi, http_probe_1_len
    call http_probe
    test eax, eax
    jnz .ready
    lea rdi, [http_probe_2]
    mov rsi, http_probe_2_len
    call http_probe
    test eax, eax
    jnz .ready
    mov eax, SYS_nanosleep
    lea rdi, [ts_250ms]
    xor esi, esi
    syscall
    dec rbx
    jmp .wait_loop

.ready:
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_done_p]
    call stpcpy
    mov rsi, r12
    call stpcpy
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_done_b]
    call notify

    cmp byte [no_open_flag], 1
    je .ok_exit
    call open_url
.ok_exit:
    xor eax, eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.fail_notify:
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_err_p]
    call stpcpy
    mov rsi, r12
    call stpcpy
    lea rdi, [notify_title_buf]
    lea rsi, [str_notify_err_b]
    call notify
    mov eax, 1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; cmd_status_fn: print current model name (or "running"/"stopped")
; ---------------------------------------------------------------------------
current_model_to_stdout:
    call is_running
    test eax, eax
    jz .stopped
    lea rdi, [model_file]
    lea rsi, [small_buf]
    mov rdx, 255
    call read_file_all
    test rax, rax
    jle .running_fallback
    ; Ensure trailing newline
    mov rdx, rax
    cmp byte [small_buf + rdx - 1], 10
    je .w
    mov byte [small_buf + rdx], 10
    inc rdx
.w: mov edi, 1
    lea rsi, [small_buf]
    jmp write_fd_all
.running_fallback:
    lea rdi, [str_running]
    jmp print_cstr
.stopped:
    lea rdi, [str_stopped]
    jmp print_cstr

; Write current model string (no trailing newline) into rdi, returns len in rax
current_model_raw:
    push r12
    mov r12, rdi
    call is_running
    test eax, eax
    jz .stopped
    lea rdi, [model_file]
    mov rsi, r12
    mov rdx, 255
    call read_file_all
    test rax, rax
    jle .running_fb
    ; strip trailing \n / \r
.strip:
    test rax, rax
    jz .running_fb
    mov dl, [r12 + rax - 1]
    cmp dl, 10
    je .dec
    cmp dl, 13
    je .dec
    jmp .nul
.dec:
    dec rax
    jmp .strip
.nul:
    mov byte [r12 + rax], 0
    pop r12
    ret
.running_fb:
    mov rdi, r12
    lea rsi, [str_running]
    call stpcpy
    mov byte [rdi - 1], 0
    sub rdi, r12
    dec rdi
    mov rax, rdi
    pop r12
    ret
.stopped:
    mov rdi, r12
    lea rsi, [str_stopped]
    call stpcpy
    mov byte [rdi - 1], 0
    sub rdi, r12
    dec rdi
    mov rax, rdi
    pop r12
    ret

; ---------------------------------------------------------------------------
; pick_menu: pipe2 + execve asm-menu
; ---------------------------------------------------------------------------
pick_menu:
    push rbx
    push r12
    push r13

    ; Build prompt: "LLM [<status>] > "
    lea rdi, [small_buf]
    call current_model_raw
    lea rdi, [prompt_buf]
    lea rsi, [str_prompt_pre]
    call stpcpy
    lea rsi, [small_buf]
    call stpcpy
    lea rsi, [str_prompt_suf]
    call stpcpy

    ; Create pipes: in_pipe[2] at rsp, out_pipe[2] at rsp+8
    sub rsp, 16
    mov eax, SYS_pipe2
    lea rdi, [rsp]
    xor esi, esi
    syscall
    test rax, rax
    js .menu_done
    mov eax, SYS_pipe2
    lea rdi, [rsp + 8]
    xor esi, esi
    syscall
    test rax, rax
    js .menu_done

    mov eax, SYS_fork
    syscall
    test rax, rax
    js .menu_done
    jnz .parent

    ; Child: stdin = in_pipe[0], stdout = out_pipe[1], stderr = /dev/null
    mov edi, [rsp + 4]
    mov eax, SYS_close
    syscall
    mov edi, [rsp + 8]
    mov eax, SYS_close
    syscall

    mov eax, SYS_dup2
    mov edi, [rsp + 0]
    xor esi, esi
    syscall
    mov eax, SYS_dup2
    mov edi, [rsp + 12]
    mov esi, 1
    syscall
    mov eax, SYS_close
    mov edi, [rsp + 0]
    syscall
    mov eax, SYS_close
    mov edi, [rsp + 12]
    syscall

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    mov edx, O_WRONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .do_exec
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .do_exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall

.do_exec:
    lea rax, [asm_menu_path]
    mov [child_argv + 0], rax
    lea rax, [arg_dash_p]
    mov [child_argv + 8], rax
    lea rax, [prompt_buf]
    mov [child_argv + 16], rax
    mov qword [child_argv + 24], 0

    mov eax, SYS_execve
    lea rdi, [asm_menu_path]
    lea rsi, [child_argv]
    mov rdx, [envp_save]
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

.parent:
    mov r12, rax            ; child pid
    mov eax, SYS_close
    mov edi, [rsp + 0]
    syscall
    mov eax, SYS_close
    mov edi, [rsp + 12]
    syscall

    ; Write menu items to in_pipe[1] and close
    mov edi, [rsp + 4]
    lea rsi, [menu_items]
    mov rdx, menu_items_len
    call write_fd_all
    mov eax, SYS_close
    mov edi, [rsp + 4]
    syscall

    ; Read choice from out_pipe[0]
    mov r13d, [rsp + 8]
    xor rbx, rbx
.rchoice:
    cmp rbx, 511
    jae .rchoice_done
    mov eax, SYS_read
    mov edi, r13d
    lea rsi, [choice_buf + rbx]
    mov edx, 511
    sub rdx, rbx
    syscall
    test rax, rax
    jle .rchoice_done
    add rbx, rax
    jmp .rchoice
.rchoice_done:
    mov byte [choice_buf + rbx], 0
    mov eax, SYS_close
    mov edi, r13d
    syscall

    ; wait4(child)
    sub rsp, 8
    mov eax, SYS_wait4
    mov rdi, r12
    mov rsi, rsp
    xor edx, edx
    xor r10d, r10d
    syscall
    add rsp, 8

    add rsp, 16

    test rbx, rbx
    jz .menu_ok

    ; Dispatch based on substring
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_bonsai]
    call memstr_avx512
    test eax, eax
    jz .chk_puli
    lea rdi, [name_bonsai]
    lea rsi, [script_bonsai]
    xor edx, edx
    call start_profile
    jmp .menu_ret
.chk_puli:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_puli]
    call memstr_avx512
    test eax, eax
    jz .chk_iq4
    lea rdi, [name_puli]
    lea rsi, [script_puli]
    xor edx, edx
    call start_profile
    jmp .menu_ret
.chk_iq4:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_iq4]
    call memstr_avx512
    test eax, eax
    jz .chk_q6
    lea rdi, [name_nanbeige]
    lea rsi, [script_nanbeige]
    xor edx, edx
    call start_profile
    jmp .menu_ret
.chk_q6:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_q6]
    call memstr_avx512
    test eax, eax
    jz .chk_qwen4
    lea rdi, [name_q6]
    lea rsi, [script_nanbeige]
    lea rdx, [extra_env_q6]
    call start_profile
    jmp .menu_ret
.chk_qwen4:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_qwen4]
    call memstr_avx512
    test eax, eax
    jz .chk_webui
    lea rdi, [name_qwen4]
    lea rsi, [script_qwen4]
    xor edx, edx
    call start_profile
    jmp .menu_ret
.chk_webui:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_webui]
    call memstr_avx512
    test eax, eax
    jz .chk_stop
    call open_url
    jmp .menu_ok
.chk_stop:
    lea rdi, [choice_buf]
    mov rsi, rbx
    lea rdx, [key_stop]
    call memstr_avx512
    test eax, eax
    jz .menu_ok
    call stop_server
    lea rdi, [str_notify_stop_t]
    lea rsi, [str_notify_stop_b]
    call notify
.menu_ok:
    xor eax, eax
.menu_ret:
    pop r13
    pop r12
    pop rbx
    ret
.menu_done:
    add rsp, 16
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; _start
; ---------------------------------------------------------------------------
_start:
    mov r12, [rsp]          ; argc
    lea r13, [rsp + 8]      ; argv
    lea r14, [r13 + r12 * 8 + 8] ; envp
    mov [envp_save], r14

    mov eax, SYS_getpid
    syscall
    mov [own_pid], rax

    ; Build STATE_DIR, PID_FILE, MODEL_FILE
    lea rdi, [env_xdg_runtime]
    call getenv_val
    test rax, rax
    jz .use_tmp
    cmp byte [rax], 0
    jne .got_rt
.use_tmp:
    lea rax, [default_runtime]
.got_rt:
    lea rdi, [state_dir]
    mov rsi, rax
    call stpcpy
    lea rsi, [sub_local_llm]
    call stpcpy

    ; mkdir -p STATE_DIR (ignore errors like EEXIST)
    mov eax, SYS_mkdir
    lea rdi, [state_dir]
    mov esi, 0755o
    syscall

    lea rdi, [pid_file]
    lea rsi, [state_dir]
    call stpcpy
    lea rsi, [sub_server_pid]
    call stpcpy

    lea rdi, [model_file]
    lea rsi, [state_dir]
    call stpcpy
    lea rsi, [sub_model_name]
    call stpcpy

    ; Build HOME + asm-menu path
    lea rdi, [env_home]
    call getenv_val
    test rax, rax
    jz .use_def_home
    cmp byte [rax], 0
    jne .got_home
.use_def_home:
    lea rax, [default_home]
.got_home:
    lea rdi, [home_dir]
    mov rsi, rax
    call stpcpy
    lea rdi, [asm_menu_path]
    lea rsi, [home_dir]
    call stpcpy
    lea rsi, [sub_asm_menu]
    call stpcpy

    ; LLM_NO_OPEN
    lea rdi, [env_no_open]
    call getenv_val
    test rax, rax
    jz .no_open_0
    cmp byte [rax], '1'
    jne .no_open_0
    mov byte [no_open_flag], 1
.no_open_0:

    ; Dispatch argv[1] (default "menu")
    cmp r12, 2
    jl .do_menu
    mov r15, [r13 + 8]      ; argv[1]

    mov rdi, r15
    lea rsi, [cmd_status]
    call streq
    test eax, eax
    jz .do_status

    mov rdi, r15
    lea rsi, [cmd_menu]
    call streq
    test eax, eax
    jz .do_menu

    mov rdi, r15
    lea rsi, [cmd_bonsai]
    call streq
    test eax, eax
    jz .do_bonsai

    mov rdi, r15
    lea rsi, [cmd_puli]
    call streq
    test eax, eax
    jz .do_puli

    mov rdi, r15
    lea rsi, [cmd_nanbeige]
    call streq
    test eax, eax
    jz .do_nanbeige

    mov rdi, r15
    lea rsi, [cmd_q6]
    call streq
    test eax, eax
    jz .do_q6

    mov rdi, r15
    lea rsi, [cmd_qwen4]
    call streq
    test eax, eax
    jz .do_qwen4

    mov rdi, r15
    lea rsi, [cmd_open]
    call streq
    test eax, eax
    jz .do_open

    mov rdi, r15
    lea rsi, [cmd_stop]
    call streq
    test eax, eax
    jz .do_stop

    lea rdi, [str_usage]
    call print_err_cstr
    mov eax, SYS_exit
    mov edi, 1
    syscall

.do_status:
    call current_model_to_stdout
    xor edi, edi
    mov eax, SYS_exit
    syscall

.do_menu:
    call pick_menu
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_bonsai:
    lea rdi, [name_bonsai]
    lea rsi, [script_bonsai]
    xor edx, edx
    call start_profile
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_puli:
    lea rdi, [name_puli]
    lea rsi, [script_puli]
    xor edx, edx
    call start_profile
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_nanbeige:
    lea rdi, [name_nanbeige]
    lea rsi, [script_nanbeige]
    xor edx, edx
    call start_profile
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_q6:
    lea rdi, [name_q6]
    lea rsi, [script_nanbeige]
    lea rdx, [extra_env_q6]
    call start_profile
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_qwen4:
    lea rdi, [name_qwen4]
    lea rsi, [script_qwen4]
    xor edx, edx
    call start_profile
    mov edi, eax
    mov eax, SYS_exit
    syscall

.do_open:
    call open_url
    xor edi, edi
    mov eax, SYS_exit
    syscall

.do_stop:
    call stop_server
    lea rdi, [str_stopped_cap]
    call print_cstr
    xor edi, edi
    mov eax, SYS_exit
    syscall
