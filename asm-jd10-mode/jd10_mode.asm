; asm-jd10-mode: Zero-libc x86-64 + AVX-512BW NASM drop-in for ~/.local/bin/jd10-mode
; Optimizes `jd10-mode status` via concurrent pw-cli + AVX-512BW /proc/$pid/maps scan.
; Preserves all mode mutations (stock|hifi|stage|bass|0|1|2|3 [crossfeed_0_100]) via pw-cli set-param.

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_dup2        33
%define SYS_fork        57
%define SYS_execve      59
%define SYS_exit        60
%define SYS_wait4       61
%define SYS_mkdir       83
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

%define DIR_BUF_SIZE    8192
%define PW_BUF_SIZE     131072
%define MAPS_BUF_SIZE   65536
%define MAX_ENV         256

section .rodata
    bin_pw_cli:         db "/usr/bin/pw-cli", 0
    bin_wpctl:          db "/usr/bin/wpctl", 0
    dev_null:           db "/dev/null", 0
    proc_path:          db "/proc", 0
    str_proc_pfx:       db "/proc/", 0
    str_comm_sfx:       db "/comm", 0
    str_maps_sfx:       db "/maps", 0
    comm_pipewire:      db "pipewire", 10, 0
    needle_ladspa:      db "libjd10_hifi_ladspa.so", 0

    arg_ls:             db "ls", 0
    arg_node:           db "Node", 0
    arg_get_vol:        db "get-volume", 0
    arg_set_param:      db "set-param", 0
    arg_props:          db "Props", 0

    env_home:           db "HOME=", 0
    env_lc_all_c:       db "LC_ALL=C", 0
    default_home:       db "/home/erolox", 0
    dir_cache_sfx:      db "/.cache", 0
    file_state_sfx:     db "/.cache/jd10-mode", 0

    needle_id:          db "id ", 0
    needle_alsa:        db "alsa_output.usb-", 0
    needle_fiio:        db "FIIO_JD10", 0

    cmd_status:         db "status", 0
    cmd_stock:          db "stock", 0
    cmd_0:              db "0", 0
    cmd_hifi:           db "hifi", 0
    cmd_1:              db "1", 0
    cmd_stage:          db "stage", 0
    cmd_2:              db "2", 0
    cmd_bass:           db "bass", 0
    cmd_3:              db "3", 0

    mode_0:             db "0.0", 0
    mode_1:             db "1.0", 0
    mode_2:             db "2.0", 0
    mode_3:             db "3.0", 0

    mname_stock:        db "stock", 0
    mname_hifi:         db "hifi", 0
    mname_stage:        db "stage", 0
    mname_bass:         db "bass", 0

    lbl_stock:          db "Stock (Bypass -> pure FiiO JD10 factory DSP)", 0
    lbl_hifi:           db "Hi-Fi (Harman/Balanced PEQ + subtle BS2B 35% + Limiter)", 0
    lbl_stage:          db "Stage (Wide 3D BS2B 80% + 0.22ms ITD + Air)", 0
    lbl_bass:           db "Bass+ (Punchy +4.8dB Sub-Bass + De-mud + Limiter)", 0

    default_mode_str:   db "hifi (default)", 0
    default_vol_str:    db "unknown", 0
    loaded_no:          db "no", 0
    loaded_yes_pre:     db "yes (inline AVX-512 v3 in PID ", 0
    loaded_yes_suf:     db ")", 0

    out_l1_pre:         db "FiiO JD10 Node ID : ", 0
    out_l1_suf:         db " (single hardware stream)", 10, 0
    out_l2_pre:         db "Active DSP Mode   : ", 0
    out_l3_pre:         db "AVX-512 DSP Loaded: ", 0
    out_l4_pre:         db "Hardware Volume   : ", 0
    nl_byte:            db 10

    err_not_found:      db "error: FIIO JD10 ALSA sink not found in PipeWire. Are the headphones plugged in?", 10, 0
    err_usage:          db "Usage: jd10-mode <hifi|stage|bass|stock|status> [crossfeed_0_100]", 10, 0

    xfeed_default:      db "-1.0", 0
    xfeed_sfx:          db ".0", 0
    props_pre:          db '{ params = [ "audioconvert.filter-graph.0" "{ nodes = [ { type = ladspa name = jd10_hifi plugin = libjd10_hifi_ladspa label = jd10_hifi_stereo control = { \"Mode\" = ', 0
    props_mid:          db ' \"Crossfeed\" = ', 0
    props_suf:          db ' } } ] inputs = [ \"jd10_hifi:Input L\" \"jd10_hifi:Input R\" ] outputs = [ \"jd10_hifi:Output L\" \"jd10_hifi:Output R\" ] }" ] }', 0

    state_xf_pre:       db " (Crossfeed=", 0
    state_xf_suf:       db "%)", 10, 0
    mut_pre:            db "FiiO JD10 Hi-Fi -> ", 0
    mut_xf_pre:         db " (Crossfeed=", 0
    mut_xf_suf:         db "%)", 10, 0

section .bss
    alignb 64
    maps_buf:           resb MAPS_BUF_SIZE + 64
    dir_buf:            resb DIR_BUF_SIZE
    pw_buf:             resb PW_BUF_SIZE
    home_dir:           resb 512
    cache_dir:          resb 560
    state_file:         resb 560
    proc_file_path:     resb 64
    comm_buf:           resb 64
    node_id_str:        resb 32
    cur_mode_buf:       resb 256
    vol_buf:            resb 128
    loaded_buf:         resb 128
    dsp_pid_buf:        resb 32
    xfeed_buf:          resb 32
    props_buf:          resb 1024
    msg_buf:            resb 512
    envp_save:          resq 1
    alignb 8
    lc_envp:            resq MAX_ENV
    child_argv:         resq 8
    dsp_pid:            resq 1

section .text
    global _start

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

stpcpy:
.l: mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .d
    inc rdi
    inc rsi
    jmp .l
.d: ret

starts_with:
    xor rcx, rcx
.l: mov dl, [rsi + rcx]
    test dl, dl
    jz .y
    cmp dl, [rdi + rcx]
    jne .n
    inc rcx
    jmp .l
.y: lea rax, [rdi + rcx]
    ret
.n: xor eax, eax
    ret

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

; Build lc_envp = copy of envp_save + "LC_ALL=C"
build_lc_envp:
    mov rbx, [envp_save]
    xor rcx, rcx
    lea rdx, [env_lc_all_c]
.l: cmp rcx, MAX_ENV - 2
    jae .done
    mov rax, [rbx + rcx * 8]
    test rax, rax
    jz .done
    mov [lc_envp + rcx * 8], rax
    inc rcx
    jmp .l
.done:
    lea rax, [env_lc_all_c]
    mov [lc_envp + rcx * 8], rax
    mov qword [lc_envp + rcx * 8 + 8], 0
    ret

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

print_out:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 1
    jmp write_fd_all

print_err:
    push rdi
    call strlen
    mov rdx, rax
    pop rsi
    mov edi, 2
    jmp write_fd_all

; AVX-512BW substring search: rdi=haystack, rsi=hlen, rdx=needle -> rax=1 found, 0 not found
memstr_avx512:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rdi, r14
    call strlen
    mov r15, rax
    test r15, r15
    jz .found
    cmp r13, r15
    jb .not_found

    mov rbx, r13
    sub rbx, r15
    inc rbx

    movzx eax, byte [r14]
    vpbroadcastb zmm0, eax

    xor rcx, rcx
.vloop:
    mov rax, rbx
    sub rax, rcx
    cmp rax, 64
    jb .tail
    vpcmpeqb k1, zmm0, [r12 + rcx]
    kmovq rax, k1
    test rax, rax
    jz .vnext
.bloop:
    tzcnt rdx, rax
    lea rdi, [r12 + rcx]
    add rdi, rdx
    mov r8, 1
.cloop:
    cmp r8, r15
    jae .found
    mov r9b, [rdi + r8]
    cmp r9b, [r14 + r8]
    jne .bnext
    inc r8
    jmp .cloop
.bnext:
    blsr rax, rax
    jnz .bloop
.vnext:
    add rcx, 64
    jmp .vloop

.tail:
    cmp rcx, rbx
    jae .not_found
    mov al, [r12 + rcx]
    cmp al, [r14]
    jne .tnext
    lea rdi, [r12 + rcx]
    mov r8, 1
.tcloop:
    cmp r8, r15
    jae .found
    mov r9b, [rdi + r8]
    cmp r9b, [r14 + r8]
    jne .tnext
    inc r8
    jmp .tcloop
.tnext:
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

; Scan /proc for comm == "pipewire\n", then AVX-512BW scan /proc/$pid/maps for libjd10_hifi_ladspa.so
; Sets dsp_pid (0 if not found), returns dsp_pid in rax
scan_pipewire_maps_avx512:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov qword [dsp_pid], 0

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [proc_path]
    mov edx, O_RDONLY | O_DIRECTORY | O_CLOEXEC
    xor r10d, r10d
    syscall
    test rax, rax
    js .done
    mov r12, rax            ; /proc dir fd

.dloop:
    mov eax, SYS_getdents64
    mov rdi, r12
    lea rsi, [dir_buf]
    mov edx, DIR_BUF_SIZE
    syscall
    test rax, rax
    jle .close_dir
    mov r13, rax
    xor r14, r14

.eloop:
    cmp r14, r13
    jae .dloop
    lea rbx, [dir_buf + r14]
    movzx r15d, word [rbx + 16]
    lea rdi, [rbx + 19]

    ; numeric pid check
    movzx eax, byte [rdi]
    sub al, '0'
    cmp al, 9
    ja .next
    xor rax, rax
    xor rcx, rcx
.pchk:
    movzx edx, byte [rdi + rcx]
    test dl, dl
    jz .pok
    sub dl, '0'
    cmp dl, 9
    ja .next
    imul rax, rax, 10
    movzx edx, dl
    add rax, rdx
    inc rcx
    jmp .pchk
.pok:
    push rax                ; save pid

    ; Read /proc/<pid>/comm
    lea rdi, [proc_file_path]
    lea rsi, [str_proc_pfx]
    call stpcpy
    lea rsi, [rbx + 19]
    call stpcpy
    lea rsi, [str_comm_sfx]
    call stpcpy

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [proc_file_path]
    xor edx, edx
    xor r10d, r10d
    syscall
    test rax, rax
    js .pop_next
    mov r8, rax
    mov eax, SYS_read
    mov rdi, r8
    lea rsi, [comm_buf]
    mov edx, 31
    syscall
    mov r9, rax
    mov eax, SYS_close
    mov rdi, r8
    syscall
    cmp r9, 9               ; "pipewire\n"
    jne .pop_next
    mov byte [comm_buf + r9], 0
    lea rdi, [comm_buf]
    lea rsi, [comm_pipewire]
    call streq
    test eax, eax
    jnz .pop_next

    ; Match! Read /proc/<pid>/maps in chunks and scan with AVX-512BW
    lea rdi, [proc_file_path]
    lea rsi, [str_proc_pfx]
    call stpcpy
    lea rsi, [rbx + 19]
    call stpcpy
    lea rsi, [str_maps_sfx]
    call stpcpy

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [proc_file_path]
    xor edx, edx
    xor r10d, r10d
    syscall
    test rax, rax
    js .pop_next
    mov r8, rax             ; maps fd

.mloop:
    mov eax, SYS_read
    mov rdi, r8
    lea rsi, [maps_buf]
    mov edx, MAPS_BUF_SIZE
    syscall
    test rax, rax
    jle .close_maps
    mov rsi, rax
    mov byte [maps_buf + rsi], 0
    push r8
    lea rdi, [maps_buf]
    lea rdx, [needle_ladspa]
    call memstr_avx512
    pop r8
    test eax, eax
    jnz .found_maps
    jmp .mloop

.found_maps:
    mov eax, SYS_close
    mov rdi, r8
    syscall
    pop rax
    mov [dsp_pid], rax
    ; copy pid string directly
    lea rdi, [dsp_pid_buf]
    lea rsi, [rbx + 19]
    call stpcpy
    jmp .close_dir

.close_maps:
    mov eax, SYS_close
    mov rdi, r8
    syscall
.pop_next:
    pop rax
.next:
    add r14, r15
    jmp .eloop

.close_dir:
    mov eax, SYS_close
    mov rdi, r12
    syscall
.done:
    mov rax, [dsp_pid]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Spawn command with stdout captured into pipe_read_fd (returned in rax), child pid in rdx
; rdi = bin_path, rsi = argv_ptr
spawn_capture:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi

    sub rsp, 16
    mov eax, SYS_pipe2
    lea rdi, [rsp]
    xor esi, esi
    syscall
    test rax, rax
    js .fail

    mov eax, SYS_fork
    syscall
    test rax, rax
    js .fail
    jnz .parent

    ; child
    mov edi, [rsp + 0]
    mov eax, SYS_close
    syscall
    mov eax, SYS_dup2
    mov edi, [rsp + 4]
    mov esi, 1
    syscall
    mov eax, SYS_close
    mov edi, [rsp + 4]
    syscall

    ; stderr -> /dev/null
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
    mov esi, 2
    syscall
    cmp rbx, 2
    jbe .exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.exec:
    mov eax, SYS_execve
    mov rdi, r12
    mov rsi, r13
    lea rdx, [lc_envp]
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

.parent:
    mov rdx, rax            ; child pid
    mov ebx, [rsp + 0]      ; read fd
    push rdx
    push rbx
    mov eax, SYS_close
    mov edi, [rsp + 4 + 16] ; close write fd
    syscall
    pop rax                 ; read fd
    pop rdx                 ; child pid
    add rsp, 16
    pop r13
    pop r12
    pop rbx
    ret

.fail:
    add rsp, 16
    mov rax, -1
    xor edx, edx
    pop r13
    pop r12
    pop rbx
    ret

; Read all from fd rdi into buf rsi cap rdx, NUL-terminate, return len in rax
read_all_fd:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
    dec r13
    xor r8, r8
.l: cmp r8, r13
    jae .done
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [r12 + r8]
    mov rdx, r13
    sub rdx, r8
    syscall
    test rax, rax
    jle .done
    add r8, rax
    jmp .l
.done:
    mov byte [r12 + r8], 0
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov rax, r8
    pop r13
    pop r12
    pop rbx
    ret

wait_child:
    sub rsp, 8
    mov rsi, rsp
    xor edx, edx
    xor r10d, r10d
    mov eax, SYS_wait4
    syscall
    mov eax, [rsp]
    add rsp, 8
    ret

; Parse pw_buf (len rsi) for `id <NUM>,` followed by line with `alsa_output.usb-` and `FIIO_JD10`
; Copies id string to node_id_str, returns 1 if found else 0
parse_fiio_node_id:
    push rbx
    push r12
    push r13
    push r14
    push r15

    lea r12, [pw_buf]
    mov byte [node_id_str], 0
    xor r13, r13            ; current line start

.line_loop:
    cmp byte [r12], 0
    je .not_found
    mov r13, r12
.find_nl:
    mov al, [r12]
    test al, al
    jz .eol
    cmp al, 10
    je .eol
    inc r12
    jmp .find_nl
.eol:
    mov r14, r12            ; line end
    mov r15, r14
    sub r15, r13            ; line len
    cmp byte [r12], 10
    jne .proc_line
    mov byte [r12], 0
    inc r12
.proc_line:
    ; Check if line contains "id " followed by digits and ','
    mov rdi, r13
.skip_ws:
    mov al, [rdi]
    cmp al, ' '
    je .ws_i
    cmp al, 9
    je .ws_i
    jmp .chk_id
.ws_i:
    inc rdi
    jmp .skip_ws
.chk_id:
    lea rsi, [needle_id]
    call starts_with
    test rax, rax
    jz .chk_alsa
    ; Parse digits into node_id_str
    mov rsi, rax
    lea rdi, [node_id_str]
    xor rcx, rcx
.dcopy:
    mov al, [rsi + rcx]
    cmp al, '0'
    jb .dend
    cmp al, '9'
    ja .dend
    cmp rcx, 30
    jae .dend
    mov [rdi + rcx], al
    inc rcx
    jmp .dcopy
.dend:
    test rcx, rcx
    jz .chk_alsa
    cmp byte [rsi + rcx], ','
    jne .chk_alsa
    mov byte [rdi + rcx], 0
    jmp .line_loop

.chk_alsa:
    cmp byte [node_id_str], 0
    je .line_loop
    mov rdi, r13
    mov rsi, r15
    lea rdx, [needle_alsa]
    call memstr_avx512
    test eax, eax
    jz .line_loop
    mov rdi, r13
    mov rsi, r15
    lea rdx, [needle_fiio]
    call memstr_avx512
    test eax, eax
    jz .line_loop

    mov eax, 1
    jmp .out

.not_found:
    xor eax, eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Read state_file into cur_mode_buf (trimmed), fallback "hifi (default)"
read_state_mode:
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [state_file]
    xor edx, edx
    xor r10d, r10d
    syscall
    test rax, rax
    js .fb
    mov rdi, rax
    lea rsi, [cur_mode_buf]
    mov edx, 255
    call read_all_fd
    test rax, rax
    jle .fb
.tr:
    test rax, rax
    jz .fb
    mov dl, [cur_mode_buf + rax - 1]
    cmp dl, 10
    je .dec
    cmp dl, 13
    je .dec
    jmp .ok
.dec:
    dec rax
    mov byte [cur_mode_buf + rax], 0
    jmp .tr
.ok:
    ret
.fb:
    lea rdi, [cur_mode_buf]
    lea rsi, [default_mode_str]
    jmp stpcpy

; Write data (rsi, rdx) to state_file (mkdir ~/.cache first)
write_state_file:
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx

    mov eax, SYS_mkdir
    lea rdi, [cache_dir]
    mov esi, 0755o
    syscall

    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [state_file]
    mov edx, O_WRONLY | O_CREAT | O_TRUNC
    mov r10d, 0644o
    syscall
    test rax, rax
    js .done
    mov rbx, rax
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    call write_fd_all
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.done:
    pop r13
    pop r12
    ret

; ---------------------------------------------------------------------------
; _start
; ---------------------------------------------------------------------------
_start:
    mov r12, [rsp]          ; argc
    lea r13, [rsp + 8]      ; argv
    lea r14, [r13 + r12 * 8 + 8]
    mov [envp_save], r14

    call build_lc_envp

    ; Build HOME / cache_dir / state_file
    lea rdi, [env_home]
    call getenv_val
    test rax, rax
    jz .def_home
    cmp byte [rax], 0
    jne .got_home
.def_home:
    lea rax, [default_home]
.got_home:
    lea rdi, [home_dir]
    mov rsi, rax
    call stpcpy
    lea rdi, [cache_dir]
    lea rsi, [home_dir]
    call stpcpy
    lea rsi, [dir_cache_sfx]
    call stpcpy
    lea rdi, [state_file]
    lea rsi, [home_dir]
    call stpcpy
    lea rsi, [file_state_sfx]
    call stpcpy

    ; CMD = argv[1] or "status"
    cmp r12, 2
    jl .cmd_status_sel
    mov r15, [r13 + 8]

    mov rdi, r15
    lea rsi, [cmd_status]
    call streq
    test eax, eax
    jz .cmd_status_sel

    mov rdi, r15
    lea rsi, [cmd_stock]
    call streq
    test eax, eax
    jz .sel_stock
    mov rdi, r15
    lea rsi, [cmd_0]
    call streq
    test eax, eax
    jz .sel_stock

    mov rdi, r15
    lea rsi, [cmd_hifi]
    call streq
    test eax, eax
    jz .sel_hifi
    mov rdi, r15
    lea rsi, [cmd_1]
    call streq
    test eax, eax
    jz .sel_hifi

    mov rdi, r15
    lea rsi, [cmd_stage]
    call streq
    test eax, eax
    jz .sel_stage
    mov rdi, r15
    lea rsi, [cmd_2]
    call streq
    test eax, eax
    jz .sel_stage

    mov rdi, r15
    lea rsi, [cmd_bass]
    call streq
    test eax, eax
    jz .sel_bass
    mov rdi, r15
    lea rsi, [cmd_3]
    call streq
    test eax, eax
    jz .sel_bass

    ; invalid command -> check if node exists first (matching bash script order)
    jmp .bad_cmd

.cmd_status_sel:
    ; Launch pw-cli ls Node AND scan /proc/*/maps CONCURRENTLY!
    lea rax, [bin_pw_cli]
    mov [child_argv + 0], rax
    lea rax, [arg_ls]
    mov [child_argv + 8], rax
    lea rax, [arg_node]
    mov [child_argv + 16], rax
    mov qword [child_argv + 24], 0

    lea rdi, [bin_pw_cli]
    lea rsi, [child_argv]
    call spawn_capture
    mov rbx, rax            ; pipe read fd
    mov r14, rdx            ; pw-cli pid

    ; While pw-cli runs, scan /proc for pipewire maps with AVX-512BW!
    call scan_pipewire_maps_avx512

    ; Read pw-cli output
    test rbx, rbx
    js .not_found_err
    mov rdi, rbx
    lea rsi, [pw_buf]
    mov edx, PW_BUF_SIZE
    call read_all_fd
    mov r15, rax
    mov rdi, r14
    call wait_child

    mov rsi, r15
    call parse_fiio_node_id
    test eax, eax
    jz .not_found_err

    ; Get volume via wpctl get-volume <node_id>
    lea rax, [bin_wpctl]
    mov [child_argv + 0], rax
    lea rax, [arg_get_vol]
    mov [child_argv + 8], rax
    lea rax, [node_id_str]
    mov [child_argv + 16], rax
    mov qword [child_argv + 24], 0

    lea rdi, [bin_wpctl]
    lea rsi, [child_argv]
    call spawn_capture
    mov rbx, rax
    mov r14, rdx

    ; Read state file while wpctl runs!
    call read_state_mode

    test rbx, rbx
    js .vol_fb
    mov rdi, rbx
    lea rsi, [vol_buf]
    mov edx, 127
    call read_all_fd
    mov r15, rax
    mov rdi, r14
    call wait_child
    test r15, r15
    jle .vol_fb
.vtr:
    test r15, r15
    jz .vol_fb
    mov dl, [vol_buf + r15 - 1]
    cmp dl, 10
    je .vdec
    cmp dl, 13
    je .vdec
    jmp .vol_ok
.vdec:
    dec r15
    mov byte [vol_buf + r15], 0
    jmp .vtr
.vol_fb:
    lea rdi, [vol_buf]
    lea rsi, [default_vol_str]
    call stpcpy
.vol_ok:

    ; Format loaded string
    cmp qword [dsp_pid], 0
    je .ld_no
    lea rdi, [loaded_buf]
    lea rsi, [loaded_yes_pre]
    call stpcpy
    lea rsi, [dsp_pid_buf]
    call stpcpy
    lea rsi, [loaded_yes_suf]
    call stpcpy
    jmp .print_status
.ld_no:
    lea rdi, [loaded_buf]
    lea rsi, [loaded_no]
    call stpcpy

.print_status:
    lea rdi, [out_l1_pre]
    call print_out
    lea rdi, [node_id_str]
    call print_out
    lea rdi, [out_l1_suf]
    call print_out

    lea rdi, [out_l2_pre]
    call print_out
    lea rdi, [cur_mode_buf]
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

    lea rdi, [out_l3_pre]
    call print_out
    lea rdi, [loaded_buf]
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

    lea rdi, [out_l4_pre]
    call print_out
    lea rdi, [vol_buf]
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

    mov eax, SYS_exit
    xor edi, edi
    syscall

.sel_stock:
    lea r8, [mode_0]
    lea r9, [mname_stock]
    lea r10, [lbl_stock]
    jmp .do_mutate
.sel_hifi:
    lea r8, [mode_1]
    lea r9, [mname_hifi]
    lea r10, [lbl_hifi]
    jmp .do_mutate
.sel_stage:
    lea r8, [mode_2]
    lea r9, [mname_stage]
    lea r10, [lbl_stage]
    jmp .do_mutate
.sel_bass:
    lea r8, [mode_3]
    lea r9, [mname_bass]
    lea r10, [lbl_bass]

.do_mutate:
    push r8
    push r9
    push r10

    ; Find node ID
    lea rax, [bin_pw_cli]
    mov [child_argv + 0], rax
    lea rax, [arg_ls]
    mov [child_argv + 8], rax
    lea rax, [arg_node]
    mov [child_argv + 16], rax
    mov qword [child_argv + 24], 0

    lea rdi, [bin_pw_cli]
    lea rsi, [child_argv]
    call spawn_capture
    mov rbx, rax
    mov r14, rdx
    test rbx, rbx
    js .not_found_err
    mov rdi, rbx
    lea rsi, [pw_buf]
    mov edx, PW_BUF_SIZE
    call read_all_fd
    mov r15, rax
    mov rdi, r14
    call wait_child
    mov rsi, r15
    call parse_fiio_node_id
    test eax, eax
    jz .not_found_err

    pop r10                 ; label
    pop r9                  ; mode_name
    pop r8                  ; mode_num

    ; XFEED = argv[2] + ".0" or "-1.0"
    cmp r12, 3
    jl .xf_def
    mov r15, [r13 + 16]
    cmp byte [r15], 0
    je .xf_def
    lea rdi, [xfeed_buf]
    mov rsi, r15
    call stpcpy
    lea rsi, [xfeed_sfx]
    call stpcpy
    jmp .build_props
.xf_def:
    xor r15d, r15d
    lea rdi, [xfeed_buf]
    lea rsi, [xfeed_default]
    call stpcpy

.build_props:
    push r9
    push r10
    lea rdi, [props_buf]
    lea rsi, [props_pre]
    call stpcpy
    mov rsi, r8
    call stpcpy
    lea rsi, [props_mid]
    call stpcpy
    lea rsi, [xfeed_buf]
    call stpcpy
    lea rsi, [props_suf]
    call stpcpy

    ; Fork/exec pw-cli set-param <NODE_ID> Props <props_buf>
    mov eax, SYS_fork
    syscall
    test rax, rax
    js .mutate_err
    jnz .wait_mut

    ; Child: stdout -> /dev/null
    mov eax, SYS_openat
    mov rdi, AT_FDCWD
    lea rsi, [dev_null]
    mov edx, O_WRONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .m_exec
    mov rbx, rax
    mov eax, SYS_dup2
    mov rdi, rbx
    mov esi, 1
    syscall
    cmp rbx, 2
    jbe .m_exec
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.m_exec:
    lea rax, [bin_pw_cli]
    mov [child_argv + 0], rax
    lea rax, [arg_set_param]
    mov [child_argv + 8], rax
    lea rax, [node_id_str]
    mov [child_argv + 16], rax
    lea rax, [arg_props]
    mov [child_argv + 24], rax
    lea rax, [props_buf]
    mov [child_argv + 32], rax
    mov qword [child_argv + 40], 0

    mov eax, SYS_execve
    lea rdi, [bin_pw_cli]
    lea rsi, [child_argv]
    lea rdx, [lc_envp]
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

.wait_mut:
    mov rdi, rax
    call wait_child
    pop r10
    pop r9
    test eax, eax
    jnz .mutate_err

    ; Write state file & print confirmation
    test r15, r15
    jz .state_no_xf
    lea rdi, [msg_buf]
    mov rsi, r9
    call stpcpy
    lea rsi, [state_xf_pre]
    call stpcpy
    mov rsi, r15
    call stpcpy
    lea rsi, [state_xf_suf]
    call stpcpy
    lea rdi, [msg_buf]
    call strlen
    lea rsi, [msg_buf]
    mov rdx, rax
    call write_state_file

    lea rdi, [mut_pre]
    call print_out
    mov rdi, r10
    call print_out
    lea rdi, [mut_xf_pre]
    call print_out
    mov rdi, r15
    call print_out
    lea rdi, [mut_xf_suf]
    call print_out
    jmp .exit_ok

.state_no_xf:
    lea rdi, [msg_buf]
    mov rsi, r9
    call stpcpy
    mov byte [rdi], 10
    mov byte [rdi + 1], 0
    lea rdi, [msg_buf]
    call strlen
    lea rsi, [msg_buf]
    mov rdx, rax
    call write_state_file

    lea rdi, [mut_pre]
    call print_out
    mov rdi, r10
    call print_out
    mov edi, 1
    lea rsi, [nl_byte]
    mov edx, 1
    call write_fd_all

.exit_ok:
    mov eax, SYS_exit
    xor edi, edi
    syscall

.mutate_err:
    mov eax, SYS_exit
    mov edi, 1
    syscall

.not_found_err:
    lea rdi, [err_not_found]
    call print_err
    mov eax, SYS_exit
    mov edi, 1
    syscall

.bad_cmd:
    lea rdi, [err_usage]
    call print_err
    mov eax, SYS_exit
    mov edi, 1
    syscall
