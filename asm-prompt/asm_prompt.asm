; asm-prompt: Zero-libc x86-64 NASM replacement for starship (Nord Minimal Clean)
; Supports: --left (default), --right, --status=<N>, --duration=<ms>, --no-newline
; Single SYS_write(1, out_buf, len), direct .git/HEAD walk, TZif v2 /etc/localtime parser.

BITS 64
DEFAULT REL

%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_stat            4
%define SYS_access          21
%define SYS_exit            60
%define SYS_getcwd          79
%define SYS_clock_gettime   228
%define SYS_openat          257

%define AT_FDCWD            -100
%define O_RDONLY            0
%define W_OK                2
%define CLOCK_REALTIME      0

%define OUT_BUF_SIZE        8192
%define PATH_BUF_SIZE       4096
%define TZ_BUF_SIZE         8192

section .rodata
    ; CLI flags
    flg_left:           db "--left", 0
    flg_right:          db "--right", 0
    flg_no_nl:          db "--no-newline", 0
    flg_status_eq:      db "--status=", 0
    flg_dur_eq:         db "--duration=", 0

    ; Env vars
    env_home:           db "HOME=", 0
    env_venv:           db "VIRTUAL_ENV=", 0

    ; Paths
    path_dot:           db ".", 0
    path_localtime:     db "/etc/localtime", 0
    git_head_rel:       db "/.git/HEAD", 0
    git_merge_rel:      db "/.git/MERGE_HEAD", 0
    git_stash_rel:      db "/.git/refs/stash", 0
    git_ref_pfx:        db "ref: refs/heads/", 0

    ; Language marker files (CWD)
    f_pyproject:        db "pyproject.toml", 0
    f_requirements:     db "requirements.txt", 0
    f_setup_py:         db "setup.py", 0
    f_py_ver:           db ".python-version", 0
    f_pkg_json:         db "package.json", 0
    f_nvmrc:            db ".nvmrc", 0
    f_cargo_toml:       db "Cargo.toml", 0

    ; Nord Minimal Clean ANSI Truecolor codes
    c_reset:            db 27, "[0m", 0
    c_dir:              db 27, "[1;38;2;136;192;208m", 0   ; bold frost_cyan #88C0D0
    c_blue:             db 27, "[38;2;129;161;193m", 0     ; frost_blue #81A1C1
    c_green:            db 27, "[38;2;163;190;140m", 0     ; aurora_green #A3BE8C
    c_green_bold:       db 27, "[1;38;2;163;190;140m", 0   ; bold aurora_green
    c_yellow:           db 27, "[38;2;235;203;139m", 0     ; aurora_yellow #EBCB8B
    c_red:              db 27, "[38;2;191;97;106m", 0      ; aurora_red #BF616A
    c_red_bold:         db 27, "[1;38;2;191;97;106m", 0    ; bold aurora_red
    c_purple:           db 27, "[38;2;180;142;173m", 0     ; aurora_purple #B48EAD
    c_muted:            db 27, "[38;2;97;110;136m", 0      ; muted #616E88

    ; UTF-8 symbols & labels matching starship.toml
    sym_trunc:          db 0xE2, 0x80, 0xA6, "/", 0               ; …/
    sym_ro:             db " ", 0xF3, 0xB0, 0x8C, 0xBE, 0         ; " 󰌾"
    str_on:             db "on ", 0
    sym_git:            db 0xF3, 0xB0, 0x98, 0xAC, " ", 0         ; "󰘬 "
    str_via:            db "via ", 0
    sym_py:             db 0xEE, 0x9C, 0xBC, " ", 0               ; " "
    sym_node:           db 0xEE, 0x9C, 0x98, " ", 0               ; " "
    sym_rust:           db 0xEE, 0x9E, 0xA8, " ", 0               ; " "
    sym_prompt:         db 0xE2, 0x9D, 0xAF, 0                    ; "❯"
    sym_timer:          db 0xF3, 0xB1, 0xA6, 0x9F, " ", 0         ; "󱦟 "
    sym_dot_sep:        db " ", 0xC2, 0xB7, " ", 0                ; " · "

section .bss
    align 16
    out_buf:            resb OUT_BUF_SIZE
    cwd_buf:            resb PATH_BUF_SIZE
    disp_buf:           resb PATH_BUF_SIZE
    git_buf:            resb PATH_BUF_SIZE
    head_buf:           resb 256
    stat_buf:           resb 144
    ts_buf:             resq 2
    tz_buf:             resb TZ_BUF_SIZE

section .text
    global _start

; ---------------------------------------------------------------------------
; Output buffer writer: r15 = current write pointer into out_buf
; ---------------------------------------------------------------------------
; Emit NUL-terminated string at rsi
emit_cstr:
    lea r8, [out_buf + OUT_BUF_SIZE - 8]
.loop:
    mov al, [rsi]
    test al, al
    jz .done
    cmp r15, r8
    jae .done
    mov [r15], al
    inc r15
    inc rsi
    jmp .loop
.done:
    ret

; Emit single byte in al
emit_char:
    lea r8, [out_buf + OUT_BUF_SIZE - 8]
    cmp r15, r8
    jae .done
    mov [r15], al
    inc r15
.done:
    ret

; Emit rdx bytes from rsi
emit_bytes:
    lea r8, [out_buf + OUT_BUF_SIZE - 8]
.loop:
    test rdx, rdx
    jz .done
    cmp r15, r8
    jae .done
    mov al, [rsi]
    mov [r15], al
    inc r15
    inc rsi
    dec rdx
    jmp .loop
.done:
    ret

; Emit unsigned integer in rax as decimal
emit_u64:
    sub rsp, 32
    lea r8, [rsp + 31]
    mov rcx, 10
    test rax, rax
    jnz .div
    dec r8
    mov byte [r8], '0'
    jmp .out
.div:
    xor edx, edx
    div rcx
    add dl, '0'
    dec r8
    mov [r8], dl
    test rax, rax
    jnz .div
.out:
    mov rsi, r8
    lea rdx, [rsp + 31]
    sub rdx, r8
    call emit_bytes
    add rsp, 32
    ret

; Emit 2-digit zero-padded number in eax (0..99)
emit_2d:
    xor edx, edx
    mov ecx, 10
    div ecx
    add al, '0'
    push rdx
    call emit_char
    pop rdx
    mov al, dl
    add al, '0'
    call emit_char
    ret

; ---------------------------------------------------------------------------
; String & parsing helpers
; ---------------------------------------------------------------------------
strlen:
    xor rax, rax
.loop:
    cmp byte [rdi + rax], 0
    je .done
    inc rax
    jmp .loop
.done:
    ret

streq:
    xor rcx, rcx
.loop:
    mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp al, dl
    jne .ne
    test al, al
    jz .eq
    inc rcx
    jmp .loop
.eq:
    xor eax, eax
    ret
.ne:
    mov eax, 1
    ret

starts_with:
    xor rcx, rcx
.loop:
    mov dl, [rsi + rcx]
    test dl, dl
    jz .yes
    cmp byte [rdi + rcx], dl
    jne .no
    inc rcx
    jmp .loop
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; Parse unsigned integer from NUL-terminated string at rdi -> rax
parse_u64:
    xor rax, rax
.loop:
    movzx ecx, byte [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja .done
    imul rax, rax, 10
    add rax, rcx
    inc rdi
    jmp .loop
.done:
    ret

; Lookup env var prefix at rsi in envp (r14) -> rax = ptr to value, or 0
getenv_val:
    push rbx
    push r12
    mov r12, rsi
    mov rdi, rsi
    call strlen
    mov rcx, rax                ; prefix len
    mov rbx, r14
.loop:
    mov rdi, [rbx]
    test rdi, rdi
    jz .not_found
    push rcx
    mov rsi, r12
    call starts_with
    pop rcx
    test eax, eax
    jnz .found
    add rbx, 8
    jmp .loop
.found:
    mov rax, [rbx]
    add rax, rcx
    pop r12
    pop rbx
    ret
.not_found:
    xor eax, eax
    pop r12
    pop rbx
    ret

; Check if file at rdi exists via SYS_stat -> eax = 1 if exists, else 0
file_exists:
    mov eax, SYS_stat
    lea rsi, [stat_buf]
    syscall
    test rax, rax
    js .no
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; ---------------------------------------------------------------------------
; Parse local UTC offset (seconds) from /etc/localtime (TZif v2/v3)
; Input: rdi = epoch_sec (int64)
; Output: rax = utoff in seconds (int64, 0 on fallback)
; ---------------------------------------------------------------------------
get_local_tz_offset:
    push rbx
    push r12
    push r13
    mov r12, rdi                ; epoch_sec

    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [path_localtime]
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .fallback_zero
    mov rbx, rax                ; fd

    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [tz_buf]
    mov edx, TZ_BUF_SIZE
    syscall
    mov r13, rax                ; bytes read

    mov eax, SYS_close
    mov rdi, rbx
    syscall

    cmp r13, 44
    jl .fallback_zero
    ; Check "TZif" magic
    cmp dword [tz_buf], 0x66695A54  ; "TZif" little-endian
    jne .fallback_zero

    ; Version byte at tz_buf[4]: '2' or '3' has a v2 block after v1
    mov al, [tz_buf + 4]
    cmp al, '2'
    je .skip_v1
    cmp al, '3'
    je .skip_v1
    jmp .fallback_zero

.skip_v1:
    ; v1 counts at offsets 20,24,28,32,36,40 (big-endian u32)
    mov eax, [tz_buf + 20]
    bswap eax
    mov r8d, eax                ; isutcnt
    mov eax, [tz_buf + 24]
    bswap eax
    mov r9d, eax                ; isstdcnt
    mov eax, [tz_buf + 28]
    bswap eax
    mov r10d, eax               ; leapcnt
    mov eax, [tz_buf + 32]
    bswap eax
    mov r11d, eax               ; timecnt
    mov eax, [tz_buf + 36]
    bswap eax
    mov ecx, eax                ; typecnt
    mov eax, [tz_buf + 40]
    bswap eax
    mov edx, eax                ; charcnt

    ; offset = 44 + timecnt*5 + typecnt*6 + charcnt + leapcnt*8 + isstdcnt + isutcnt
    mov rax, 44
    lea r11, [r11 + r11 * 4]    ; timecnt * 5
    add rax, r11
    imul rcx, rcx, 6
    add rax, rcx
    add rax, rdx
    shl r10, 3                  ; leapcnt * 8
    add rax, r10
    add rax, r9
    add rax, r8

    ; Verify v2 header fits and starts with "TZif"
    lea rbx, [rax + 44]
    cmp rbx, r13
    jg .fallback_zero
    lea rsi, [tz_buf + rax]     ; v2 header ptr
    cmp dword [rsi], 0x66695A54
    jne .fallback_zero

    mov eax, [rsi + 32]
    bswap eax
    mov r8d, eax                ; v2 timecnt
    mov eax, [rsi + 36]
    bswap eax
    mov r9d, eax                ; v2 typecnt
    test r9d, r9d
    jz .fallback_zero

    ; v2 data starts at rsi + 44:
    ; transitions: r8 * 8 bytes (big-endian i64)
    ; type_indices: r8 * 1 bytes (u8)
    ; ttinfo: r9 * 6 bytes (big-endian i32 utoff, u8 isdst, u8 abbrind)
    lea r10, [rsi + 44]         ; transitions ptr
    lea r11, [r10 + r8 * 8]     ; type_indices ptr
    lea rdx, [r11 + r8]         ; ttinfo ptr

    ; Bounds check ttinfo end <= tz_buf + r13
    imul rax, r9, 6
    add rax, rdx
    lea rcx, [tz_buf + r13]
    cmp rax, rcx
    jg .fallback_zero

    ; Find last transition i where transitions[i] <= r12 (epoch_sec)
    xor ecx, ecx                ; i = 0
    mov ebx, -1                 ; best = -1
.t_loop:
    cmp ecx, r8d
    jge .t_done
    mov rax, [r10 + rcx * 8]
    bswap rax
    cmp rax, r12
    jg .t_done
    mov ebx, ecx
    inc ecx
    jmp .t_loop
.t_done:
    xor eax, eax                ; default type_idx = 0
    cmp ebx, 0
    jl .read_ttinfo
    movzx eax, byte [r11 + rbx]
    cmp eax, r9d
    jae .fallback_zero
.read_ttinfo:
    imul rax, rax, 6
    mov eax, [rdx + rax]        ; big-endian i32 utoff
    bswap eax
    movsxd rax, eax
    pop r13
    pop r12
    pop rbx
    ret

.fallback_zero:
    xor eax, eax
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Render Left Prompt
; Input: r12 = exit_status, r13 = no_newline (0/1), r14 = envp
; ---------------------------------------------------------------------------
render_left:
    ; 1. Optional leading newline (add_newline = true)
    test r13, r13
    jnz .skip_nl
    mov al, 10
    call emit_char
.skip_nl:

    ; 2. $directory
    mov eax, SYS_getcwd
    lea rdi, [cwd_buf]
    mov esi, PATH_BUF_SIZE
    syscall
    test rax, rax
    jle .dir_fallback

    ; Replace $HOME prefix with '~'
    lea rsi, [env_home]
    call getenv_val
    test rax, rax
    jz .copy_raw_cwd
    mov rbx, rax                ; home ptr
    mov rdi, rbx
    call strlen
    mov rcx, rax                ; home_len
    test rcx, rcx
    jz .copy_raw_cwd
    lea rdi, [cwd_buf]
    mov rsi, rbx
    push rcx
    call starts_with
    pop rcx
    test eax, eax
    jz .copy_raw_cwd
    ; Check boundary after $HOME: must be '\0' or '/'
    mov al, [cwd_buf + rcx]
    test al, al
    jz .sub_home
    cmp al, '/'
    jne .copy_raw_cwd
.sub_home:
    lea rdi, [disp_buf]
    mov byte [rdi], '~'
    inc rdi
    lea rsi, [cwd_buf + rcx]
.cp_rest:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .trunc_dir
    inc rdi
    inc rsi
    jmp .cp_rest

.copy_raw_cwd:
    lea rdi, [disp_buf]
    lea rsi, [cwd_buf]
.cp_all:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .trunc_dir
    inc rdi
    inc rsi
    jmp .cp_all

.dir_fallback:
    lea rdi, [disp_buf]
    mov word [rdi], '?'

.trunc_dir:
    ; Count '/' in disp_buf; if > 3, keep last 3 segments with "…/" prefix
    lea rdi, [disp_buf]
    call strlen
    mov rcx, rax                ; len
    xor r8d, r8d                ; slash count
    xor rdx, rdx
.cnt_slash:
    cmp rdx, rcx
    jge .cnt_done
    cmp byte [disp_buf + rdx], '/'
    jne .not_sl
    inc r8d
.not_sl:
    inc rdx
    jmp .cnt_slash
.cnt_done:
    lea rsi, [c_dir]
    call emit_cstr
    cmp r8d, 3
    jle .emit_full_dir

    ; Walk backward from end to find the 3rd '/' from right
    mov rdx, rcx
    xor r9d, r9d
.back_sl:
    test rdx, rdx
    jz .emit_full_dir
    dec rdx
    cmp byte [disp_buf + rdx], '/'
    jne .back_sl
    inc r9d
    cmp r9d, 3
    jl .back_sl
    ; Emit "…/" + disp_buf[rdx+1..]
    push rdx
    lea rsi, [sym_trunc]
    call emit_cstr
    pop rdx
    lea rsi, [disp_buf + rdx + 1]
    call emit_cstr
    jmp .dir_ro_check

.emit_full_dir:
    lea rsi, [disp_buf]
    call emit_cstr

.dir_ro_check:
    lea rsi, [c_reset]
    call emit_cstr
    ; Check write access on "."
    mov eax, SYS_access
    lea rdi, [path_dot]
    mov esi, W_OK
    syscall
    test rax, rax
    jns .dir_space
    lea rsi, [c_red]
    call emit_cstr
    lea rsi, [sym_ro]
    call emit_cstr
    lea rsi, [c_reset]
    call emit_cstr
.dir_space:
    mov al, ' '
    call emit_char

    ; 3. $git_branch + fast $git_status (walk up cwd_buf for /.git/HEAD)
    lea rdi, [cwd_buf]
    call strlen
    mov rbx, rax                ; current dir prefix len
    mov r10d, 16                ; max levels up
.git_walk:
    test r10d, r10d
    jz .git_done
    ; Copy cwd_buf[0..rbx] into git_buf
    xor rcx, rcx
.cp_gdir:
    cmp rcx, rbx
    jge .cp_gdir_done
    mov al, [cwd_buf + rcx]
    mov [git_buf + rcx], al
    inc rcx
    jmp .cp_gdir
.cp_gdir_done:
    ; If rbx == 1 and git_buf[0] == '/', avoid double slash
    cmp rbx, 1
    jne .append_head
    cmp byte [git_buf], '/'
    jne .append_head
    xor rcx, rcx
.append_head:
    mov r8, rcx                 ; base len for /.git/...
    lea rdi, [git_buf + r8]
    lea rsi, [git_head_rel]
.cp_head_rel:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .try_open_head
    inc rdi
    inc rsi
    jmp .cp_head_rel

.try_open_head:
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [git_buf]
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    jns .found_git

    ; Move up one directory
    cmp rbx, 1
    jle .git_done
.strip_seg:
    dec rbx
    cmp rbx, 1
    jle .git_next
    cmp byte [cwd_buf + rbx], '/'
    jne .strip_seg
.git_next:
    dec r10d
    jmp .git_walk

.found_git:
    push r8                     ; save base dir len for MERGE_HEAD/stash
    mov r9, rax                 ; fd
    mov eax, SYS_read
    mov rdi, r9
    lea rsi, [head_buf]
    mov edx, 255
    syscall
    mov rbx, rax                ; bytes read (rbx survives SYS_close syscall!)
    mov eax, SYS_close
    mov rdi, r9
    syscall
    pop r8

    test rbx, rbx
    jle .git_done
    mov byte [head_buf + rbx], 0
    ; Trim trailing \n / \r
.trim_head:
    test rbx, rbx
    jz .git_done
    mov al, [head_buf + rbx - 1]
    cmp al, 10
    je .dec_h
    cmp al, 13
    je .dec_h
    jmp .head_trimmed
.dec_h:
    dec rbx
    mov byte [head_buf + rbx], 0
    jmp .trim_head

.head_trimmed:
    ; Emit "on " + purple + "󰘬 " + branch + reset + " "
    push r8
    lea rsi, [str_on]
    call emit_cstr
    lea rsi, [c_purple]
    call emit_cstr
    lea rsi, [sym_git]
    call emit_cstr

    lea rdi, [head_buf]
    lea rsi, [git_ref_pfx]
    call starts_with
    test eax, eax
    jz .detached_head
    lea rsi, [head_buf + 16]
    call emit_cstr
    jmp .after_branch
.detached_head:
    lea rsi, [head_buf]
    mov rdx, rbx
    cmp rdx, 7
    jbe .emit_sha
    mov rdx, 7
.emit_sha:
    call emit_bytes
.after_branch:
    lea rsi, [c_reset]
    call emit_cstr
    mov al, ' '
    call emit_char
    pop r8

    ; Fast git_status: check .git/MERGE_HEAD ('=') and .git/refs/stash ('*')
    xor r9d, r9d                ; bit 0 = conflict '=', bit 1 = stash '*'
    lea rdi, [git_buf + r8]
    lea rsi, [git_merge_rel]
.cp_m:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .chk_m
    inc rdi
    inc rsi
    jmp .cp_m
.chk_m:
    lea rdi, [git_buf]
    call file_exists
    test eax, eax
    jz .chk_stash_prep
    or r9d, 1
.chk_stash_prep:
    lea rdi, [git_buf + r8]
    lea rsi, [git_stash_rel]
.cp_s:
    mov al, [rsi]
    mov [rdi], al
    test al, al
    jz .chk_s
    inc rdi
    inc rsi
    jmp .cp_s
.chk_s:
    lea rdi, [git_buf]
    call file_exists
    test eax, eax
    jz .emit_gstat
    or r9d, 2
.emit_gstat:
    test r9d, r9d
    jz .git_done
    push r9
    lea rsi, [c_yellow]
    call emit_cstr
    mov al, '['
    call emit_char
    pop r9
    test r9d, 1
    jz .no_eq
    push r9
    mov al, '='
    call emit_char
    pop r9
.no_eq:
    test r9d, 2
    jz .no_st
    mov al, '*'
    call emit_char
.no_st:
    mov al, ']'
    call emit_char
    lea rsi, [c_reset]
    call emit_cstr
    mov al, ' '
    call emit_char

.git_done:
    ; 4. Language badges (Python, Node, Rust) via fast SYS_stat
    ; Python
    lea rsi, [env_venv]
    call getenv_val
    test rax, rax
    jz .py_files
    cmp byte [rax], 0
    jne .emit_py
.py_files:
    lea rdi, [f_pyproject]
    call file_exists
    test eax, eax
    jnz .emit_py
    lea rdi, [f_requirements]
    call file_exists
    test eax, eax
    jnz .emit_py
    lea rdi, [f_setup_py]
    call file_exists
    test eax, eax
    jnz .emit_py
    lea rdi, [f_py_ver]
    call file_exists
    test eax, eax
    jz .chk_node
.emit_py:
    lea rsi, [str_via]
    call emit_cstr
    lea rsi, [c_blue]
    call emit_cstr
    lea rsi, [sym_py]
    call emit_cstr
    lea rsi, [c_reset]
    call emit_cstr

.chk_node:
    lea rdi, [f_pkg_json]
    call file_exists
    test eax, eax
    jnz .emit_node
    lea rdi, [f_nvmrc]
    call file_exists
    test eax, eax
    jz .chk_rust
.emit_node:
    lea rsi, [str_via]
    call emit_cstr
    lea rsi, [c_green]
    call emit_cstr
    lea rsi, [sym_node]
    call emit_cstr
    lea rsi, [c_reset]
    call emit_cstr

.chk_rust:
    lea rdi, [f_cargo_toml]
    call file_exists
    test eax, eax
    jz .emit_char_line
    lea rsi, [str_via]
    call emit_cstr
    lea rsi, [c_red]
    call emit_cstr
    lea rsi, [sym_rust]
    call emit_cstr
    lea rsi, [c_reset]
    call emit_cstr

.emit_char_line:
    ; 5. Second line: bold green/red "❯ "
    mov al, 10
    call emit_char
    test r12, r12
    jnz .err_sym
    lea rsi, [c_green_bold]
    jmp .do_sym
.err_sym:
    lea rsi, [c_red_bold]
.do_sym:
    call emit_cstr
    lea rsi, [sym_prompt]
    call emit_cstr
    lea rsi, [c_reset]
    call emit_cstr
    mov al, ' '
    call emit_char
    ret

; ---------------------------------------------------------------------------
; Render Right Prompt
; Input: rbx = duration_ms
; ---------------------------------------------------------------------------
render_right:
    ; 1. $cmd_duration: [󱦟 <dur>](aurora_yellow)[ · ](muted)
    lea rsi, [c_yellow]
    call emit_cstr
    lea rsi, [sym_timer]
    call emit_cstr

    cmp rbx, 1000
    jae .dur_sec
    ; < 1s -> "<ms>ms"
    mov rax, rbx
    call emit_u64
    mov al, 'm'
    call emit_char
    mov al, 's'
    call emit_char
    jmp .dur_done

.dur_sec:
    cmp rbx, 60000
    jae .dur_min
    ; 1s..59s -> "<s >s<ms>ms"
    mov rax, rbx
    xor edx, edx
    mov rcx, 1000
    div rcx                     ; rax = s, rdx = ms
    push rdx
    call emit_u64
    mov al, 's'
    call emit_char
    pop rax
    test rax, rax
    jz .dur_done
    call emit_u64
    mov al, 'm'
    call emit_char
    mov al, 's'
    call emit_char
    jmp .dur_done

.dur_min:
    ; >= 60s -> "<m>m<s>s" (or "<h>h<m>m<s>s")
    mov rax, rbx
    xor edx, edx
    mov rcx, 1000
    div rcx                     ; rax = total_sec
    cmp rax, 3600
    jb .only_min
    xor edx, edx
    mov rcx, 3600
    div rcx                     ; rax = h, rdx = rem_sec
    push rdx
    call emit_u64
    mov al, 'h'
    call emit_char
    pop rax
.only_min:
    xor edx, edx
    mov rcx, 60
    div rcx                     ; rax = m, rdx = s
    push rdx
    call emit_u64
    mov al, 'm'
    call emit_char
    pop rax
    call emit_u64
    mov al, 's'
    call emit_char

.dur_done:
    lea rsi, [c_reset]
    call emit_cstr
    lea rsi, [c_muted]
    call emit_cstr
    lea rsi, [sym_dot_sep]
    call emit_cstr

    ; 2. $time: HH:MM in local timezone
    mov eax, SYS_clock_gettime
    mov edi, CLOCK_REALTIME
    lea rsi, [ts_buf]
    syscall
    mov rdi, [ts_buf]           ; epoch_sec
    push rdi
    call get_local_tz_offset
    pop rdi
    add rax, rdi                ; local_sec

    ; sec_of_day = local_sec % 86400 (ensure non-negative)
    cqo
    mov rcx, 86400
    idiv rcx
    test rdx, rdx
    jns .pos_day
    add rdx, 86400
.pos_day:
    mov rax, rdx
    xor edx, edx
    mov ecx, 3600
    div ecx                     ; eax = hour, edx = rem
    push rdx
    call emit_2d
    mov al, ':'
    call emit_char
    pop rax
    xor edx, edx
    mov ecx, 60
    div ecx                     ; eax = min
    call emit_2d

    lea rsi, [c_reset]
    call emit_cstr
    ret

; ---------------------------------------------------------------------------
; Entry point
; ---------------------------------------------------------------------------
_start:
    mov r8, [rsp]               ; argc
    lea r9, [rsp + 8]           ; argv
    lea r14, [r9 + r8 * 8 + 8]  ; envp

    xor ebp, ebp                ; mode: 0 = left, 1 = right
    xor r12d, r12d              ; exit_status = 0
    xor r13d, r13d              ; no_newline = 0
    xor ebx, ebx                ; duration_ms = 0

    mov rcx, 1
.arg_loop:
    cmp rcx, r8
    jge .args_done
    mov rdi, [r9 + rcx * 8]
    push rcx
    push r8
    push r9

    ; --right
    lea rsi, [flg_right]
    call streq
    test eax, eax
    jnz .chk_left
    mov ebp, 1
    jmp .arg_next

.chk_left:
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    lea rsi, [flg_left]
    call streq
    test eax, eax
    jnz .chk_nonl
    xor ebp, ebp
    jmp .arg_next

.chk_nonl:
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    lea rsi, [flg_no_nl]
    call streq
    test eax, eax
    jnz .chk_status
    mov r13d, 1
    jmp .arg_next

.chk_status:
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    lea rsi, [flg_status_eq]
    call starts_with
    test eax, eax
    jz .chk_dur
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    add rdi, 9                  ; skip "--status="
    call parse_u64
    mov r12, rax
    jmp .arg_next

.chk_dur:
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    lea rsi, [flg_dur_eq]
    call starts_with
    test eax, eax
    jz .arg_next
    pop r9
    pop r8
    pop rcx
    push rcx
    push r8
    push r9
    mov rdi, [r9 + rcx * 8]
    add rdi, 11                 ; skip "--duration="
    call parse_u64
    mov rbx, rax

.arg_next:
    pop r9
    pop r8
    pop rcx
    inc rcx
    jmp .arg_loop

.args_done:
    lea r15, [out_buf]
    test ebp, ebp
    jnz .do_right
    call render_left
    jmp .flush
.do_right:
    call render_right

.flush:
    lea rsi, [out_buf]
    mov rdx, r15
    sub rdx, rsi
    mov eax, SYS_write
    mov edi, 1
    syscall

    mov eax, SYS_exit
    xor edi, edi
    syscall
