; asm-ls: Zero-libc x86-64 + AVX-512BW NASM replacement for eza in fish
; Features: zero-stat SYS_getdents64, alignb 64 SoA tables, 0 div/idiv (mul+shr),
;           Nerd Font icons, Nord Truecolor palette, -1/-a/-l/-la/--icons/--color,
;           transparent SYS_execve("/usr/bin/eza") fallback for exotic flags.

BITS 64
DEFAULT REL

%define SYS_write           1
%define SYS_close           3
%define SYS_ioctl           16
%define SYS_execve          59
%define SYS_exit            60
%define SYS_getdents64      217
%define SYS_openat          257
%define SYS_newfstatat      262

%define AT_FDCWD            -100
%define AT_SYMLINK_NOFOLLOW 0x100
%define O_RDONLY            0
%define O_DIRECTORY         0x10000
%define TCGETS              0x5401

%define DT_UNKNOWN          0
%define DT_FIFO             1
%define DT_CHR              2
%define DT_DIR              4
%define DT_BLK              6
%define DT_REG              8
%define DT_LNK              10
%define DT_SOCK             12

%define MAX_ENTRIES         32768
%define ARENA_CAP           1048576
%define DENTS_CAP           65536
%define OUT_CAP             262144
%define MAX_FALLBACK_ARGS   128

section .rodata
    eza_bin:            db "/usr/bin/eza", 0
    dot_path:           db ".", 0

    ; CLI flags
    f_all_long:         db "--all", 0
    f_long_long:        db "--long", 0
    f_icons:            db "--icons", 0
    f_no_icons:         db "--no-icons", 0
    f_dirs_first:       db "--group-directories-first", 0
    f_color_always:     db "--color=always", 0
    f_color_never:      db "--color=never", 0
    f_color_auto:       db "--color=auto", 0

    ; Nord Truecolor ANSI codes
    c_reset:            db 27, "[0m", 0
    c_dir:              db 27, "[1;38;2;136;192;208m", 0   ; bold frost_cyan #88C0D0
    c_blue:             db 27, "[38;2;129;161;193m", 0     ; frost_blue #81A1C1
    c_green:            db 27, "[38;2;163;190;140m", 0     ; aurora_green #A3BE8C
    c_yellow:           db 27, "[38;2;235;203;139m", 0     ; aurora_yellow #EBCB8B
    c_red:              db 27, "[38;2;191;97;106m", 0      ; aurora_red #BF616A
    c_purple:           db 27, "[38;2;180;142;173m", 0     ; aurora_purple #B48EAD
    c_muted:            db 27, "[38;2;97;110;136m", 0      ; muted #616E88
    c_text:             db 27, "[38;2;216;222;233m", 0     ; snow_storm #D8DEE9

    ; Nerd Font UTF-8 icons
    ic_dir:             db 0xEE, 0x97, 0xBF, " ", 0        ; 
    ic_lnk:             db 0xEF, 0x92, 0x81, " ", 0        ; 
    ic_rs:              db 0xEE, 0x9E, 0xA8, " ", 0        ; 
    ic_py:              db 0xEE, 0x9C, 0xBC, " ", 0        ; 
    ic_asm:             db 0xEE, 0x9A, 0xAB, " ", 0        ; 
    ic_c:               db 0xEE, 0x98, 0x9E, " ", 0        ; 
    ic_js:              db 0xEE, 0x9C, 0x98, " ", 0        ; 
    ic_cfg:             db 0xEE, 0x98, 0x95, " ", 0        ; 
    ic_md:              db 0xEE, 0x98, 0x89, " ", 0        ; 
    ic_sh:              db 0xEE, 0x9E, 0x95, " ", 0        ; 
    ic_img:             db 0xF3, 0xB0, 0x8B, 0xA9, " ", 0  ; 󰋩
    ic_arc:             db 0xEF, 0x90, 0x90, " ", 0        ; 
    ic_file:            db 0xF3, 0xB0, 0x88, 0x94, " ", 0  ; 󰈔

    err_open:           db "asm-ls: cannot open directory", 10
    err_open_len        equ $ - err_open

section .bss
    alignb 64
    saved_argc:         resq 1
    saved_argv:         resq 1
    saved_envp:         resq 1
    target_path:        resq 1

    flag_all:           resq 1
    flag_long:          resq 1
    flag_color:         resq 1      ; -1 = auto, 0 = never, 1 = always
    flag_icons:         resq 1      ; -1 = auto (follows tty), 0 = off, 1 = on
    is_tty:             resq 1

    entry_count:        resq 1
    arena_pos:          resq 1
    out_pos:            resq 1
    dir_fd_cur:         resq 1

    ; 64-byte aligned SoA entry tables
    alignb 64
    ent_off:            resd MAX_ENTRIES
    alignb 64
    ent_len:            resw MAX_ENTRIES
    alignb 64
    ent_type:           resb MAX_ENTRIES
    alignb 64
    ent_order:          resd MAX_ENTRIES

    alignb 64
    qsort_stack:        resd 1024
    alignb 64
    termios_buf:        resb 64
    stat_buf:           resb 144
    fallback_argv:      resq MAX_FALLBACK_ARGS

    alignb 64
    dents_buf:          resb DENTS_CAP + 64
    alignb 64
    names_arena:        resb ARENA_CAP + 64
    alignb 64
    out_buf:            resb OUT_CAP + 64

section .text
    global _start

; ---------------------------------------------------------------------------
; Helpers
; ---------------------------------------------------------------------------
align 16
streq:
    xor rcx, rcx
.l:
    mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp al, dl
    jne .ne
    test al, al
    jz .eq
    inc rcx
    jmp .l
.eq:
    xor eax, eax
    ret
.ne:
    mov eax, 1
    ret

; AVX-512BW 64-byte strlen (safe on dents_buf / names_arena which have +64 pad)
align 16
strlen_avx512:
    mov rax, rdi
    vpxorq zmm0, zmm0, zmm0
align 16
.lp64:
    vpcmpeqb k1, zmm0, [rax]
    kmovq rcx, k1
    test rcx, rcx
    jnz .hit
    add rax, 64
    jmp .lp64
.hit:
    tzcnt rcx, rcx
    add rax, rcx
    sub rax, rdi
    ret

; Flush out_buf to stdout
flush_out:
    mov rdx, [out_pos]
    test rdx, rdx
    jz .done
    lea rsi, [out_buf]
    xor r8, r8
.wloop:
    cmp r8, rdx
    jge .reset
    mov eax, SYS_write
    mov edi, 1
    push rsi
    push rdx
    add rsi, r8
    sub rdx, r8
    syscall
    pop rdx
    pop rsi
    test rax, rax
    jle .reset
    add r8, rax
    jmp .wloop
.reset:
    mov qword [out_pos], 0
.done:
    ret

; Ensure at least 512 bytes free in out_buf
ensure_out_space:
    cmp qword [out_pos], OUT_CAP - 512
    jb .ok
    call flush_out
.ok:
    ret

; Emit NUL-terminated string at rsi
align 16
emit_cstr:
    mov r8, [out_pos]
    lea r9, [out_buf]
.l:
    mov al, [rsi]
    test al, al
    jz .d
    mov [r9 + r8], al
    inc r8
    inc rsi
    jmp .l
.d:
    mov [out_pos], r8
    ret

; Emit single char in al
emit_char:
    mov r8, [out_pos]
    mov [out_buf + r8], al
    inc r8
    mov [out_pos], r8
    ret

; Emit rdx bytes from rsi
align 16
emit_bytes:
    mov r8, [out_pos]
    lea r9, [out_buf + r8]
    add r8, rdx
    mov [out_pos], r8
    xor rcx, rcx
.l:
    cmp rcx, rdx
    jge .d
    mov al, [rsi + rcx]
    mov [r9 + rcx], al
    inc rcx
    jmp .l
.d:
    ret

; Divisionless u64 -> decimal (Granlund-Montgomery mul + shr, 0 div!)
; Input: rax = value -> writes decimal into out_buf
align 16
emit_u64:
    sub rsp, 32
    lea r8, [rsp + 31]
    mov r9, 0xCCCCCCCCCCCCCCCD
    test rax, rax
    jnz .lp
    dec r8
    mov byte [r8], '0'
    jmp .out
align 16
.lp:
    mov r10, rax
    mul r9
    shr rdx, 3
    lea rcx, [rdx + rdx * 4]
    add rcx, rcx
    sub r10, rcx
    add r10b, '0'
    dec r8
    mov [r8], r10b
    mov rax, rdx
    test rax, rax
    jnz .lp
.out:
    mov rsi, r8
    lea rdx, [rsp + 31]
    sub rdx, r8
    call emit_bytes
    add rsp, 32
    ret

; Emit right-aligned 6-char human-readable size (0 div, pure shifts!)
; Input: rdi = size in bytes
emit_human_size:
    push rbx
    push r12
    mov rbx, rdi
    xor r12d, r12d              ; unit suffix char (0='B', 'K', 'M', 'G')
    cmp rbx, 1024
    jb .fmt
    shr rbx, 10
    mov r12b, 'K'
    cmp rbx, 1024
    jb .fmt
    shr rbx, 10
    mov r12b, 'M'
    cmp rbx, 1024
    jb .fmt
    shr rbx, 10
    mov r12b, 'G'
.fmt:
    ; Count digits of rbx (1..4) to right-pad to 5 chars
    mov ecx, 1
    cmp rbx, 10
    jb .pad
    inc ecx
    cmp rbx, 100
    jb .pad
    inc ecx
    cmp rbx, 1000
    jb .pad
    inc ecx
.pad:
    mov edx, 5
    sub edx, ecx
    jle .num
.plp:
    mov al, ' '
    push rdx
    call emit_char
    pop rdx
    dec edx
    jnz .plp
.num:
    mov rax, rbx
    call emit_u64
    mov al, 'B'
    test r12b, r12b
    cmovnz eax, r12d
    call emit_char
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Fallback: execve("/usr/bin/eza", ["/usr/bin/eza", argv[1..], NULL], envp)
; ---------------------------------------------------------------------------
fallback_eza:
    lea rdi, [fallback_argv]
    lea rax, [eza_bin]
    mov [rdi], rax
    mov rcx, 1
    mov rdx, 1
    mov r8, [saved_argc]
    mov r9, [saved_argv]
.cp:
    cmp rcx, r8
    jge .done
    cmp rdx, MAX_FALLBACK_ARGS - 1
    jge .done
    mov rax, [r9 + rcx * 8]
    mov [rdi + rdx * 8], rax
    inc rcx
    inc rdx
    jmp .cp
.done:
    mov qword [rdi + rdx * 8], 0
    mov eax, SYS_execve
    lea rdi, [eza_bin]
    lea rsi, [fallback_argv]
    mov rdx, [saved_envp]
    syscall
    mov eax, SYS_exit
    mov edi, 127
    syscall

; ---------------------------------------------------------------------------
; Comparator for SoA entries: edi = idx_a, esi = idx_b
; Returns eax < 0 if a < b, 0 if equal, > 0 if a > b
; Order: directories first, then case-insensitive ASCII (tie-break case-sensitive)
; ---------------------------------------------------------------------------
align 16
cmp_entries:
    movzx eax, byte [ent_type + rdi]
    movzx edx, byte [ent_type + rsi]
    cmp eax, DT_DIR
    sete al
    cmp edx, DT_DIR
    sete dl
    cmp al, dl
    je .cmp_names
    ; Directories first: if a is dir (1) and b is not (0) -> return -1
    mov eax, -1
    mov ecx, 1
    test dl, dl
    cmovnz eax, ecx
    ret

align 16
.cmp_names:
    mov r8d, [ent_off + rdi * 4]
    mov r9d, [ent_off + rsi * 4]
    lea r8, [names_arena + r8]
    lea r9, [names_arena + r9]
    xor rcx, rcx
    xor r11d, r11d              ; first case-sensitive tie-breaker
align 16
.lp:
    movzx eax, byte [r8 + rcx]
    movzx edx, byte [r9 + rcx]
    test eax, eax
    jz .end_chk
    test edx, edx
    jz .end_chk
    ; Branchless ASCII lowercase: if 'A'..'Z', |= 0x20
    mov r10d, eax
    sub r10d, 'A'
    cmp r10d, 25
    lea r10d, [eax + 32]
    cmovbe eax, r10d

    mov r10d, edx
    sub r10d, 'A'
    cmp r10d, 25
    lea r10d, [edx + 32]
    cmovbe edx, r10d

    sub eax, edx
    jnz .ret_diff

    ; Record first raw tie-breaker if none yet
    test r11d, r11d
    jnz .next_ch
    movzx eax, byte [r8 + rcx]
    movzx edx, byte [r9 + rcx]
    sub eax, edx
    mov r11d, eax
.next_ch:
    inc rcx
    jmp .lp

.end_chk:
    sub eax, edx
    jnz .ret_diff
    mov eax, r11d
.ret_diff:
    ret

; ---------------------------------------------------------------------------
; Iterative Quicksort + Insertion Sort on ent_order[0..entry_count-1]
; ---------------------------------------------------------------------------
sort_entries:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov rax, [entry_count]
    cmp rax, 2
    jl .done

    ; Push (0, n-1) on qsort_stack
    lea r15, [qsort_stack]
    mov dword [r15], 0
    dec eax
    mov dword [r15 + 4], eax
    mov r14, 2                  ; stack top (in dwords)

.pop_range:
    test r14, r14
    jz .done
    sub r14, 2
    movsxd r12, dword [r15 + r14 * 4]       ; lo (sign-extended i64)
    movsxd r13, dword [r15 + r14 * 4 + 4]   ; hi
    mov rax, r13
    sub rax, r12
    cmp rax, 16
    jle .insertion

    ; Pivot = middle element ent_order[(lo + hi) >> 1]
    mov rax, r12
    add rax, r13
    shr rax, 1
    mov ebx, [ent_order + rax * 4]  ; pivot entry index

    mov r8, r12                 ; i = lo
    mov r9, r13                 ; j = hi
align 16
.part_loop:
.inc_i:
    mov edi, [ent_order + r8 * 4]
    mov esi, ebx
    push r8
    push r9
    call cmp_entries
    pop r9
    pop r8
    test eax, eax
    jns .dec_j
    inc r8
    jmp .inc_i
.dec_j:
    mov edi, [ent_order + r9 * 4]
    mov esi, ebx
    push r8
    push r9
    call cmp_entries
    pop r9
    pop r8
    test eax, eax
    jle .chk_swap
    dec r9
    jmp .dec_j
.chk_swap:
    cmp r8, r9
    jg .part_done
    mov eax, [ent_order + r8 * 4]
    mov edx, [ent_order + r9 * 4]
    mov [ent_order + r8 * 4], edx
    mov [ent_order + r9 * 4], eax
    inc r8
    dec r9
    cmp r8, r9
    jle .part_loop

.part_done:
    ; Push larger side first to bound stack depth <= 64
    mov rax, r9
    sub rax, r12                ; left len
    mov rdx, r13
    sub rdx, r8                 ; right len
    cmp rax, rdx
    jl .push_right_first

    cmp r12, r9
    jge .p_r1
    mov [r15 + r14 * 4], r12d
    mov [r15 + r14 * 4 + 4], r9d
    add r14, 2
.p_r1:
    cmp r8, r13
    jge .pop_range
    mov [r15 + r14 * 4], r8d
    mov [r15 + r14 * 4 + 4], r13d
    add r14, 2
    jmp .pop_range

.push_right_first:
    cmp r8, r13
    jge .p_l2
    mov [r15 + r14 * 4], r8d
    mov [r15 + r14 * 4 + 4], r13d
    add r14, 2
.p_l2:
    cmp r12, r9
    jge .pop_range
    mov [r15 + r14 * 4], r12d
    mov [r15 + r14 * 4 + 4], r9d
    add r14, 2
    jmp .pop_range

; Insertion sort for small range [r12..r13]
.insertion:
    lea r8, [r12 + 1]
.ins_outer:
    cmp r8, r13
    jg .pop_range
    mov ebx, [ent_order + r8 * 4]   ; key
    lea r9, [r8 - 1]
.ins_inner:
    cmp r9, r12
    jl .ins_place
    mov edi, [ent_order + r9 * 4]
    mov esi, ebx
    push r8
    push r9
    call cmp_entries
    pop r9
    pop r8
    test eax, eax
    jle .ins_place
    mov edx, [ent_order + r9 * 4]
    mov [ent_order + r9 * 4 + 4], edx
    dec r9
    jmp .ins_inner
.ins_place:
    mov [ent_order + r9 * 4 + 4], ebx
    inc r8
    jmp .ins_outer

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Pick icon & Nord color for entry (rdi = name ptr, esi = name len, edx = d_type)
; Returns: rax = color_cstr, rdx = icon_cstr
; ---------------------------------------------------------------------------
classify_entry:
    cmp edx, DT_DIR
    jne .chk_lnk
    lea rax, [c_dir]
    lea rdx, [ic_dir]
    ret
.chk_lnk:
    cmp edx, DT_LNK
    jne .chk_ext
    lea rax, [c_purple]
    lea rdx, [ic_lnk]
    ret

.chk_ext:
    ; Find last '.' in name (scan backward from end)
    mov ecx, esi
.find_dot:
    test ecx, ecx
    jz .default_file
    dec ecx
    cmp byte [rdi + rcx], '.'
    jne .find_dot
    test ecx, ecx
    jz .default_file            ; hidden dotfile like ".bashrc" -> no extension

    ; Pack up to 4 lowercase extension bytes after '.' into eax (SWAR!)
    lea r8, [rdi + rcx + 1]
    mov r9d, esi
    sub r9d, ecx
    dec r9d                     ; ext len
    cmp r9d, 1
    jl .default_file
    cmp r9d, 4
    jg .default_file

    xor eax, eax
    xor r10d, r10d
.pack_ext:
    cmp r10d, r9d
    jge .match_ext
    movzx edx, byte [r8 + r10]
    ; Branchless ASCII lowercase
    mov r11d, edx
    sub r11d, 'A'
    cmp r11d, 25
    lea r11d, [edx + 32]
    cmovbe edx, r11d
    shl eax, 8
    or eax, edx
    inc r10d
    jmp .pack_ext

.match_ext:
    ; Rust: "rs"
    cmp eax, 0x00007273
    je .is_rs
    ; Python: "py"
    cmp eax, 0x00007079
    je .is_py
    ; Assembly: "asm", "s"
    cmp eax, 0x0061736D
    je .is_asm
    cmp eax, 0x00000073
    je .is_asm
    ; C/C++: "c", "h", "cpp", "hpp"
    cmp eax, 0x00000063
    je .is_c
    cmp eax, 0x00000068
    je .is_c
    cmp eax, 0x00637070
    je .is_c
    ; JS/TS: "js", "ts", "jsx", "tsx"
    cmp eax, 0x00006A73
    je .is_js
    cmp eax, 0x00007473
    je .is_js
    ; Configs: "toml", "json", "yaml", "yml", "kdl", "ini", "conf"
    cmp eax, 0x746F6D6C
    je .is_cfg
    cmp eax, 0x6A736F6E
    je .is_cfg
    cmp eax, 0x79616D6C
    je .is_cfg
    cmp eax, 0x00796D6C
    je .is_cfg
    cmp eax, 0x006B646C
    je .is_cfg
    cmp eax, 0x00696E69
    je .is_cfg
    cmp eax, 0x636F6E66
    je .is_cfg
    ; Markdown: "md"
    cmp eax, 0x00006D64
    je .is_md
    ; Shell: "sh", "fish", "bash", "zsh"
    cmp eax, 0x00007368
    je .is_sh
    cmp eax, 0x66697368
    je .is_sh
    cmp eax, 0x62617368
    je .is_sh
    ; Images: "jpg", "jpeg", "png", "svg", "webp"
    cmp eax, 0x006A7067
    je .is_img
    cmp eax, 0x6A706567
    je .is_img
    cmp eax, 0x00706E67
    je .is_img
    cmp eax, 0x00737667
    je .is_img
    cmp eax, 0x77656270
    je .is_img
    ; Archives: "zip", "tar", "gz", "zst", "xz"
    cmp eax, 0x007A6970
    je .is_arc
    cmp eax, 0x00746172
    je .is_arc
    cmp eax, 0x0000677A
    je .is_arc
    cmp eax, 0x007A7374
    je .is_arc
    cmp eax, 0x0000787A
    je .is_arc

.default_file:
    lea rax, [c_text]
    lea rdx, [ic_file]
    ret
.is_rs:
    lea rax, [c_red]
    lea rdx, [ic_rs]
    ret
.is_py:
    lea rax, [c_blue]
    lea rdx, [ic_py]
    ret
.is_asm:
    lea rax, [c_yellow]
    lea rdx, [ic_asm]
    ret
.is_c:
    lea rax, [c_blue]
    lea rdx, [ic_c]
    ret
.is_js:
    lea rax, [c_green]
    lea rdx, [ic_js]
    ret
.is_cfg:
    lea rax, [c_yellow]
    lea rdx, [ic_cfg]
    ret
.is_md:
    lea rax, [c_dir]
    lea rdx, [ic_md]
    ret
.is_sh:
    lea rax, [c_green]
    lea rdx, [ic_sh]
    ret
.is_img:
    lea rax, [c_purple]
    lea rdx, [ic_img]
    ret
.is_arc:
    lea rax, [c_red]
    lea rdx, [ic_arc]
    ret

; Emit rwxr-xr-x mode string for st_mode in edi
emit_mode_bits:
    push rbx
    mov ebx, edi
    ; File type char
    mov eax, ebx
    and eax, 0xF000
    mov dl, '-'
    cmp eax, 0x4000             ; S_IFDIR
    jne .m_lnk
    mov dl, 'd'
    jmp .m_emit_t
.m_lnk:
    cmp eax, 0xA000             ; S_IFLNK
    jne .m_emit_t
    mov dl, 'l'
.m_emit_t:
    mov al, dl
    call emit_char

    ; 9 permission bits (8 down to 0)
    mov ecx, 8
.bit_lp:
    mov edx, 1
    shl edx, cl
    test ebx, edx
    jz .dash
    ; Pick 'r', 'w', 'x' from ecx % 3 without div:
    ; 8,5,2 -> 'r'; 7,4,1 -> 'w'; 6,3,0 -> 'x'
    mov al, 'r'
    cmp ecx, 7
    je .is_w
    cmp ecx, 4
    je .is_w
    cmp ecx, 1
    je .is_w
    cmp ecx, 6
    je .is_x
    cmp ecx, 3
    je .is_x
    cmp ecx, 0
    je .is_x
    jmp .put_b
.is_w:
    mov al, 'w'
    jmp .put_b
.is_x:
    mov al, 'x'
    jmp .put_b
.dash:
    mov al, '-'
.put_b:
    push rcx
    call emit_char
    pop rcx
    dec ecx
    jns .bit_lp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; Entry point
; ---------------------------------------------------------------------------
_start:
    mov r12, [rsp]
    lea r13, [rsp + 8]
    lea r14, [r13 + r12 * 8 + 8]
    mov [saved_argc], r12
    mov [saved_argv], r13
    mov [saved_envp], r14

    lea rax, [dot_path]
    mov [target_path], rax
    mov qword [flag_all], 0
    mov qword [flag_long], 0
    mov qword [flag_color], -1
    mov qword [flag_icons], -1
    xor r15d, r15d              ; saw_path = 0

    ; Parse arguments
    mov rcx, 1
.arg_lp:
    cmp rcx, r12
    jge .args_done
    mov rbx, [r13 + rcx * 8]
    cmp byte [rbx], '-'
    jne .pos_arg
    cmp byte [rbx + 1], 0
    je .pos_arg
    cmp byte [rbx + 1], '-'
    je .long_flag

    ; Short flags cluster: -1, -a, -l, -la, -al, etc.
    lea rdx, [rbx + 1]
.short_lp:
    mov al, [rdx]
    test al, al
    jz .arg_next
    cmp al, '1'
    je .s_next
    cmp al, 'a'
    je .s_all
    cmp al, 'l'
    je .s_long
    jmp fallback_eza            ; unknown short flag -> eza
.s_all:
    mov qword [flag_all], 1
    jmp .s_next
.s_long:
    mov qword [flag_long], 1
.s_next:
    inc rdx
    jmp .short_lp

.long_flag:
    push rcx
    mov rdi, rbx
    lea rsi, [f_all_long]
    call streq
    test eax, eax
    jz .lf_all
    mov rdi, rbx
    lea rsi, [f_long_long]
    call streq
    test eax, eax
    jz .lf_long
    mov rdi, rbx
    lea rsi, [f_icons]
    call streq
    test eax, eax
    jz .lf_icons
    mov rdi, rbx
    lea rsi, [f_no_icons]
    call streq
    test eax, eax
    jz .lf_no_icons
    mov rdi, rbx
    lea rsi, [f_dirs_first]
    call streq
    test eax, eax
    jz .lf_ok
    mov rdi, rbx
    lea rsi, [f_color_always]
    call streq
    test eax, eax
    jz .lf_col_on
    mov rdi, rbx
    lea rsi, [f_color_never]
    call streq
    test eax, eax
    jz .lf_col_off
    mov rdi, rbx
    lea rsi, [f_color_auto]
    call streq
    test eax, eax
    jz .lf_ok
    pop rcx
    jmp fallback_eza            ; unknown long flag -> eza
.lf_all:
    mov qword [flag_all], 1
    jmp .lf_ok
.lf_long:
    mov qword [flag_long], 1
    jmp .lf_ok
.lf_icons:
    mov qword [flag_icons], 1
    jmp .lf_ok
.lf_no_icons:
    mov qword [flag_icons], 0
    jmp .lf_ok
.lf_col_on:
    mov qword [flag_color], 1
    jmp .lf_ok
.lf_col_off:
    mov qword [flag_color], 0
.lf_ok:
    pop rcx
    jmp .arg_next

.pos_arg:
    test r15d, r15d
    jnz fallback_eza            ; >1 path -> eza
    mov [target_path], rbx
    mov r15d, 1
.arg_next:
    inc rcx
    jmp .arg_lp

.args_done:
    ; Detect TTY on stdout via ioctl(1, TCGETS)
    mov eax, SYS_ioctl
    mov edi, 1
    mov esi, TCGETS
    lea rdx, [termios_buf]
    syscall
    xor ecx, ecx
    test rax, rax
    setns cl
    mov [is_tty], rcx

    cmp qword [flag_color], -1
    jne .chk_ic_auto
    mov [flag_color], rcx
.chk_ic_auto:
    cmp qword [flag_icons], -1
    jne .open_dir
    mov [flag_icons], rcx

.open_dir:
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    mov rsi, [target_path]
    mov edx, O_RDONLY | O_DIRECTORY
    xor r10d, r10d
    syscall
    test rax, rax
    js .open_fail
    mov [dir_fd_cur], rax
    mov r12, rax                ; dir fd

    ; Read directory entries via SYS_getdents64 into SoA + names_arena
    mov qword [entry_count], 0
    mov qword [arena_pos], 0
.gd_loop:
    mov eax, SYS_getdents64
    mov rdi, r12
    lea rsi, [dents_buf]
    mov edx, DENTS_CAP
    syscall
    test rax, rax
    jle .gd_done
    mov r13, rax                ; bytes read
    xor r14, r14                ; offset in dents_buf

align 16
.ent_loop:
    cmp r14, r13
    jge .gd_loop
    lea rbx, [dents_buf + r14]
    movzx r15d, word [rbx + 16] ; d_reclen
    movzx edx, byte [rbx + 18]  ; d_type
    lea rdi, [rbx + 19]         ; d_name

    ; Always skip "." and ".."
    cmp byte [rdi], '.'
    jne .keep_ent
    cmp byte [rdi + 1], 0
    je .ent_next
    cmp byte [rdi + 1], '.'
    jne .chk_hidden
    cmp byte [rdi + 2], 0
    je .ent_next
.chk_hidden:
    cmp qword [flag_all], 0
    je .ent_next

.keep_ent:
    mov r8, [entry_count]
    cmp r8, MAX_ENTRIES
    jge .ent_next

    push rdx
    call strlen_avx512          ; rax = name len
    pop rdx
    mov r9, [arena_pos]
    lea rcx, [r9 + rax + 1]
    cmp rcx, ARENA_CAP
    jge .ent_next

    ; Copy name into names_arena + r9
    lea r10, [names_arena + r9]
    xor r11, r11
.cp_nm:
    cmp r11, rax
    jg .cp_nm_done
    mov cl, [rdi + r11]
    mov [r10 + r11], cl
    inc r11
    jmp .cp_nm
.cp_nm_done:
    ; Populate SoA tables
    mov [ent_off + r8 * 4], r9d
    mov [ent_len + r8 * 2], ax
    mov [ent_type + r8], dl
    mov [ent_order + r8 * 4], r8d

    lea rcx, [r9 + rax + 1]
    mov [arena_pos], rcx
    inc qword [entry_count]

.ent_next:
    add r14, r15
    jmp .ent_loop

.gd_done:
    call sort_entries

    ; Render sorted entries to out_buf
    xor r13, r13                ; loop index
    mov r14, [entry_count]
.print_lp:
    cmp r13, r14
    jge .print_done
    call ensure_out_space

    mov ebx, [ent_order + r13 * 4]  ; real entry idx
    mov r8d, [ent_off + rbx * 4]
    lea r12, [names_arena + r8]     ; name ptr
    movzx r15d, word [ent_len + rbx * 2]
    movzx edx, byte [ent_type + rbx]

    ; If -l mode: stat entry and emit mode + human size
    cmp qword [flag_long], 0
    je .no_long
    push rdx
    mov eax, SYS_newfstatat
    mov rdi, [dir_fd_cur]
    mov rsi, r12
    lea rdx, [stat_buf]
    mov r10d, AT_SYMLINK_NOFOLLOW
    syscall
    pop rdx
    test rax, rax
    js .no_long

    cmp qword [flag_color], 0
    je .l_no_col
    lea rsi, [c_muted]
    push rdx
    call emit_cstr
    pop rdx
.l_no_col:
    push rdx
    mov edi, [stat_buf + 24]    ; st_mode
    call emit_mode_bits
    mov al, ' '
    call emit_char
    mov rdi, [stat_buf + 48]    ; st_size
    call emit_human_size
    mov al, ' '
    call emit_char
    pop rdx

.no_long:
    mov rdi, r12
    mov esi, r15d
    ; edx = d_type
    call classify_entry         ; rax = color, rdx = icon
    push rax
    push rdx

    cmp qword [flag_color], 0
    je .skip_col
    mov rsi, rax
    call emit_cstr
.skip_col:
    pop rdx                     ; icon
    cmp qword [flag_icons], 0
    je .skip_ic
    mov rsi, rdx
    call emit_cstr
.skip_ic:
    mov rsi, r12
    mov rdx, r15
    call emit_bytes

    pop rax                     ; discard saved color
    cmp qword [flag_color], 0
    je .skip_rst
    lea rsi, [c_reset]
    call emit_cstr
.skip_rst:
    mov al, 10
    call emit_char

    inc r13
    jmp .print_lp

.print_done:
    call flush_out
    mov eax, SYS_close
    mov rdi, [dir_fd_cur]
    syscall
    mov eax, SYS_exit
    xor edi, edi
    syscall

.open_fail:
    ; If target was a regular file (ENOTDIR), delegate cleanly to eza!
    cmp rax, -20                ; -ENOTDIR
    je fallback_eza
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [err_open]
    mov edx, err_open_len
    syscall
    mov eax, SYS_exit
    mov edi, 1
    syscall
