; asm-sysinfo: Zero-libc x86-64 + AVX-512BW NASM multicall binary
; Provides: asm-ps, asm-free, asm-df (via argv[0] dispatch or subcommand)
; Syscalls only, zero libc, zero libsystemd/libproc2, single tiny ELF64 (<8 KB)

BITS 64
DEFAULT REL

%define SYS_read        0
%define SYS_write       1
%define SYS_open        2
%define SYS_close       3
%define SYS_exit        60
%define SYS_statfs      137
%define SYS_getdents64  217
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_DIRECTORY     0x10000

%define MAX_PROCS       4096
%define COMM_LEN        20
%define OUT_CAP         262144
%define FILE_CAP        65536
%define DENTS_CAP       32768
%define SMALL_CAP       4096
%define PATH_CAP        512

section .rodata
    path_proc:          db "/proc", 0
    path_meminfo:       db "/proc/meminfo", 0
    path_uptime:        db "/proc/uptime", 0
    path_zram:          db "/sys/block/zram0/mm_stat", 0
    path_mountinfo:     db "/proc/self/mountinfo", 0
    sfx_stat:           db "/stat", 0

    ; meminfo keys
    k_memtotal:         db "MemTotal:", 0
    k_memfree:          db "MemFree:", 0
    k_memavail:         db "MemAvailable:", 0
    k_buffers:          db "Buffers:", 0
    k_cached:           db "Cached:", 0
    k_shmem:            db "Shmem:", 0
    k_sreclaim:         db "SReclaimable:", 0
    k_swaptotal:        db "SwapTotal:", 0
    k_swapfree:         db "SwapFree:", 0

    ; CLI strings
    s_ps:               db "ps", 0
    s_free:             db "free", 0
    s_df:               db "df", 0
    s_sort_rss:         db "--sort=-rss", 0
    s_sort_mem:         db "--sort=-%mem", 0
    s_sort_cpu:         db "--sort=-%cpu", 0
    s_sort_pid:         db "--sort=pid", 0

    ; Headers / labels
    hdr_ps:             db "    PID      RSS      VSZ  %CPU  CMD", 10
    hdr_ps_len          equ $ - hdr_ps

    hdr_free:           db "              total      used      free    shared  buff/cache available", 10
    hdr_free_len        equ $ - hdr_free
    lbl_mem:            db "Mem:    "
    lbl_swap:           db "Swap:   "
    lbl_zram:           db "Zram:   "
    lbl_zram_orig:      db "orig="
    lbl_zram_compr:     db "  compr="
    lbl_zram_mem:       db "  mem="
    lbl_zram_ratio:     db "  ratio="

    hdr_df:             db "Filesystem            Size     Used    Avail  Use%  Mounted on", 10
    hdr_df_len          equ $ - hdr_df

    ; Pseudo-fs types to skip in asm-df (NUL-terminated list, empty ends)
    skip_fs:
        db "tmpfs", 0
        db "devtmpfs", 0
        db "proc", 0
        db "sysfs", 0
        db "devpts", 0
        db "securityfs", 0
        db "pstore", 0
        db "efivarfs", 0
        db "bpf", 0
        db "autofs", 0
        db "mqueue", 0
        db "configfs", 0
        db "fusectl", 0
        db "tracefs", 0
        db "hugetlbfs", 0
        db "debugfs", 0
        db "ramfs", 0
        db "nsfs", 0
        db "binfmt_misc", 0
        db "rpc_pipefs", 0
        db "fuse.portal", 0
        db 0
    pfx_cgroup:         db "cgroup", 0

    err_usage:          db "usage: asm-sysinfo ps|free|df (or invoke via asm-ps, asm-free, asm-df)", 10
    err_usage_len       equ $ - err_usage

    ; Unit suffixes
    units_tbl:          db "BKMGTPE"

section .bss
    alignb 64
    out_pos:            resq 1
    out_buf:            resb OUT_CAP + 64
    file_buf:           resb FILE_CAP + 64
    dents_buf:          resb DENTS_CAP + 64
    small_buf:          resb SMALL_CAP + 64
    path_buf:           resb PATH_CAP
    statfs_buf:         resb 128

    ; ps options & state
    ps_sort:            resq 1      ; 0=pid, 1=-rss/-%mem, 2=-%cpu
    ps_limit:           resq 1      ; 0=unlimited, else N
    ps_uptime_ticks:    resq 1
    ps_count:           resq 1

    ; SoA tables for ps (cache-friendly, 64-byte aligned)
    alignb 64
    p_pid:              resd MAX_PROCS
    alignb 64
    p_rss:              resq MAX_PROCS  ; bytes
    alignb 64
    p_vsz:              resq MAX_PROCS  ; bytes
    alignb 64
    p_cpu10:            resd MAX_PROCS  ; CPU% * 10
    alignb 64
    p_order:            resd MAX_PROCS
    alignb 64
    p_comm:             resb MAX_PROCS * COMM_LEN

section .text
    global _start

; ===========================================================================
; Entry point: dispatch on argv[0] basename or argv[1] subcommand
; ===========================================================================
_start:
    pop r12                 ; argc
    mov r13, rsp            ; argv
    xor eax, eax
    mov [out_pos], rax

    test r12, r12
    jz .usage

    ; Check basename of argv[0]
    mov rdi, [r13]
    call basename_ptr
    ; Check suffix "ps", "free", "df" (also matches "asm-ps", "asm-free", "asm-df")
    mov rdi, rax
    call match_cmd
    cmp eax, 1
    je .run_ps
    cmp eax, 2
    je .run_free
    cmp eax, 3
    je .run_df

    ; Otherwise check argv[1]
    cmp r12, 2
    jl .usage
    mov rdi, [r13 + 8]
    add r13, 8
    dec r12
    call match_cmd
    cmp eax, 1
    je .run_ps
    cmp eax, 2
    je .run_free
    cmp eax, 3
    je .run_df

.usage:
    mov edi, 2
    lea rsi, [err_usage]
    mov edx, err_usage_len
    mov eax, SYS_write
    syscall
    mov edi, 1
    jmp exit_code

.run_ps:
    mov rdi, r12
    mov rsi, r13
    call cmd_ps
    jmp .finish

.run_free:
    call cmd_free
    jmp .finish

.run_df:
    call cmd_df

.finish:
    call flush_out
    xor edi, edi
exit_code:
    mov eax, SYS_exit
    syscall

; rdi = str -> rax = basename pointer
basename_ptr:
    mov rax, rdi
.lp:
    mov cl, [rdi]
    test cl, cl
    jz .done
    cmp cl, '/'
    jne .next
    lea rax, [rdi + 1]
.next:
    inc rdi
    jmp .lp
.done:
    ret

; rdi = cmd name -> eax = 1(ps), 2(free), 3(df), 0(unknown)
match_cmd:
    push rbx
    mov rbx, rdi
    ; skip optional "asm-" prefix
    cmp dword [rbx], 0x2d6d7361     ; "asm-"
    jne .chk
    add rbx, 4
.chk:
    mov rdi, rbx
    lea rsi, [s_ps]
    call streq
    test eax, eax
    jz .m_ps
    mov rdi, rbx
    lea rsi, [s_free]
    call streq
    test eax, eax
    jz .m_free
    mov rdi, rbx
    lea rsi, [s_df]
    call streq
    test eax, eax
    jz .m_df
    xor eax, eax
    pop rbx
    ret
.m_ps:
    mov eax, 1
    pop rbx
    ret
.m_free:
    mov eax, 2
    pop rbx
    ret
.m_df:
    mov eax, 3
    pop rbx
    ret

; ===========================================================================
; String / Memory / Output Helpers (AVX-512BW accelerated)
; ===========================================================================
streq:
    xor ecx, ecx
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

; rdi = haystack, rsi = prefix -> eax = 0 if matches
startswith:
    xor ecx, ecx
.l:
    mov dl, [rsi + rcx]
    test dl, dl
    jz .eq
    mov al, [rdi + rcx]
    cmp al, dl
    jne .ne
    inc rcx
    jmp .l
.eq:
    xor eax, eax
    ret
.ne:
    mov eax, 1
    ret

; AVX-512BW strlen (caller guarantees 64B tail readable or small buffer)
strlen_avx512:
    mov rax, rdi
    vpxorq zmm0, zmm0, zmm0
.lp:
    vpcmpeqb k1, zmm0, [rax]
    kmovq rcx, k1
    test rcx, rcx
    jnz .hit
    add rax, 64
    jmp .lp
.hit:
    tzcnt rcx, rcx
    add rax, rcx
    sub rax, rdi
    ret

; Emit byte in al to out_buf
emit_byte:
    mov rcx, [out_pos]
    cmp rcx, OUT_CAP
    jl .ok
    push rax
    call flush_out
    pop rax
    xor ecx, ecx
.ok:
    lea rdx, [out_buf]
    mov [rdx + rcx], al
    inc rcx
    mov [out_pos], rcx
    ret

; Emit rdx bytes from rsi to out_buf
emit_mem:
    test rdx, rdx
    jz .done
    mov rcx, [out_pos]
    lea r8, [rcx + rdx]
    cmp r8, OUT_CAP
    jle .copy
    push rsi
    push rdx
    call flush_out
    pop rdx
    pop rsi
    xor ecx, ecx
    cmp rdx, OUT_CAP
    jg .direct
.copy:
    lea rdi, [out_buf + rcx]
    add [out_pos], rdx
    mov rcx, rdx
    rep movsb
.done:
    ret
.direct:
    mov eax, SYS_write
    mov edi, 1
    syscall
    ret

; Emit N spaces (rdi = count)
emit_spaces:
    test rdi, rdi
    jle .done
    push rbx
    mov rbx, rdi
.lp:
    mov al, ' '
    call emit_byte
    dec rbx
    jnz .lp
    pop rbx
.done:
    ret

flush_out:
    mov rdx, [out_pos]
    test rdx, rdx
    jz .done
    lea rsi, [out_buf]
    xor r8, r8
.wl:
    cmp r8, rdx
    jge .rst
    push rdx
    push rsi
    push r8
    add rsi, r8
    sub rdx, r8
    mov edi, 1
    mov eax, SYS_write
    syscall
    pop r8
    pop rsi
    pop rdx
    test rax, rax
    jle .rst
    add r8, rax
    jmp .wl
.rst:
    xor eax, eax
    mov [out_pos], rax
.done:
    ret

; Read whole file into buf: rdi = path, rsi = buf, rdx = max_bytes -> rax = bytes_read (<0 err)
read_file:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx
    mov eax, SYS_open
    xor esi, esi            ; O_RDONLY
    xor edx, edx
    syscall
    test rax, rax
    js .err
    mov rbx, rax            ; fd
    xor r8, r8              ; total
.rl:
    mov rdx, r13
    sub rdx, r8
    jle .close
    push r8
    mov eax, SYS_read
    mov edi, ebx
    lea rsi, [r12 + r8]
    syscall
    pop r8
    test rax, rax
    jle .close
    add r8, rax
    jmp .rl
.close:
    push r8
    mov eax, SYS_close
    mov edi, ebx
    syscall
    pop rax
    mov byte [r12 + rax], 0
    pop r13
    pop r12
    pop rbx
    ret
.err:
    pop r13
    pop r12
    pop rbx
    ret

; Skip whitespace (' ', '\t') at rsi -> rsi
skip_ws:
.lp:
    mov al, [rsi]
    cmp al, ' '
    je .adv
    cmp al, 9
    je .adv
    ret
.adv:
    inc rsi
    jmp .lp

; Parse unsigned decimal integer at rsi -> rax, advances rsi
parse_u64:
    xor eax, eax
.lp:
    movzx ecx, byte [rsi]
    sub ecx, '0'
    cmp ecx, 9
    ja .done
    imul rax, rax, 10
    add rax, rcx
    inc rsi
    jmp .lp
.done:
    ret

; Format u64 in rax into buf rdi (right-to-left via stack) -> returns length in rax
fmt_u64:
    push rbx
    mov rbx, rdi
    sub rsp, 32
    lea r8, [rsp + 31]
    mov r9, r8
    test rax, rax
    jnz .lp
    mov byte [rdi], '0'
    mov eax, 1
    add rsp, 32
    pop rbx
    ret
.lp:
    xor edx, edx
    mov ecx, 10
    div rcx
    add dl, '0'
    dec r8
    mov [r8], dl
    test rax, rax
    jnz .lp
    mov rcx, r9
    sub rcx, r8
    mov rax, rcx
    mov rsi, r8
    mov rdi, rbx
    rep movsb
    add rsp, 32
    pop rbx
    ret

; Format u64 in rax right-aligned in width rdi
emit_u64_w:
    push r12
    push r13
    mov r12, rdi
    sub rsp, 32
    mov rdi, rsp
    call fmt_u64
    mov r13, rax
    mov rdi, r12
    sub rdi, r13
    call emit_spaces
    mov rsi, rsp
    mov rdx, r13
    call emit_mem
    add rsp, 32
    pop r13
    pop r12
    ret

; Format bytes in rax as human-readable (1024-base) into buffer rdi -> length in rax
; Example: 0 -> "0B", 4096 -> "4.0K", 12345678 -> "11.8M", 6871947673 -> "6.4G"
fmt_human:
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi            ; output buf
    xor r13d, r13d          ; unit index (0=B, 1=K, 2=M, 3=G, 4=T, 5=P)
    mov rbx, rax            ; integer part
    xor r14d, r14d          ; last remainder
    cmp rbx, 1024
    jb .fmt_int
.scale:
    cmp r13d, 5
    jae .fmt_dec
    cmp rbx, 1024
    jb .fmt_dec
    mov r14, rbx
    and r14d, 1023
    shr rbx, 10
    inc r13d
    jmp .scale
.fmt_int:
    mov rax, rbx
    mov rdi, r12
    call fmt_u64
    lea rcx, [units_tbl]
    mov dl, [rcx + r13]
    mov [r12 + rax], dl
    inc rax
    jmp .done
.fmt_dec:
    cmp rbx, 100
    jae .fmt_int_round
    mov rax, rbx
    mov rdi, r12
    call fmt_u64
    mov rbx, rax            ; len so far
    mov byte [r12 + rbx], '.'
    inc rbx
    ; decimal digit = (r14 * 10 + 512) / 1024, clamped to 9
    mov rax, r14
    imul rax, rax, 10
    add rax, 512
    shr rax, 10
    cmp rax, 9
    jbe .dig_ok
    mov eax, 9
.dig_ok:
    add al, '0'
    mov [r12 + rbx], al
    inc rbx
    lea rcx, [units_tbl]
    mov dl, [rcx + r13]
    mov [r12 + rbx], dl
    inc rbx
    mov rax, rbx
    jmp .done
.fmt_int_round:
    cmp r14d, 512
    jb .fmt_int
    inc rbx
    jmp .fmt_int
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit human-readable bytes (rax) right-aligned in width rdi
emit_human_w:
    push r12
    push r13
    mov r12, rdi
    sub rsp, 32
    mov rdi, rsp
    call fmt_human
    mov r13, rax
    mov rdi, r12
    sub rdi, r13
    call emit_spaces
    mov rsi, rsp
    mov rdx, r13
    call emit_mem
    add rsp, 32
    pop r13
    pop r12
    ret

; Format fixed-point tenths (e.g. 147 -> "14.7") right-aligned in width rdi, value in rax
emit_tenths_w:
    push r12
    push r13
    push r14
    mov r12, rdi
    xor edx, edx
    mov ecx, 10
    div rcx
    mov r14, rdx            ; frac digit
    sub rsp, 32
    mov rdi, rsp
    call fmt_u64
    mov r13, rax
    mov byte [rsp + r13], '.'
    inc r13
    add r14b, '0'
    mov [rsp + r13], r14b
    inc r13
    mov rdi, r12
    sub rdi, r13
    call emit_spaces
    mov rsi, rsp
    mov rdx, r13
    call emit_mem
    add rsp, 32
    pop r14
    pop r13
    pop r12
    ret

; Copy /proc/<pid><suffix> into path_buf
; edi = pid, rsi = suffix string
build_proc_path:
    push rbx
    push r12
    mov r12, rsi
    mov eax, edi
    lea rbx, [path_buf]
    mov dword [rbx], 0x6f72702f     ; "/pro"
    mov word [rbx + 4], 0x2f63      ; "c/"
    lea rdi, [rbx + 6]
    call fmt_u64
    lea rdi, [rbx + 6 + rax]
.cp:
    mov al, [r12]
    mov [rdi], al
    inc r12
    inc rdi
    test al, al
    jnz .cp
    pop r12
    pop rbx
    ret

; Find key in meminfo buffer (file_buf). rdi = key string -> rax = value in kB (0 if missing)
find_meminfo_kb:
    push rbx
    push r12
    mov r12, rdi
    lea rsi, [file_buf]
.line:
    cmp byte [rsi], 0
    je .notfound
    mov rdi, rsi
    push rsi
    mov rsi, r12
    call startswith
    pop rsi
    test eax, eax
    jz .found
    ; advance to next newline (AVX-512BW would be overkill on 1.5KB, tight scan)
.nl:
    mov al, [rsi]
    test al, al
    jz .notfound
    inc rsi
    cmp al, 10
    jne .nl
    jmp .line
.found:
    ; advance past ':'
.colon:
    mov al, [rsi]
    inc rsi
    cmp al, ':'
    jne .colon
    call skip_ws
    call parse_u64
    pop r12
    pop rbx
    ret
.notfound:
    xor eax, eax
    pop r12
    pop rbx
    ret

; ===========================================================================
; cmd_free: /proc/meminfo + /sys/block/zram0/mm_stat
; ===========================================================================
cmd_free:
    push rbp
    mov rbp, rsp
    sub rsp, 96             ; locals: MemTotal..SwapFree in bytes

    lea rdi, [path_meminfo]
    lea rsi, [file_buf]
    mov edx, FILE_CAP
    call read_file
    test rax, rax
    js .done

    ; Parse keys (in kB, shift left 10 for bytes)
    lea rdi, [k_memtotal]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 8], rax      ; MemTotal

    lea rdi, [k_memfree]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 16], rax     ; MemFree

    lea rdi, [k_memavail]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 24], rax     ; MemAvailable

    lea rdi, [k_buffers]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 32], rax     ; Buffers

    lea rdi, [k_cached]
    call find_meminfo_kb
    shl rax, 10
    add [rbp - 32], rax     ; + Cached

    lea rdi, [k_sreclaim]
    call find_meminfo_kb
    shl rax, 10
    add [rbp - 32], rax     ; + SReclaimable -> buff/cache

    lea rdi, [k_shmem]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 40], rax     ; Shmem

    lea rdi, [k_swaptotal]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 48], rax     ; SwapTotal

    lea rdi, [k_swapfree]
    call find_meminfo_kb
    shl rax, 10
    mov [rbp - 56], rax     ; SwapFree

    ; Header
    lea rsi, [hdr_free]
    mov edx, hdr_free_len
    call emit_mem

    ; Mem row
    lea rsi, [lbl_mem]
    mov edx, 8
    call emit_mem
    mov rax, [rbp - 8]      ; total
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 8]      ; used = total - available
    sub rax, [rbp - 24]
    jns .mem_used_ok
    xor eax, eax
.mem_used_ok:
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 16]     ; free
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 40]     ; shared
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 32]     ; buff/cache
    mov edi, 11
    call emit_human_w
    mov rax, [rbp - 24]     ; available
    mov edi, 10
    call emit_human_w
    mov al, 10
    call emit_byte

    ; Swap row
    lea rsi, [lbl_swap]
    mov edx, 8
    call emit_mem
    mov rax, [rbp - 48]     ; total
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 48]     ; used = total - free
    sub rax, [rbp - 56]
    jns .swap_used_ok
    xor eax, eax
.swap_used_ok:
    mov edi, 10
    call emit_human_w
    mov rax, [rbp - 56]     ; free
    mov edi, 10
    call emit_human_w
    mov al, 10
    call emit_byte

    ; Zram row (optional: /sys/block/zram0/mm_stat)
    lea rdi, [path_zram]
    lea rsi, [small_buf]
    mov edx, SMALL_CAP
    call read_file
    test rax, rax
    jle .done

    lea rsi, [small_buf]
    call skip_ws
    call parse_u64
    mov [rbp - 64], rax     ; orig_data_size
    call skip_ws
    call parse_u64
    mov [rbp - 72], rax     ; compr_data_size
    call skip_ws
    call parse_u64
    mov [rbp - 80], rax     ; mem_used_total

    lea rsi, [lbl_zram]
    mov edx, 8
    call emit_mem
    lea rsi, [lbl_zram_orig]
    mov edx, 5
    call emit_mem
    mov rax, [rbp - 64]
    mov edi, 1
    call emit_human_w

    lea rsi, [lbl_zram_compr]
    mov edx, 8
    call emit_mem
    mov rax, [rbp - 72]
    mov edi, 1
    call emit_human_w

    lea rsi, [lbl_zram_mem]
    mov edx, 6
    call emit_mem
    mov rax, [rbp - 80]
    mov edi, 1
    call emit_human_w

    ; ratio = orig * 100 / compr (printed as X.XXx)
    mov rcx, [rbp - 72]
    test rcx, rcx
    jz .zram_nl
    lea rsi, [lbl_zram_ratio]
    mov edx, 8
    call emit_mem
    mov rcx, [rbp - 72]
    mov rax, [rbp - 64]
    imul rax, rax, 100
    xor edx, edx
    div rcx                 ; rax = ratio * 100
    xor edx, edx
    mov ecx, 100
    div rcx                 ; rax = int, rdx = frac (0..99)
    mov rbx, rdx
    mov edi, 1
    call emit_u64_w
    mov al, '.'
    call emit_byte
    mov rax, rbx
    xor edx, edx
    mov ecx, 10
    div rcx
    add al, '0'
    push rdx
    call emit_byte
    pop rdx
    mov al, dl
    add al, '0'
    call emit_byte
    mov al, 'x'
    call emit_byte
.zram_nl:
    mov al, 10
    call emit_byte

.done:
    add rsp, 96
    pop rbp
    ret

; ===========================================================================
; cmd_df: /proc/self/mountinfo + statfs(2)
; ===========================================================================
cmd_df:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    lea rdi, [path_mountinfo]
    lea rsi, [file_buf]
    mov edx, FILE_CAP
    call read_file
    test rax, rax
    js .done

    lea rsi, [hdr_df]
    mov edx, hdr_df_len
    call emit_mem

    lea r12, [file_buf]     ; line cursor
.next_line:
    cmp byte [r12], 0
    je .done

    ; Save line end & NUL-terminate this line in-place
    mov r13, r12
.find_nl:
    mov al, [r13]
    test al, al
    jz .got_eol
    cmp al, 10
    je .got_nl
    inc r13
    jmp .find_nl
.got_nl:
    mov byte [r13], 0
    inc r13
.got_eol:
    ; Parse fields: skip 4 spaces to reach mount_point (field 4)
    mov rsi, r12
    mov ecx, 4
.sk4:
    test ecx, ecx
    jz .at_mp
.sk4_w:
    mov al, [rsi]
    test al, al
    jz .adv_line
    inc rsi
    cmp al, ' '
    jne .sk4_w
    dec ecx
    jmp .sk4
.at_mp:
    mov r14, rsi            ; mount_point start
.mp_end:
    mov al, [rsi]
    test al, al
    jz .adv_line
    cmp al, ' '
    je .mp_term
    inc rsi
    jmp .mp_end
.mp_term:
    mov byte [rsi], 0
    inc rsi

    ; Scan for " - " separator
.find_dash:
    mov al, [rsi]
    test al, al
    jz .adv_line
    cmp al, '-'
    jne .fd_next
    cmp byte [rsi + 1], ' '
    jne .fd_next
    cmp byte [rsi - 1], ' '
    je .at_dash
.fd_next:
    inc rsi
    jmp .find_dash
.at_dash:
    add rsi, 2
    mov r15, rsi            ; fstype start
.ft_end:
    mov al, [rsi]
    test al, al
    jz .adv_line
    cmp al, ' '
    je .ft_term
    inc rsi
    jmp .ft_end
.ft_term:
    mov byte [rsi], 0
    inc rsi
    mov [rsp], rsi          ; source start
.src_end:
    mov al, [rsi]
    test al, al
    jz .src_ok
    cmp al, ' '
    je .src_term
    inc rsi
    jmp .src_end
.src_term:
    mov byte [rsi], 0
.src_ok:

    ; Check if fstype is cgroup*
    mov rdi, r15
    lea rsi, [pfx_cgroup]
    call startswith
    test eax, eax
    jz .adv_line

    ; Check if fstype is in skip_fs list
    lea rbx, [skip_fs]
.skip_lp:
    cmp byte [rbx], 0
    je .keep_fs
    mov rdi, r15
    mov rsi, rbx
    call streq
    test eax, eax
    jz .adv_line
.skip_adv:
    mov al, [rbx]
    inc rbx
    test al, al
    jnz .skip_adv
    jmp .skip_lp

.keep_fs:
    ; Decode \040 etc. in mount_point into path_buf
    mov rsi, r14
    lea rdi, [path_buf]
.dec_mp:
    mov al, [rsi]
    test al, al
    jz .dec_done
    cmp al, '\'
    jne .dec_ch
    movzx ecx, byte [rsi + 1]
    sub ecx, '0'
    cmp ecx, 7
    ja .dec_ch
    movzx edx, byte [rsi + 2]
    sub edx, '0'
    cmp edx, 7
    ja .dec_ch
    movzx eax, byte [rsi + 3]
    sub eax, '0'
    cmp eax, 7
    ja .dec_ch
    shl ecx, 6
    shl edx, 3
    or ecx, edx
    or ecx, eax
    mov [rdi], cl
    add rsi, 4
    inc rdi
    jmp .dec_mp
.dec_ch:
    mov [rdi], al
    inc rsi
    inc rdi
    jmp .dec_mp
.dec_done:
    mov byte [rdi], 0

    ; statfs(path_buf, &statfs_buf)
    mov eax, SYS_statfs
    lea rdi, [path_buf]
    lea rsi, [statfs_buf]
    syscall
    test rax, rax
    js .adv_line

    mov rax, [statfs_buf + 16]  ; f_blocks
    test rax, rax
    jz .adv_line
    mov rcx, [statfs_buf + 8]   ; f_bsize
    imul rax, rcx               ; total bytes
    mov [rsp + 8], rax
    mov rbx, [statfs_buf + 24]  ; f_bfree
    imul rbx, rcx               ; free bytes
    mov rdx, [statfs_buf + 32]  ; f_bavail
    imul rdx, rcx               ; avail bytes
    mov [rsp + 16], rdx
    sub rax, rbx                ; used = total - free
    mov [rsp + 24], rax

    ; Emit source (min width 20)
    mov rdi, [rsp]
    call strlen_avx512
    mov rbx, rax
    mov rsi, [rsp]
    mov rdx, rbx
    call emit_mem
    mov rdi, 20
    sub rdi, rbx
    cmp rdi, 1
    jge .src_pad
    mov edi, 1
.src_pad:
    call emit_spaces

    ; Size, Used, Avail
    mov rax, [rsp + 8]
    mov edi, 6
    call emit_human_w
    mov edi, 2
    call emit_spaces
    mov rax, [rsp + 24]
    mov edi, 7
    call emit_human_w
    mov edi, 2
    call emit_spaces
    mov rax, [rsp + 16]
    mov edi, 7
    call emit_human_w

    ; Use% = ceil(used * 100 / (used + avail))
    mov rcx, [rsp + 24]     ; used
    add rcx, [rsp + 16]     ; used + avail
    xor eax, eax
    test rcx, rcx
    jz .pct_ok
    mov rax, [rsp + 24]
    imul rax, rax, 100
    add rax, rcx
    dec rax
    xor edx, edx
    div rcx
    cmp rax, 100
    jbe .pct_ok
    mov eax, 100
.pct_ok:
    mov edi, 5
    call emit_u64_w
    mov al, '%'
    call emit_byte
    mov edi, 2
    call emit_spaces

    ; Mounted on
    lea rdi, [path_buf]
    call strlen_avx512
    mov rdx, rax
    lea rsi, [path_buf]
    call emit_mem
    mov al, 10
    call emit_byte

.adv_line:
    mov r12, r13
    jmp .next_line

.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ===========================================================================
; cmd_ps: /proc getdents64 + stat + statm + comm
; Flags: -e, -n N, -nN, --sort=-rss, --sort=-%mem, --sort=-%cpu, --sort=pid
; ===========================================================================
cmd_ps:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32

    xor eax, eax
    mov [ps_sort], rax
    mov [ps_limit], rax
    mov [ps_count], rax

    ; Parse args (rdi = argc, rsi = argv)
    mov r12, rdi
    mov r13, rsi
    mov rbx, 1
.arg_lp:
    cmp rbx, r12
    jge .args_done
    mov r14, [r13 + rbx * 8]
    ; -e (no-op, we always show all processes)
    cmp word [r14], 0x652d          ; "-e"
    jne .chk_n
    cmp byte [r14 + 2], 0
    je .arg_next
.chk_n:
    cmp word [r14], 0x6e2d          ; "-n"
    jne .chk_sort
    cmp byte [r14 + 2], 0
    jne .n_inline
    inc rbx
    cmp rbx, r12
    jge .args_done
    mov rsi, [r13 + rbx * 8]
    call parse_u64
    mov [ps_limit], rax
    jmp .arg_next
.n_inline:
    lea rsi, [r14 + 2]
    call parse_u64
    mov [ps_limit], rax
    jmp .arg_next
.chk_sort:
    mov rdi, r14
    lea rsi, [s_sort_rss]
    call streq
    test eax, eax
    jz .set_sort_rss
    mov rdi, r14
    lea rsi, [s_sort_mem]
    call streq
    test eax, eax
    jz .set_sort_rss
    mov rdi, r14
    lea rsi, [s_sort_cpu]
    call streq
    test eax, eax
    jz .set_sort_cpu
    mov rdi, r14
    lea rsi, [s_sort_pid]
    call streq
    test eax, eax
    jz .set_sort_pid
    jmp .arg_next
.set_sort_rss:
    mov qword [ps_sort], 1
    jmp .arg_next
.set_sort_cpu:
    mov qword [ps_sort], 2
    jmp .arg_next
.set_sort_pid:
    mov qword [ps_sort], 0
.arg_next:
    inc rbx
    jmp .arg_lp
.args_done:

    ; Read /proc/uptime -> ps_uptime_ticks (USER_HZ = 100)
    lea rdi, [path_uptime]
    lea rsi, [small_buf]
    mov edx, SMALL_CAP
    call read_file
    xor r14, r14
    test rax, rax
    jle .up_ok
    lea rsi, [small_buf]
    call parse_u64
    imul r14, rax, 100
    cmp byte [rsi], '.'
    jne .up_ok
    inc rsi
    movzx ecx, byte [rsi]
    sub ecx, '0'
    cmp ecx, 9
    ja .up_ok
    imul ecx, ecx, 10
    add r14, rcx
    movzx ecx, byte [rsi + 1]
    sub ecx, '0'
    cmp ecx, 9
    ja .up_ok
    add r14, rcx
.up_ok:
    mov [ps_uptime_ticks], r14

    ; Open /proc directory
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [path_proc]
    mov edx, O_RDONLY | O_DIRECTORY
    xor r10d, r10d
    syscall
    test rax, rax
    js .done
    mov r15, rax            ; proc_fd

.dents_lp:
    mov eax, SYS_getdents64
    mov edi, r15d
    lea rsi, [dents_buf]
    mov edx, DENTS_CAP
    syscall
    test rax, rax
    jle .close_proc
    mov r12, rax            ; bytes in dents_buf
    xor r13d, r13d          ; offset

.ent_lp:
    cmp r13, r12
    jge .dents_lp
    lea rbx, [dents_buf + r13]
    movzx ecx, word [rbx + 16]  ; d_reclen
    add r13, rcx

    ; d_name starts at rbx + 19; check all ASCII digits
    lea rsi, [rbx + 19]
    movzx eax, byte [rsi]
    sub eax, '0'
    cmp eax, 9
    ja .ent_lp
    ; Validate entire name is digits and parse PID
    xor r14d, r14d
.pid_chk:
    movzx eax, byte [rsi]
    test al, al
    jz .pid_ok
    sub eax, '0'
    cmp eax, 9
    ja .ent_lp
    imul r14d, r14d, 10
    add r14d, eax
    inc rsi
    jmp .pid_chk
.pid_ok:
    mov rbx, [ps_count]
    cmp rbx, MAX_PROCS
    jge .close_proc

    ; Read /proc/<pid>/stat
    mov edi, r14d
    lea rsi, [sfx_stat]
    call build_proc_path
    lea rdi, [path_buf]
    lea rsi, [small_buf]
    mov edx, SMALL_CAP
    call read_file
    test rax, rax
    jle .ent_lp

    ; Find first '(' and last ')' in small_buf (comm lives between them)
    lea rsi, [small_buf]
    xor r8, r8              ; comm start (after '(')
    xor rdx, rdx            ; after last ')'
.find_rp:
    mov cl, [rsi]
    test cl, cl
    jz .got_rp
    cmp cl, '('
    jne .frp_c
    test r8, r8
    jnz .frp_c
    lea r8, [rsi + 1]
.frp_c:
    cmp cl, ')'
    jne .frp_n
    lea rdx, [rsi + 1]
.frp_n:
    inc rsi
    jmp .find_rp
.got_rp:
    test rdx, rdx
    jz .ent_lp
    test r8, r8
    jz .ent_lp
    mov [rsp + 24], r8      ; save comm start
    ; Copy comm from (r8 .. rdx-1) into p_comm[rbx]
    mov r9, rdx
    dec r9                  ; points to last ')'
    sub r9, r8              ; comm length
    cmp r9, COMM_LEN - 1
    jbe .clen_ok
    mov r9d, COMM_LEN - 1
.clen_ok:
    imul rdi, rbx, COMM_LEN
    lea rdi, [p_comm + rdi]
    xor ecx, ecx
.cp_comm:
    cmp ecx, r9d
    jae .comm_done
    mov al, [r8 + rcx]
    mov [rdi + rcx], al
    inc ecx
    jmp .cp_comm
.comm_done:
    mov byte [rdi + rcx], 0

    mov rsi, rdx
    ; After ')', tokens: 0=state, 1..10=(10 fields), 11=utime, 12=stime, 13..18=(6), 19=starttime, 20=vsize, 21=rss
    call skip_ws
    mov ecx, 11
.sk_t1:
    call .skip_tok
    dec ecx
    jnz .sk_t1
    call skip_ws
    call parse_u64
    mov [rsp], rax          ; utime
    call skip_ws
    call parse_u64
    add [rsp], rax          ; utime + stime
    ; skip tokens 13..18 (6 tokens)
    mov ecx, 6
.sk_t2:
    call .skip_tok
    dec ecx
    jnz .sk_t2
    call skip_ws
    call parse_u64
    mov [rsp + 8], rax      ; starttime
    call skip_ws
    call parse_u64
    mov r8, rax             ; VSZ bytes (field 23)
    call skip_ws
    call parse_u64
    shl rax, 12             ; RSS bytes (field 24 * 4096)
    mov r9, rax

    ; Compute cpu10 = (total_ticks * 1000) / max(1, uptime - starttime)
    mov rcx, [ps_uptime_ticks]
    sub rcx, [rsp + 8]
    cmp rcx, 1
    jg .cpu_div
    mov ecx, 1
.cpu_div:
    mov rax, [rsp]
    imul rax, rax, 1000
    xor edx, edx
    div rcx
    cmp rax, 9999
    jbe .cpu_ok
    mov eax, 9999
.cpu_ok:
    ; Store SoA fields
    lea rdi, [p_pid]
    mov [rdi + rbx * 4], r14d
    lea rdi, [p_vsz]
    mov [rdi + rbx * 8], r8
    lea rdi, [p_rss]
    mov [rdi + rbx * 8], r9
    lea rdi, [p_cpu10]
    mov [rdi + rbx * 4], eax
    lea rdi, [p_order]
    mov [rdi + rbx * 4], ebx

    inc rbx
    mov [ps_count], rbx
    jmp .ent_lp

.skip_tok:
    call skip_ws
.st_l:
    mov al, [rsi]
    test al, al
    jz .st_d
    cmp al, ' '
    je .st_d
    inc rsi
    jmp .st_l
.st_d:
    ret

.close_proc:
    mov eax, SYS_close
    mov edi, r15d
    syscall

    ; Sort p_order if ps_sort != 0 (insertion sort: fast on ~300 procs, zero recursion/stack)
    mov r12, [ps_count]
    cmp r12, 1
    jle .emit_ps
    mov r14, [ps_sort]
    test r14, r14
    jz .emit_ps

    mov rbx, 1              ; i = 1
.ins_i:
    cmp rbx, r12
    jge .emit_ps
    lea rdi, [p_order]
    mov r15d, [rdi + rbx * 4]   ; key_idx
    ; key_val
    cmp r14, 1
    je .k_rss
    lea rcx, [p_cpu10]
    mov r8d, [rcx + r15 * 4]
    jmp .k_ok
.k_rss:
    lea rcx, [p_rss]
    mov r8, [rcx + r15 * 8]
.k_ok:
    mov r13, rbx            ; j = i
.ins_j:
    test r13, r13
    jz .ins_put
    lea rdi, [p_order]
    mov r9d, [rdi + (r13 - 1) * 4]
    cmp r14, 1
    je .c_rss
    lea rcx, [p_cpu10]
    mov r10d, [rcx + r9 * 4]
    jmp .c_cmp
.c_rss:
    lea rcx, [p_rss]
    mov r10, [rcx + r9 * 8]
.c_cmp:
    cmp r10, r8             ; descending: stop if prev >= key
    jae .ins_put
    mov [rdi + r13 * 4], r9d
    dec r13
    jmp .ins_j
.ins_put:
    lea rdi, [p_order]
    mov [rdi + r13 * 4], r15d
    inc rbx
    jmp .ins_i

.emit_ps:
    lea rsi, [hdr_ps]
    mov edx, hdr_ps_len
    call emit_mem

    mov r12, [ps_count]
    mov rax, [ps_limit]
    test rax, rax
    jz .lim_ok
    cmp rax, r12
    jae .lim_ok
    mov r12, rax
.lim_ok:
    xor ebx, ebx
.row_lp:
    cmp rbx, r12
    jge .done
    lea rdi, [p_order]
    mov r14d, [rdi + rbx * 4]   ; idx

    ; PID (width 7)
    lea rdi, [p_pid]
    mov eax, [rdi + r14 * 4]
    mov edi, 7
    call emit_u64_w

    ; RSS (width 9)
    lea rdi, [p_rss]
    mov rax, [rdi + r14 * 8]
    mov edi, 9
    call emit_human_w

    ; VSZ (width 9)
    lea rdi, [p_vsz]
    mov rax, [rdi + r14 * 8]
    mov edi, 9
    call emit_human_w

    ; %CPU (width 6)
    lea rdi, [p_cpu10]
    mov eax, [rdi + r14 * 4]
    mov edi, 6
    call emit_tenths_w

    mov edi, 2
    call emit_spaces

    ; CMD
    imul r15, r14, COMM_LEN
    lea r15, [p_comm + r15]
    mov rsi, r15
    xor edx, edx
.cmd_len:
    cmp byte [rsi + rdx], 0
    je .cmd_ok
    inc edx
    jmp .cmd_len
.cmd_ok:
    call emit_mem
    mov al, 10
    call emit_byte

    inc rbx
    jmp .row_lp

.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
