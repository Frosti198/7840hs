; asm-du: Zero-libc x86-64 NASM replacement for du
; Features:
;   - raw openat(O_DIRECTORY|O_RDONLY) + getdents64 + statx(AT_SYMLINK_NOFOLLOW)
;   - open-addressing inode hash table (dedups hardlinks when stx_nlink > 1)
;   - -s (summarize), -h (human-readable), -d N / --max-depth=N, --sort (desc)
;   - divisionless decimal formatting (Granlund-Montgomery mul + shr)
;   - iterative quicksort for --sort (replaces `du -sh * | sort -rh`)

BITS 64
DEFAULT REL

%define SYS_write           1
%define SYS_close           3
%define SYS_getdents64      217
%define SYS_exit_group      231
%define SYS_openat          257
%define SYS_statx           332

%define AT_FDCWD            -100
%define AT_SYMLINK_NOFOLLOW 0x100
%define O_RDONLY            0
%define O_DIRECTORY         0x10000

%define STATX_TYPE          0x001
%define STATX_NLINK         0x004
%define STATX_INO           0x100
%define STATX_BLOCKS        0x400
%define STATX_NEED          (STATX_TYPE | STATX_NLINK | STATX_INO | STATX_BLOCKS)

%define STX_NLINK_OFF       0x10
%define STX_MODE_OFF        0x1c
%define STX_INO_OFF         0x20
%define STX_BLOCKS_OFF      0x30
%define STX_DEV_MAJ_OFF     0x88
%define STX_DEV_MIN_OFF     0x8c

%define S_IFMT              0xF000
%define S_IFDIR             0x4000

%define DT_UNKNOWN          0
%define DT_DIR              4

%define DIRBUF_CAP          16384
%define OUT_CAP             65536
%define PATH_CAP            8192
%define MAX_START_PATHS     2048
%define MAX_RECURSE_DEPTH   256

; Inode hash table: 262144 slots * 16 bytes = 4 MiB in .bss (0 bytes on disk!)
%define HT_SLOTS            262144
%define HT_MASK             (HT_SLOTS - 1)

; Result table for --sort: up to 32768 entries, 2 MiB path arena
%define MAX_RESULTS         32768
%define RES_ARENA_CAP       2097152

section .rodata
    dot_path:       db ".", 0
    opt_max_depth:  db "--max-depth=", 0
    opt_max_depth2: db "--max-depth", 0
    opt_sort:       db "--sort", 0
    opt_dashdash:   db "--", 0

    err_arg:        db "asm-du: invalid or missing argument", 10
    err_arg_len     equ $ - err_arg

section .bss
    alignb 64
    out_buf:        resb OUT_CAP
    out_pos:        resq 1

    alignb 64
    path_buf:       resb PATH_CAP

    alignb 64
    statx_buf:      resb 256

    alignb 64
    ; Hash table slot: [ino: u64, dev: u64]
    ht_table:       resq (HT_SLOTS * 2)

    alignb 64
    res_size:       resq MAX_RESULTS
    alignb 64
    res_off:        resd MAX_RESULTS
    alignb 64
    res_len:        resw MAX_RESULTS
    alignb 64
    res_order:      resd MAX_RESULTS
    alignb 64
    res_arena:      resb RES_ARENA_CAP
    alignb 64
    qsort_stack:    resd 1024

    res_count:      resq 1
    res_arena_pos:  resq 1

    flag_human:     resq 1
    flag_sort:      resq 1
    max_depth:      resq 1      ; default 0x7FFFFFFF; -s sets 0
    exit_code:      resq 1

    start_count:    resq 1
    start_paths:    resq MAX_START_PATHS

section .text
    global _start

; ---------------------------------------------------------------------------
; Output buffering helpers
; ---------------------------------------------------------------------------
flush_out:
    mov  rdx, [out_pos]
    test rdx, rdx
    jz   .done
    xor  r8, r8
.wloop:
    cmp  r8, rdx
    jae  .reset
    mov  eax, SYS_write
    mov  edi, 1
    lea  rsi, [out_buf + r8]
    push rdx
    sub  rdx, r8
    syscall
    pop  rdx
    test rax, rax
    jle  .reset
    add  r8, rax
    jmp  .wloop
.reset:
    mov  qword [out_pos], 0
.done:
    ret

ensure_out:
    cmp  qword [out_pos], OUT_CAP - 512
    jb   .ok
    call flush_out
.ok:
    ret

align 16
emit_bytes:
    mov  rax, [out_pos]
    lea  rcx, [rax + rdx]
    cmp  rcx, OUT_CAP
    jbe  .copy
    push rsi
    push rdx
    call flush_out
    pop  rdx
    pop  rsi
    cmp  rdx, OUT_CAP
    jb   .copy_zero
    mov  eax, SYS_write
    mov  edi, 1
    syscall
    ret
.copy_zero:
    xor  eax, eax
.copy:
    lea  rdi, [out_buf + rax]
    mov  rcx, rdx
    add  rax, rdx
    rep  movsb
    mov  [out_pos], rax
    ret

emit_char:
    mov  rcx, [out_pos]
    cmp  rcx, OUT_CAP
    jb   .put
    push rax
    call flush_out
    pop  rax
    xor  ecx, ecx
.put:
    mov  [out_buf + rcx], al
    inc  rcx
    mov  [out_pos], rcx
    ret

; Divisionless u64 decimal printer (Granlund-Montgomery mul + shr)
align 16
emit_u64:
    sub  rsp, 32
    lea  r8, [rsp + 31]
    mov  r9, 0xCCCCCCCCCCCCCCCD
    test rax, rax
    jnz  .lp
    dec  r8
    mov  byte [r8], '0'
    jmp  .out
.lp:
    mov  r10, rax
    mul  r9
    shr  rdx, 3
    lea  rcx, [rdx + rdx * 4]
    add  rcx, rcx
    sub  r10, rcx
    add  r10b, '0'
    dec  r8
    mov  [r8], r10b
    mov  rax, rdx
    test rax, rax
    jnz  .lp
.out:
    mov  rsi, r8
    lea  rdx, [rsp + 31]
    sub  rdx, r8
    call emit_bytes
    add  rsp, 32
    ret

; Emit human-readable size from 512-byte blocks in rdi
; Output: "0", "512", "4.0K", "12K", "1.5M", "23M", "2.1G", "1.0T"
emit_human_blocks:
    push rbx
    push r12
    push r13

    mov  rbx, rdi
    shl  rbx, 9                 ; bytes = blocks * 512
    test rbx, rbx
    jnz  .nonzero
    mov  al, '0'
    call emit_char
    jmp  .done

.nonzero:
    cmp  rbx, 1024
    jae  .scaled
    mov  rax, rbx
    call emit_u64
    jmp  .done

.scaled:
    ; Shift down by 10 until < 1024 or unit == 'T'
    xor  r13d, r13d             ; rem
    mov  r12b, 'K'
    mov  r13, rbx
    and  r13, 1023
    shr  rbx, 10
    cmp  rbx, 1024
    jb   .fmt
    mov  r12b, 'M'
    mov  r13, rbx
    and  r13, 1023
    shr  rbx, 10
    cmp  rbx, 1024
    jb   .fmt
    mov  r12b, 'G'
    mov  r13, rbx
    and  r13, 1023
    shr  rbx, 10
    cmp  rbx, 1024
    jb   .fmt
    mov  r12b, 'T'
    mov  r13, rbx
    and  r13, 1023
    shr  rbx, 10

.fmt:
    ; If integer part < 10, emit "<int>.<tenth><unit>" (rounded)
    cmp  rbx, 10
    jae  .no_dec
    ; tenth = ((r13 * 10) + 512) >> 10
    lea  rax, [r13 + r13 * 4]
    lea  rax, [rax * 2 + 512]
    shr  rax, 10
    cmp  rax, 10
    jb   .emit_dec
    xor  eax, eax
    inc  rbx
    cmp  rbx, 10
    jae  .no_dec
.emit_dec:
    push rax
    mov  rax, rbx
    call emit_u64
    mov  al, '.'
    call emit_char
    pop  rax
    add  al, '0'
    call emit_char
    mov  al, r12b
    call emit_char
    jmp  .done

.no_dec:
    ; Round up if remainder >= 512
    cmp  r13, 512
    jb   .emit_int
    inc  rbx
.emit_int:
    mov  rax, rbx
    call emit_u64
    mov  al, r12b
    call emit_char

.done:
    pop  r13
    pop  r12
    pop  rbx
    ret

; Emit one result entry: rdi = blocks (512B), rsi = path_ptr, rdx = path_len
emit_entry:
    push rsi
    push rdx
    push rdi
    call ensure_out
    pop  rdi
    cmp  qword [flag_human], 0
    jne  .human
    ; Default GNU du unit: 1024-byte blocks = (blocks + 1) >> 1
    lea  rax, [rdi + 1]
    shr  rax, 1
    call emit_u64
    jmp  .sep
.human:
    call emit_human_blocks
.sep:
    mov  al, 9                  ; '\t'
    call emit_char
    pop  rdx
    pop  rsi
    call emit_bytes
    mov  al, 10
    call emit_char
    ret

; Record result (either store for --sort or emit immediately)
; rdi = blocks (512B), rsi = path_ptr, rdx = path_len
record_result:
    cmp  qword [flag_sort], 0
    je   emit_entry

    mov  r8, [res_count]
    cmp  r8, MAX_RESULTS
    jae  .done
    mov  r9, [res_arena_pos]
    lea  r10, [r9 + rdx]
    cmp  r10, RES_ARENA_CAP
    jae  .done

    mov  [res_size + r8 * 8], rdi
    mov  [res_off + r8 * 4], r9d
    mov  [res_len + r8 * 2], dx
    mov  [res_order + r8 * 4], r8d

    lea  rdi, [res_arena + r9]
    mov  rcx, rdx
    rep  movsb
    mov  [res_arena_pos], r10
    inc  r8
    mov  [res_count], r8
.done:
    ret

; ---------------------------------------------------------------------------
; String helpers
; ---------------------------------------------------------------------------
streq:
.lp:
    mov  al, [rdi]
    mov  dl, [rsi]
    cmp  al, dl
    jne  .ne
    test al, al
    jz   .eq
    inc  rdi
    inc  rsi
    jmp  .lp
.eq:
    mov  eax, 1
    ret
.ne:
    xor  eax, eax
    ret

; starts_with(rdi = str, rsi = prefix) -> eax = 1 if match else 0
starts_with:
.lp:
    mov  al, [rsi]
    test al, al
    jz   .yes
    cmp  al, [rdi]
    jne  .no
    inc  rdi
    inc  rsi
    jmp  .lp
.yes:
    mov  eax, 1
    ret
.no:
    xor  eax, eax
    ret

parse_u64:
    xor  eax, eax
    xor  ecx, ecx
    cmp  byte [rdi], 0
    je   .bad
.lp:
    movzx edx, byte [rdi]
    test edx, edx
    jz   .ok
    sub  edx, '0'
    cmp  edx, 9
    ja   .bad
    lea  rax, [rax + rax * 4]
    lea  rax, [rdx + rax * 2]
    inc  rdi
    jmp  .lp
.ok:
    mov  ecx, 1
    ret
.bad:
    xor  ecx, ecx
    ret

; ---------------------------------------------------------------------------
; Hardlink deduplication hash table (open addressing, linear probing)
; ht_seen_or_insert(rdi = ino, rsi = dev) -> eax = 1 if already seen, 0 if new
; ---------------------------------------------------------------------------
align 16
ht_seen_or_insert:
    test rdi, rdi
    jz   .new                   ; ino == 0 shouldn't happen; never block
    ; SplitMix-style fast hash
    mov  rax, rdi
    xor  rax, rsi
    mov  rcx, 0x9E3779B97F4A7C15
    imul rax, rcx
    shr  rax, 46                ; top 18 bits -> index in [0, 262143]
    and  eax, HT_MASK
    mov  r8d, 4096              ; max probe bound to avoid hang if full
    lea  r9, [ht_table]
.probe:
    mov  r10, rax
    shl  r10, 4                 ; slot offset = idx * 16
    mov  r11, [r9 + r10]        ; stored ino
    test r11, r11
    jz   .insert
    cmp  r11, rdi
    jne  .next
    cmp  [r9 + r10 + 8], rsi
    je   .seen
.next:
    inc  eax
    and  eax, HT_MASK
    dec  r8d
    jnz  .probe
.new:
    xor  eax, eax
    ret
.insert:
    mov  [r9 + r10], rdi
    mov  [r9 + r10 + 8], rsi
    xor  eax, eax
    ret
.seen:
    mov  eax, 1
    ret

; ---------------------------------------------------------------------------
; Recursive directory size accumulator
; walk_dir(edi = dir_fd, rsi = base_len, rdx = depth) -> rax = total 512B blocks
; ---------------------------------------------------------------------------
walk_dir:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub  rsp, DIRBUF_CAP + 32

    cmp  rdx, MAX_RECURSE_DEPTH
    ja   .ret_zero

    mov  ebx, edi                       ; ebx = dir_fd
    mov  r12, rsi                       ; r12 = base_len in path_buf
    mov  [rsp + DIRBUF_CAP + 0], rdx    ; depth
    mov  qword [rsp + DIRBUF_CAP + 8], 0 ; total_blocks

.read_loop:
    mov  eax, SYS_getdents64
    mov  edi, ebx
    mov  rsi, rsp
    mov  edx, DIRBUF_CAP
    syscall
    test rax, rax
    jle  .done
    mov  r14, rax                       ; bytes read
    xor  r15d, r15d                     ; offset

.ent_loop:
    cmp  r15, r14
    jae  .read_loop

    lea  r13, [rsp + r15]               ; linux_dirent64*
    movzx eax, word [r13 + 16]          ; d_reclen
    mov  [rsp + DIRBUF_CAP + 16], rax
    movzx r11d, byte [r13 + 18]         ; d_type
    lea  rdi, [r13 + 19]                ; d_name

    ; Skip "." and ".."
    cmp  byte [rdi], '.'
    jne  .stat_ent
    cmp  byte [rdi + 1], 0
    je   .next_ent
    cmp  byte [rdi + 1], '.'
    jne  .stat_ent
    cmp  byte [rdi + 2], 0
    je   .next_ent

.stat_ent:
    ; statx(dir_fd, d_name, AT_SYMLINK_NOFOLLOW, STATX_NEED, &statx_buf)
    push r11
    mov  eax, SYS_statx
    mov  edi, ebx
    lea  rsi, [r13 + 19]
    mov  edx, AT_SYMLINK_NOFOLLOW
    mov  r10d, STATX_NEED
    lea  r8, [statx_buf]
    syscall
    pop  r11
    test rax, rax
    js   .next_ent

    movzx eax, word [statx_buf + STX_MODE_OFF]
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .is_dir

    ; Non-directory: deduplicate hardlinks if nlink > 1
    mov  eax, [statx_buf + STX_NLINK_OFF]
    cmp  eax, 1
    jbe  .add_file_blocks
    mov  rdi, [statx_buf + STX_INO_OFF]
    mov  esi, [statx_buf + STX_DEV_MAJ_OFF]
    shl  rsi, 32
    mov  eax, [statx_buf + STX_DEV_MIN_OFF]
    or   rsi, rax
    call ht_seen_or_insert
    test eax, eax
    jnz  .next_ent                      ; already counted this inode

.add_file_blocks:
    mov  rax, [statx_buf + STX_BLOCKS_OFF]
    add  [rsp + DIRBUF_CAP + 8], rax
    jmp  .next_ent

.is_dir:
    ; Save dir's own stx_blocks before recursing (statx_buf is global!)
    mov  rax, [statx_buf + STX_BLOCKS_OFF]
    mov  [rsp + DIRBUF_CAP + 24], rax

    ; Append child dir name to path_buf
    lea  rdi, [path_buf + r12]
    mov  rcx, r12
    test r12, r12
    jz   .cp_name
    cmp  byte [path_buf + r12 - 1], '/'
    je   .cp_name
    cmp  rcx, PATH_CAP - 2
    jae  .add_dir_own
    mov  byte [rdi], '/'
    inc  rdi
    inc  rcx
.cp_name:
    lea  rsi, [r13 + 19]
.cp_lp:
    mov  al, [rsi]
    test al, al
    jz   .cp_done
    cmp  rcx, PATH_CAP - 1
    jae  .add_dir_own
    mov  [rdi], al
    inc  rsi
    inc  rdi
    inc  rcx
    jmp  .cp_lp
.cp_done:
    mov  byte [rdi], 0

    ; Open child dir via openat(parent_fd, d_name)
    push rcx
    mov  eax, SYS_openat
    mov  edi, ebx
    lea  rsi, [r13 + 19]
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    pop  rcx
    test rax, rax
    js   .add_dir_own_restore

    ; Recurse
    push rax
    push rcx
    mov  edi, eax
    mov  rsi, rcx
    mov  rdx, [rsp + 16 + DIRBUF_CAP + 0]
    inc  rdx
    call walk_dir
    add  rax, [rsp + 16 + DIRBUF_CAP + 24]  ; child_total += child_own_blocks
    add  [rsp + 16 + DIRBUF_CAP + 8], rax   ; parent_total += child_total
    pop  rcx
    pop  rdi
    push rax
    push rcx
    mov  eax, SYS_close
    syscall
    pop  rcx
    pop  rax

    ; Record child dir if (depth + 1) <= max_depth
    mov  rdx, [rsp + DIRBUF_CAP + 0]
    inc  rdx
    cmp  rdx, [max_depth]
    ja   .restore_path
    mov  rdi, rax
    lea  rsi, [path_buf]
    mov  rdx, rcx
    call record_result
    jmp  .restore_path

.add_dir_own_restore:
    mov  rax, [rsp + DIRBUF_CAP + 24]
    add  [rsp + DIRBUF_CAP + 8], rax
.restore_path:
    mov  byte [path_buf + r12], 0
    jmp  .next_ent

.add_dir_own:
    mov  rax, [rsp + DIRBUF_CAP + 24]
    add  [rsp + DIRBUF_CAP + 8], rax

.next_ent:
    add  r15, [rsp + DIRBUF_CAP + 16]
    jmp  .ent_loop

.done:
    mov  rax, [rsp + DIRBUF_CAP + 8]
    add  rsp, DIRBUF_CAP + 32
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

.ret_zero:
    xor  eax, eax
    add  rsp, DIRBUF_CAP + 32
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

; ---------------------------------------------------------------------------
; Iterative quicksort descending by res_size on res_order[0..res_count-1]
; ---------------------------------------------------------------------------
sort_results_desc:
    mov  rcx, [res_count]
    cmp  rcx, 2
    jb   .done

    lea  r12, [qsort_stack]
    xor  r13d, r13d             ; stack top (in dwords)
    mov  dword [r12], 0
    mov  eax, ecx
    dec  eax
    mov  [r12 + 4], eax
    mov  r13d, 2

.pop_range:
    test r13d, r13d
    jz   .done
    sub  r13d, 2
    mov  r14d, [r12 + r13 * 4]      ; lo
    mov  r15d, [r12 + r13 * 4 + 4]  ; hi
    cmp  r14d, r15d
    jge  .pop_range

    ; Pivot = res_size[res_order[(lo + hi) / 2]]
    mov  eax, r14d
    add  eax, r15d
    shr  eax, 1
    mov  eax, [res_order + rax * 4]
    mov  r8, [res_size + rax * 8]   ; pivot size

    mov  esi, r14d                  ; i = lo
    mov  edi, r15d                  ; j = hi

.part_loop:
.inc_i:
    mov  eax, [res_order + rsi * 4]
    cmp  [res_size + rax * 8], r8
    ja   .i_next
    jmp  .dec_j
.i_next:
    inc  esi
    jmp  .inc_i

.dec_j:
    mov  eax, [res_order + rdi * 4]
    cmp  [res_size + rax * 8], r8
    jb   .j_next
    jmp  .chk_swap
.j_next:
    dec  edi
    jmp  .dec_j

.chk_swap:
    cmp  esi, edi
    jg   .part_done
    mov  eax, [res_order + rsi * 4]
    mov  edx, [res_order + rdi * 4]
    mov  [res_order + rsi * 4], edx
    mov  [res_order + rdi * 4], eax
    inc  esi
    dec  edi
    cmp  esi, edi
    jle  .part_loop

.part_done:
    cmp  r14d, edi
    jge  .chk_right
    mov  [r12 + r13 * 4], r14d
    mov  [r12 + r13 * 4 + 4], edi
    add  r13d, 2
.chk_right:
    cmp  esi, r15d
    jge  .pop_range
    mov  [r12 + r13 * 4], esi
    mov  [r12 + r13 * 4 + 4], r15d
    add  r13d, 2
    jmp  .pop_range

.done:
    ret

; ---------------------------------------------------------------------------
; Copy starting path into path_buf -> rax = len
; ---------------------------------------------------------------------------
copy_start_path:
    xor  rcx, rcx
    lea  rsi, [path_buf]
.lp:
    mov  al, [rdi + rcx]
    test al, al
    jz   .done
    cmp  rcx, PATH_CAP - 1
    jae  .done
    mov  [rsi + rcx], al
    inc  rcx
    jmp  .lp
.done:
    mov  byte [rsi + rcx], 0
    mov  rax, rcx
    ret

; ---------------------------------------------------------------------------
; Entry Point
; ---------------------------------------------------------------------------
_start:
    mov  r12, [rsp]             ; argc
    lea  r13, [rsp + 8]         ; argv

    mov  qword [flag_human], 0
    mov  qword [flag_sort], 0
    mov  qword [max_depth], 0x7FFFFFFF
    mov  qword [start_count], 0
    mov  qword [res_count], 0
    mov  qword [res_arena_pos], 0
    mov  qword [exit_code], 0

    mov  rbx, 1
    xor  r14d, r14d             ; after "--"
.parse_args:
    cmp  rbx, r12
    jae  .parse_done
    mov  rsi, [r13 + rbx * 8]

    test r14d, r14d
    jnz  .add_path

    cmp  byte [rsi], '-'
    jne  .add_path
    cmp  byte [rsi + 1], 0
    je   .add_path

    ; --
    mov  rdi, rsi
    lea  rsi, [opt_dashdash]
    call streq
    test eax, eax
    jz   .chk_sort
    mov  r14d, 1
    inc  rbx
    jmp  .parse_args

.chk_sort:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_sort]
    call streq
    test eax, eax
    jz   .chk_max_depth_eq
    mov  qword [flag_sort], 1
    inc  rbx
    jmp  .parse_args

.chk_max_depth_eq:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_max_depth]
    call starts_with
    test eax, eax
    jz   .chk_max_depth_sp
    mov  rdi, [r13 + rbx * 8]
    add  rdi, 12                ; skip "--max-depth="
    call parse_u64
    test ecx, ecx
    jz   .arg_err
    mov  [max_depth], rax
    inc  rbx
    jmp  .parse_args

.chk_max_depth_sp:
    mov  rdi, [r13 + rbx * 8]
    lea  rsi, [opt_max_depth2]
    call streq
    test eax, eax
    jz   .chk_short_flags
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rdi, [r13 + rbx * 8]
    call parse_u64
    test ecx, ecx
    jz   .arg_err
    mov  [max_depth], rax
    inc  rbx
    jmp  .parse_args

.chk_short_flags:
    mov  rsi, [r13 + rbx * 8]
    inc  rsi                    ; skip '-'
    cmp  byte [rsi], '-'
    je   .arg_err
.sf_loop:
    mov  al, [rsi]
    test al, al
    jz   .sf_next
    cmp  al, 's'
    je   .sf_s
    cmp  al, 'h'
    je   .sf_h
    cmp  al, 'd'
    je   .sf_d
    jmp  .arg_err
.sf_s:
    mov  qword [max_depth], 0
    inc  rsi
    jmp  .sf_loop
.sf_h:
    mov  qword [flag_human], 1
    inc  rsi
    jmp  .sf_loop
.sf_d:
    inc  rsi
    cmp  byte [rsi], 0
    jne  .sf_d_inline
    inc  rbx
    cmp  rbx, r12
    jae  .arg_err
    mov  rdi, [r13 + rbx * 8]
    jmp  .sf_d_parse
.sf_d_inline:
    mov  rdi, rsi
.sf_d_parse:
    call parse_u64
    test ecx, ecx
    jz   .arg_err
    mov  [max_depth], rax
.sf_next:
    inc  rbx
    jmp  .parse_args

.add_path:
    mov  rcx, [start_count]
    cmp  rcx, MAX_START_PATHS
    jae  .arg_err
    mov  rax, [r13 + rbx * 8]
    mov  [start_paths + rcx * 8], rax
    inc  rcx
    mov  [start_count], rcx
    inc  rbx
    jmp  .parse_args

.parse_done:
    cmp  qword [start_count], 0
    jne  .run_paths
    lea  rax, [dot_path]
    mov  [start_paths], rax
    mov  qword [start_count], 1

.run_paths:
    xor  r15, r15
.path_loop:
    cmp  r15, [start_count]
    jae  .maybe_sort

    mov  rdi, [start_paths + r15 * 8]
    mov  eax, SYS_statx
    mov  rsi, rdi
    mov  edi, AT_FDCWD
    mov  edx, AT_SYMLINK_NOFOLLOW
    mov  r10d, STATX_NEED
    lea  r8, [statx_buf]
    syscall
    test rax, rax
    js   .start_err

    mov  rdi, [start_paths + r15 * 8]
    call copy_start_path
    mov  r12, rax               ; start path len

    mov  r14, [statx_buf + STX_BLOCKS_OFF]  ; own blocks
    movzx eax, word [statx_buf + STX_MODE_OFF]
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .start_is_dir

    ; Start path is a non-directory: check hardlink dedup
    mov  eax, [statx_buf + STX_NLINK_OFF]
    cmp  eax, 1
    jbe  .emit_start
    mov  rdi, [statx_buf + STX_INO_OFF]
    mov  esi, [statx_buf + STX_DEV_MAJ_OFF]
    shl  rsi, 32
    mov  eax, [statx_buf + STX_DEV_MIN_OFF]
    or   rsi, rax
    call ht_seen_or_insert
    test eax, eax
    jnz  .next_path
    jmp  .emit_start

.start_is_dir:
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    lea  rsi, [path_buf]
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .start_err

    push rax
    mov  edi, eax
    mov  rsi, r12
    xor  edx, edx               ; depth = 0
    call walk_dir
    add  r14, rax
    pop  rdi
    mov  eax, SYS_close
    syscall

.emit_start:
    mov  rdi, r14
    lea  rsi, [path_buf]
    mov  rdx, r12
    call record_result
    jmp  .next_path

.start_err:
    mov  qword [exit_code], 1
.next_path:
    inc  r15
    jmp  .path_loop

.maybe_sort:
    cmp  qword [flag_sort], 0
    je   .finish
    call sort_results_desc

    xor  r15, r15
.print_sorted:
    cmp  r15, [res_count]
    jae  .finish
    mov  eax, [res_order + r15 * 4]
    mov  rdi, [res_size + rax * 8]
    mov  ecx, [res_off + rax * 4]
    lea  rsi, [res_arena + rcx]
    movzx edx, word [res_len + rax * 2]
    call emit_entry
    inc  r15
    jmp  .print_sorted

.finish:
    call flush_out
    mov  eax, SYS_exit_group
    mov  rdi, [exit_code]
    syscall

.arg_err:
    mov  eax, SYS_write
    mov  edi, 2
    lea  rsi, [err_arg]
    mov  edx, err_arg_len
    syscall
    mov  eax, SYS_exit_group
    mov  edi, 2
    syscall
