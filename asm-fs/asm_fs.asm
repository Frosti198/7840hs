; =============================================================================
; asm-fs — Zero-libc x86-64 NASM multicall filesystem utilities (<10 KB)
; Dispatch on argv[0] basename (or argv[1] if invoked as asm-fs):
;   asm-rm    [-r|-R|-f|-rf|-fr] <path...>   (getdents64 + unlinkat)
;   asm-mkdir [-p] <dir...>                  (mkdirat)
;   asm-mv    [-f] <src...> <dst>            (renameat2)
;   asm-cp    [-r|-R|-f|-rf|-fr] <src...> <dst>
;             (tries Btrfs ioctl(FICLONE) reflink -> copy_file_range -> read/write)
;   asm-touch [-c] <path...>                 (utimensat + openat O_CREAT)
; =============================================================================

BITS 64
DEFAULT REL

%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_fstat           5
%define SYS_ioctl           16
%define SYS_getdents64      217
%define SYS_exit_group      231
%define SYS_openat          257
%define SYS_mkdirat         258
%define SYS_newfstatat      262
%define SYS_unlinkat        263
%define SYS_symlinkat       266
%define SYS_readlinkat      267
%define SYS_utimensat       280
%define SYS_renameat2       316
%define SYS_copy_file_range 326

%define AT_FDCWD            -100
%define AT_SYMLINK_NOFOLLOW 0x100
%define AT_REMOVEDIR        0x200

%define O_RDONLY            0
%define O_WRONLY            1
%define O_CREAT             0x40
%define O_TRUNC             0x200
%define O_DIRECTORY         0x10000
%define O_NOFOLLOW          0x20000

%define S_IFMT              0xF000
%define S_IFDIR             0x4000
%define S_IFLNK             0xA000

%define DT_UNKNOWN          0
%define DT_DIR              4
%define DT_LNK              10

%define ENOENT              -2
%define EINTR               -4
%define EEXIST              -17
%define EISDIR              -21

%define FICLONE             0x40049409
%define COPY_CHUNK          0x7ffff000
%define BUF_CAP             65536
%define DENTS_FRAME         4096
%define PATH_CAP            4096
%define MAX_ARGS            256

section .rodata
cmd_rm:         db "asm-rm", 0
cmd_rm_s:       db "rm", 0
cmd_mkdir:      db "asm-mkdir", 0
cmd_mkdir_s:    db "mkdir", 0
cmd_mv:         db "asm-mv", 0
cmd_mv_s:       db "mv", 0
cmd_cp:         db "asm-cp", 0
cmd_cp_s:       db "cp", 0
cmd_touch:      db "asm-touch", 0
cmd_touch_s:    db "touch", 0

err_usage:      db "asm-fs: usage: asm-{rm,mkdir,mv,cp,touch} [opts] <args>", 10
err_usage_len   equ $ - err_usage
err_prefix:     db "asm-fs: "
err_prefix_len  equ $ - err_prefix
err_fail:       db ": operation failed", 10
err_fail_len    equ $ - err_fail
err_missing:    db ": missing operand", 10
err_missing_len equ $ - err_missing
err_notdir:     db ": target is not a directory", 10
err_notdir_len  equ $ - err_notdir

section .bss
alignb 64
copy_buf:       resb BUF_CAP
alignb 64
stat_buf:       resb 144
alignb 64
src_path:       resb PATH_CAP
alignb 64
dst_path:       resb PATH_CAP
alignb 64
link_buf:       resb PATH_CAP
arg_ptrs:       resq MAX_ARGS

exit_code:      resb 1
flag_r:         resb 1
flag_f:         resb 1
flag_p:         resb 1
flag_c:         resb 1

section .text
global _start

; =============================================================================
; Common string / io helpers
; =============================================================================
align 16
write_all:
    push rbx
    push r12
    mov  r12, rsi
    mov  rbx, rdx
.wa_l:
    test rbx, rbx
    jz   .wa_ok
    mov  eax, SYS_write
    mov  rsi, r12
    mov  rdx, rbx
    syscall
    cmp  rax, EINTR
    je   .wa_l
    test rax, rax
    jle  .wa_err
    add  r12, rax
    sub  rbx, rax
    jmp  .wa_l
.wa_ok:
    xor  eax, eax
    pop  r12
    pop  rbx
    ret
.wa_err:
    mov  rax, -1
    pop  r12
    pop  rbx
    ret

align 16
cstrlen:
    xor  rax, rax
.cs_l:
    cmp  byte [rdi + rax], 0
    je   .cs_d
    inc  rax
    jmp  .cs_l
.cs_d:
    ret

align 16
streq:
    xor  rcx, rcx
.se_l:
    mov  al, [rdi + rcx]
    mov  dl, [rsi + rcx]
    cmp  al, dl
    jne  .se_ne
    test al, al
    jz   .se_eq
    inc  rcx
    jmp  .se_l
.se_eq:
    xor  eax, eax
    ret
.se_ne:
    mov  eax, 1
    ret

; basename(rdi = path) -> rax = ptr to basename
align 16
get_basename:
    mov  rax, rdi
    mov  rcx, rdi
.gb_l:
    mov  dl, [rcx]
    test dl, dl
    jz   .gb_done
    cmp  dl, '/'
    jne  .gb_next
    cmp  byte [rcx + 1], 0
    je   .gb_done
    lea  rax, [rcx + 1]
.gb_next:
    inc  rcx
    jmp  .gb_l
.gb_done:
    ret

; copy_cstr(rdi = dst, rsi = src) -> rax = len copied (excluding NUL)
align 16
copy_cstr:
    xor  rax, rax
.cc_l:
    mov  cl, [rsi + rax]
    mov  [rdi + rax], cl
    test cl, cl
    jz   .cc_done
    inc  rax
    cmp  rax, PATH_CAP - 1
    jb   .cc_l
    mov  byte [rdi + rax], 0
.cc_done:
    ret

; append_path(rdi = buf, rsi = cur_len, rdx = name) -> rax = new_len
align 16
append_path:
    push rbx
    mov  rax, rsi
    test rax, rax
    jz   .ap_copy
    cmp  byte [rdi + rax - 1], '/'
    je   .ap_copy
    cmp  rax, PATH_CAP - 2
    jae  .ap_trunc
    mov  byte [rdi + rax], '/'
    inc  rax
.ap_copy:
    xor  rcx, rcx
.ap_l:
    mov  bl, [rdx + rcx]
    cmp  rax, PATH_CAP - 1
    jae  .ap_trunc
    mov  [rdi + rax], bl
    test bl, bl
    jz   .ap_done
    inc  rax
    inc  rcx
    jmp  .ap_l
.ap_trunc:
    mov  byte [rdi + rax], 0
.ap_done:
    pop  rbx
    ret

; is_dot_or_dotdot(rdi = name) -> eax = 1 if "." or ".."
align 16
is_dots:
    cmp  byte [rdi], '.'
    jne  .id_no
    cmp  byte [rdi + 1], 0
    je   .id_yes
    cmp  byte [rdi + 1], '.'
    jne  .id_no
    cmp  byte [rdi + 2], 0
    jne  .id_no
.id_yes:
    mov  eax, 1
    ret
.id_no:
    xor  eax, eax
    ret

; is_dir(rdi = path) -> eax = 1 if existing directory, 0 otherwise
align 16
check_is_dir:
    mov  rsi, rdi
    mov  eax, SYS_newfstatat
    mov  edi, AT_FDCWD
    lea  rdx, [stat_buf]
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .cid_no
    mov  eax, [stat_buf + 24]
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .cid_yes
.cid_no:
    xor  eax, eax
    ret
.cid_yes:
    mov  eax, 1
    ret

; check_is_dir_nofollow(rdi = path) -> eax = 1 if directory (not symlink)
align 16
check_is_dir_nf:
    mov  rsi, rdi
    mov  eax, SYS_newfstatat
    mov  edi, AT_FDCWD
    lea  rdx, [stat_buf]
    mov  r10d, AT_SYMLINK_NOFOLLOW
    syscall
    test rax, rax
    js   .cidn_no
    mov  eax, [stat_buf + 24]
    and  eax, S_IFMT
    cmp  eax, S_IFDIR
    je   .cidn_yes
.cidn_no:
    xor  eax, eax
    ret
.cidn_yes:
    mov  eax, 1
    ret

; print_err(rdi = path_or_null, rsi = msg, rdx = msg_len)
align 16
print_err:
    push rsi
    push rdx
    push rdi
    mov  edi, 2
    lea  rsi, [err_prefix]
    mov  edx, err_prefix_len
    call write_all
    pop  rdi
    test rdi, rdi
    jz   .pe_msg
    push rdi
    call cstrlen
    mov  rdx, rax
    pop  rsi
    mov  edi, 2
    call write_all
.pe_msg:
    pop  rdx
    pop  rsi
    mov  edi, 2
    call write_all
    mov  byte [exit_code], 1
    ret

; =============================================================================
; asm-rm: rm_dir_rec(r12 = cur_len of src_path)
; =============================================================================
align 16
rm_dir_rec:
    push rbp
    mov  rbp, rsp
    push rbx
    push r13
    push r14
    push r15
    sub  rsp, DENTS_FRAME       ; per-level getdents64 buffer on stack

    ; Open directory (O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    mov  edx, O_RDONLY | O_DIRECTORY | O_NOFOLLOW
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .rm_dir_fail
    mov  r13d, eax              ; dir_fd

.rm_dents:
    mov  eax, SYS_getdents64
    mov  edi, r13d
    lea  rsi, [rsp]
    mov  edx, DENTS_FRAME
    syscall
    cmp  rax, EINTR
    je   .rm_dents
    test rax, rax
    jle  .rm_close_dir
    mov  r14, rax               ; bytes read
    xor  r15, r15               ; offset

.rm_ent:
    cmp  r15, r14
    jae  .rm_dents
    lea  rbx, [rsp + r15]       ; dirent64*
    movzx ecx, word [rbx + 16]  ; d_reclen
    add  r15, rcx
    lea  rdi, [rbx + 19]        ; d_name
    call is_dots
    test eax, eax
    jnz  .rm_ent

    ; Build child path in src_path
    push rbx
    lea  rdi, [src_path]
    mov  rsi, r12
    lea  rdx, [rbx + 19]
    call append_path
    mov  rcx, rax               ; new_len
    pop  rbx

    movzx eax, byte [rbx + 18]  ; d_type
    cmp  al, DT_DIR
    je   .rm_sub_dir
    cmp  al, DT_UNKNOWN
    jne  .rm_unlink_file

    ; Fallback stat for DT_UNKNOWN
    push rcx
    lea  rdi, [src_path]
    call check_is_dir_nf
    pop  rcx
    test eax, eax
    jnz  .rm_sub_dir

.rm_unlink_file:
    mov  eax, SYS_unlinkat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    xor  edx, edx
    syscall
    test rax, rax
    jns  .rm_restore
    cmp  byte [flag_f], 0
    jne  .rm_restore
    cmp  rax, ENOENT
    je   .rm_restore
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
    jmp  .rm_restore

.rm_sub_dir:
    push r12
    mov  r12, rcx
    call rm_dir_rec
    pop  r12

.rm_restore:
    mov  byte [src_path + r12], 0
    jmp  .rm_ent

.rm_close_dir:
    mov  eax, SYS_close
    mov  edi, r13d
    syscall

    ; Remove empty directory itself
    mov  eax, SYS_unlinkat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    mov  edx, AT_REMOVEDIR
    syscall
    test rax, rax
    jns  .rm_dir_done
    cmp  byte [flag_f], 0
    jne  .rm_dir_done
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
    jmp  .rm_dir_done

.rm_dir_fail:
    cmp  byte [flag_f], 0
    jne  .rm_dir_done
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err

.rm_dir_done:
    add  rsp, DENTS_FRAME
    pop  r15
    pop  r14
    pop  r13
    pop  rbx
    pop  rbp
    ret

cmd_rm_main:
    ; Parse flags (-r, -R, -f, -rf, -fr, --)
    mov  r12, rdi               ; argc
    mov  r13, rsi               ; argv
    mov  ebx, 1
    xor  r14d, r14d             ; end_of_opts
    xor  r15d, r15d             ; arg count
.rm_opt:
    cmp  rbx, r12
    jge  .rm_opt_done
    mov  rdi, [r13 + rbx * 8]
    test r14d, r14d
    jnz  .rm_add
    cmp  byte [rdi], '-'
    jne  .rm_add
    cmp  byte [rdi + 1], 0
    je   .rm_add
    cmp  byte [rdi + 1], '-'
    jne  .rm_flags
    cmp  byte [rdi + 2], 0
    jne  .rm_add
    mov  r14d, 1
    inc  rbx
    jmp  .rm_opt
.rm_flags:
    lea  rsi, [rdi + 1]
.rm_fl:
    mov  al, [rsi]
    test al, al
    jz   .rm_fl_ok
    cmp  al, 'r'
    je   .rm_set_r
    cmp  al, 'R'
    je   .rm_set_r
    cmp  al, 'f'
    je   .rm_set_f
    jmp  .rm_add
.rm_set_r:
    mov  byte [flag_r], 1
    inc  rsi
    jmp  .rm_fl
.rm_set_f:
    mov  byte [flag_f], 1
    inc  rsi
    jmp  .rm_fl
.rm_fl_ok:
    inc  rbx
    jmp  .rm_opt
.rm_add:
    cmp  r15, MAX_ARGS
    jge  .rm_skip
    mov  [arg_ptrs + r15 * 8], rdi
    inc  r15
.rm_skip:
    inc  rbx
    jmp  .rm_opt

.rm_opt_done:
    test r15, r15
    jnz  .rm_loop_init
    cmp  byte [flag_f], 0
    jne  exit_prog
    xor  edi, edi
    lea  rsi, [err_missing]
    mov  edx, err_missing_len
    call print_err
    jmp  exit_prog

.rm_loop_init:
    xor  ebx, ebx
.rm_loop:
    cmp  rbx, r15
    jge  exit_prog
    mov  rsi, [arg_ptrs + rbx * 8]
    ; Try unlinkat first
    mov  eax, SYS_unlinkat
    mov  edi, AT_FDCWD
    xor  edx, edx
    syscall
    test rax, rax
    jns  .rm_next
    cmp  rax, ENOENT
    jne  .rm_not_enoent
    cmp  byte [flag_f], 0
    jne  .rm_next
    jmp  .rm_report
.rm_not_enoent:
    cmp  rax, EISDIR
    jne  .rm_report
    cmp  byte [flag_r], 0
    je   .rm_report
    ; Copy into src_path and recurse
    lea  rdi, [src_path]
    mov  rsi, [arg_ptrs + rbx * 8]
    call copy_cstr
    mov  r12, rax
    ; Trim trailing slashes (except "/")
.rm_trim:
    cmp  r12, 1
    jle  .rm_go_rec
    cmp  byte [src_path + r12 - 1], '/'
    jne  .rm_go_rec
    dec  r12
    mov  byte [src_path + r12], 0
    jmp  .rm_trim
.rm_go_rec:
    call rm_dir_rec
    jmp  .rm_next
.rm_report:
    mov  rdi, [arg_ptrs + rbx * 8]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
.rm_next:
    inc  rbx
    jmp  .rm_loop

; =============================================================================
; asm-mkdir
; =============================================================================
mkdir_p:
    ; rdi = path in src_path (mutable)
    lea  rcx, [src_path]
    cmp  byte [rcx], '/'
    jne  .mp_loop
    inc  rcx
.mp_loop:
    mov  al, [rcx]
    test al, al
    jz   .mp_final
    cmp  al, '/'
    jne  .mp_next
    mov  byte [rcx], 0
    push rcx
    mov  eax, SYS_mkdirat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    mov  edx, 0777o
    syscall
    pop  rcx
    mov  byte [rcx], '/'
    cmp  rax, 0
    jge  .mp_skip_slashes
    cmp  rax, EEXIST
    je   .mp_skip_slashes
    ; continue anyway or return err on final
.mp_skip_slashes:
    inc  rcx
    cmp  byte [rcx], '/'
    je   .mp_skip_slashes
    jmp  .mp_loop
.mp_next:
    inc  rcx
    jmp  .mp_loop
.mp_final:
    mov  eax, SYS_mkdirat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    mov  edx, 0777o
    syscall
    cmp  rax, EEXIST
    je   .mp_ok
    test rax, rax
    jns  .mp_ok
    ret
.mp_ok:
    xor  eax, eax
    ret

cmd_mkdir_main:
    mov  r12, rdi
    mov  r13, rsi
    mov  ebx, 1
    xor  r14d, r14d
    xor  r15d, r15d
.md_opt:
    cmp  rbx, r12
    jge  .md_done_opt
    mov  rdi, [r13 + rbx * 8]
    test r14d, r14d
    jnz  .md_add
    cmp  byte [rdi], '-'
    jne  .md_add
    cmp  byte [rdi + 1], 'p'
    jne  .md_chk_dd
    cmp  byte [rdi + 2], 0
    jne  .md_add
    mov  byte [flag_p], 1
    inc  rbx
    jmp  .md_opt
.md_chk_dd:
    cmp  byte [rdi + 1], '-'
    jne  .md_add
    cmp  byte [rdi + 2], 0
    jne  .md_add
    mov  r14d, 1
    inc  rbx
    jmp  .md_opt
.md_add:
    cmp  r15, MAX_ARGS
    jge  .md_skip
    mov  [arg_ptrs + r15 * 8], rdi
    inc  r15
.md_skip:
    inc  rbx
    jmp  .md_opt

.md_done_opt:
    test r15, r15
    jnz  .md_loop_i
    xor  edi, edi
    lea  rsi, [err_missing]
    mov  edx, err_missing_len
    call print_err
    jmp  exit_prog

.md_loop_i:
    xor  ebx, ebx
.md_loop:
    cmp  rbx, r15
    jge  exit_prog
    cmp  byte [flag_p], 0
    je   .md_simple
    lea  rdi, [src_path]
    mov  rsi, [arg_ptrs + rbx * 8]
    call copy_cstr
    call mkdir_p
    test rax, rax
    jns  .md_next
    jmp  .md_err
.md_simple:
    mov  eax, SYS_mkdirat
    mov  edi, AT_FDCWD
    mov  rsi, [arg_ptrs + rbx * 8]
    mov  edx, 0777o
    syscall
    test rax, rax
    jns  .md_next
.md_err:
    mov  rdi, [arg_ptrs + rbx * 8]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
.md_next:
    inc  rbx
    jmp  .md_loop

; =============================================================================
; asm-mv
; =============================================================================
cmd_mv_main:
    mov  r12, rdi
    mov  r13, rsi
    mov  ebx, 1
    xor  r14d, r14d
    xor  r15d, r15d
.mv_opt:
    cmp  rbx, r12
    jge  .mv_done_opt
    mov  rdi, [r13 + rbx * 8]
    test r14d, r14d
    jnz  .mv_add
    cmp  byte [rdi], '-'
    jne  .mv_add
    cmp  byte [rdi + 1], 'f'
    jne  .mv_dd
    cmp  byte [rdi + 2], 0
    jne  .mv_add
    inc  rbx
    jmp  .mv_opt
.mv_dd:
    cmp  byte [rdi + 1], '-'
    jne  .mv_add
    cmp  byte [rdi + 2], 0
    jne  .mv_add
    mov  r14d, 1
    inc  rbx
    jmp  .mv_opt
.mv_add:
    cmp  r15, MAX_ARGS
    jge  .mv_skip
    mov  [arg_ptrs + r15 * 8], rdi
    inc  r15
.mv_skip:
    inc  rbx
    jmp  .mv_opt

.mv_done_opt:
    cmp  r15, 2
    jae  .mv_go
    xor  edi, edi
    lea  rsi, [err_missing]
    mov  edx, err_missing_len
    call print_err
    jmp  exit_prog

.mv_go:
    dec  r15                    ; number of sources
    mov  r14, [arg_ptrs + r15 * 8] ; dst arg
    mov  rdi, r14
    call check_is_dir
    mov  ebp, eax               ; dst_is_dir

    cmp  r15, 1
    jbe  .mv_loop_i
    test ebp, ebp
    jnz  .mv_loop_i
    mov  rdi, r14
    lea  rsi, [err_notdir]
    mov  edx, err_notdir_len
    call print_err
    jmp  exit_prog

.mv_loop_i:
    xor  ebx, ebx
.mv_loop:
    cmp  rbx, r15
    jge  exit_prog
    mov  r12, [arg_ptrs + rbx * 8] ; src
    test ebp, ebp
    jz   .mv_direct
    ; dst_is_dir: build dst_path = dst / basename(src)
    lea  rdi, [dst_path]
    mov  rsi, r14
    call copy_cstr
    push rax
    mov  rdi, r12
    call get_basename
    mov  rdx, rax
    pop  rsi
    lea  rdi, [dst_path]
    call append_path
    lea  r10, [dst_path]
    jmp  .mv_syscall
.mv_direct:
    mov  r10, r14
.mv_syscall:
    mov  eax, SYS_renameat2
    mov  edi, AT_FDCWD
    mov  rsi, r12
    mov  edx, AT_FDCWD
    xor  r8d, r8d
    syscall
    test rax, rax
    jns  .mv_next
    mov  rdi, r12
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
.mv_next:
    inc  rbx
    jmp  .mv_loop

; =============================================================================
; asm-cp: cp_file(rdi = src, rsi = dst) -> eax = 0 ok / -1 err
; Tries Btrfs ioctl(FICLONE) reflink -> copy_file_range -> read/write fallback
; =============================================================================
align 16
cp_file:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov  r14, rdi               ; src
    mov  r15, rsi               ; dst

    ; open src
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, r14
    xor  edx, edx               ; O_RDONLY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .cpf_err
    mov  r12d, eax              ; src_fd

    ; fstat src to preserve mode bits
    mov  eax, SYS_fstat
    mov  edi, r12d
    lea  rsi, [stat_buf]
    syscall
    mov  r10d, 0644o
    test rax, rax
    js   .cpf_open_dst
    mov  r10d, [stat_buf + 24]
    and  r10d, 07777o

.cpf_open_dst:
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, r15
    mov  edx, O_WRONLY | O_CREAT | O_TRUNC
    syscall
    test rax, rax
    js   .cpf_close_src_err
    mov  r13d, eax              ; dst_fd

    ; 1) Try Btrfs zero-copy reflink via ioctl(dst_fd, FICLONE, src_fd)
    mov  eax, SYS_ioctl
    mov  edi, r13d
    mov  esi, FICLONE
    mov  edx, r12d
    syscall
    test rax, rax
    jz   .cpf_ok

    ; 2) Fallback: copy_file_range
.cpf_cfr:
    mov  eax, SYS_copy_file_range
    mov  edi, r12d
    xor  esi, esi
    mov  edx, r13d
    xor  r10d, r10d
    mov  r8d, COPY_CHUNK
    xor  r9d, r9d
    syscall
    cmp  rax, EINTR
    je   .cpf_cfr
    test rax, rax
    jz   .cpf_ok
    jg   .cpf_cfr

    ; 3) Fallback: buffered read/write loop
.cpf_rw:
    mov  eax, SYS_read
    mov  edi, r12d
    lea  rsi, [copy_buf]
    mov  edx, BUF_CAP
    syscall
    cmp  rax, EINTR
    je   .cpf_rw
    test rax, rax
    jz   .cpf_ok
    js   .cpf_close_both_err
    mov  edi, r13d
    lea  rsi, [copy_buf]
    mov  rdx, rax
    call write_all
    test rax, rax
    js   .cpf_close_both_err
    jmp  .cpf_rw

.cpf_ok:
    mov  eax, SYS_close
    mov  edi, r13d
    syscall
    mov  eax, SYS_close
    mov  edi, r12d
    syscall
    xor  eax, eax
    jmp  .cpf_ret

.cpf_close_both_err:
    mov  eax, SYS_close
    mov  edi, r13d
    syscall
.cpf_close_src_err:
    mov  eax, SYS_close
    mov  edi, r12d
    syscall
.cpf_err:
    mov  eax, -1
.cpf_ret:
    pop  r15
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    ret

; cp_dir_rec(r12 = src_len, r13 = dst_len)
align 16
cp_dir_rec:
    push rbp
    mov  rbp, rsp
    push rbx
    push r14
    push r15
    sub  rsp, DENTS_FRAME

    ; Create destination directory
    mov  eax, SYS_mkdirat
    mov  edi, AT_FDCWD
    lea  rsi, [dst_path]
    mov  edx, 0777o
    syscall
    test rax, rax
    jns  .cpd_open
    cmp  rax, EEXIST
    je   .cpd_open
    lea  rdi, [dst_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
    jmp  .cpd_done

.cpd_open:
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    mov  edx, O_RDONLY | O_DIRECTORY
    xor  r10d, r10d
    syscall
    test rax, rax
    js   .cpd_done
    mov  ebp, eax               ; dir_fd (saved in ebp; rbp not used for locals)

.cpd_dents:
    mov  eax, SYS_getdents64
    mov  edi, ebp
    lea  rsi, [rsp]
    mov  edx, DENTS_FRAME
    syscall
    cmp  rax, EINTR
    je   .cpd_dents
    test rax, rax
    jle  .cpd_close
    mov  r14, rax
    xor  r15, r15

.cpd_ent:
    cmp  r15, r14
    jae  .cpd_dents
    lea  rbx, [rsp + r15]
    movzx ecx, word [rbx + 16]
    add  r15, rcx
    lea  rdi, [rbx + 19]
    call is_dots
    test eax, eax
    jnz  .cpd_ent

    ; Append name to src_path and dst_path
    push rbx
    lea  rdi, [src_path]
    mov  rsi, r12
    lea  rdx, [rbx + 19]
    call append_path
    push rax                    ; new_src_len
    lea  rdi, [dst_path]
    mov  rsi, r13
    lea  rdx, [rbx + 19]
    call append_path
    mov  r10, rax               ; new_dst_len
    pop  r9                     ; new_src_len
    pop  rbx

    movzx eax, byte [rbx + 18]  ; d_type
    cmp  al, DT_DIR
    je   .cpd_sub_dir
    cmp  al, DT_LNK
    je   .cpd_symlink
    cmp  al, DT_UNKNOWN
    jne  .cpd_reg

    push r9
    push r10
    lea  rdi, [src_path]
    call check_is_dir_nf
    pop  r10
    pop  r9
    test eax, eax
    jnz  .cpd_sub_dir

.cpd_reg:
    push rbp
    lea  rdi, [src_path]
    lea  rsi, [dst_path]
    call cp_file
    pop  rbp
    test eax, eax
    jz   .cpd_restore
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
    jmp  .cpd_restore

.cpd_symlink:
    mov  eax, SYS_readlinkat
    mov  edi, AT_FDCWD
    lea  rsi, [src_path]
    lea  rdx, [link_buf]
    mov  r10d, PATH_CAP - 1
    syscall
    test rax, rax
    js   .cpd_restore
    mov  byte [link_buf + rax], 0
    ; unlink dst if exists
    mov  eax, SYS_unlinkat
    mov  edi, AT_FDCWD
    lea  rsi, [dst_path]
    xor  edx, edx
    syscall
    mov  eax, SYS_symlinkat
    lea  rdi, [link_buf]
    mov  esi, AT_FDCWD
    lea  rdx, [dst_path]
    syscall
    jmp  .cpd_restore

.cpd_sub_dir:
    push r12
    push r13
    push rbp
    mov  r12, r9
    mov  r13, r10
    call cp_dir_rec
    pop  rbp
    pop  r13
    pop  r12

.cpd_restore:
    mov  byte [src_path + r12], 0
    mov  byte [dst_path + r13], 0
    jmp  .cpd_ent

.cpd_close:
    mov  eax, SYS_close
    mov  edi, ebp
    syscall

.cpd_done:
    add  rsp, DENTS_FRAME
    pop  r15
    pop  r14
    pop  rbx
    pop  rbp
    ret

cmd_cp_main:
    mov  r12, rdi
    mov  r13, rsi
    mov  ebx, 1
    xor  r14d, r14d
    xor  r15d, r15d
.cp_opt:
    cmp  rbx, r12
    jge  .cp_done_opt
    mov  rdi, [r13 + rbx * 8]
    test r14d, r14d
    jnz  .cp_add
    cmp  byte [rdi], '-'
    jne  .cp_add
    cmp  byte [rdi + 1], 0
    je   .cp_add
    cmp  byte [rdi + 1], '-'
    jne  .cp_flags
    cmp  byte [rdi + 2], 0
    jne  .cp_add
    mov  r14d, 1
    inc  rbx
    jmp  .cp_opt
.cp_flags:
    lea  rsi, [rdi + 1]
.cp_fl:
    mov  al, [rsi]
    test al, al
    jz   .cp_fl_ok
    cmp  al, 'r'
    je   .cp_set_r
    cmp  al, 'R'
    je   .cp_set_r
    cmp  al, 'f'
    je   .cp_set_f
    jmp  .cp_add
.cp_set_r:
    mov  byte [flag_r], 1
    inc  rsi
    jmp  .cp_fl
.cp_set_f:
    mov  byte [flag_f], 1
    inc  rsi
    jmp  .cp_fl
.cp_fl_ok:
    inc  rbx
    jmp  .cp_opt
.cp_add:
    cmp  r15, MAX_ARGS
    jge  .cp_skip
    mov  [arg_ptrs + r15 * 8], rdi
    inc  r15
.cp_skip:
    inc  rbx
    jmp  .cp_opt

.cp_done_opt:
    cmp  r15, 2
    jae  .cp_go
    xor  edi, edi
    lea  rsi, [err_missing]
    mov  edx, err_missing_len
    call print_err
    jmp  exit_prog

.cp_go:
    dec  r15                    ; num sources
    mov  r14, [arg_ptrs + r15 * 8] ; dst arg
    mov  rdi, r14
    call check_is_dir
    mov  ebp, eax               ; dst_is_dir

    cmp  r15, 1
    jbe  .cp_loop_i
    test ebp, ebp
    jnz  .cp_loop_i
    mov  rdi, r14
    lea  rsi, [err_notdir]
    mov  edx, err_notdir_len
    call print_err
    jmp  exit_prog

.cp_loop_i:
    xor  ebx, ebx
.cp_loop:
    cmp  rbx, r15
    jge  exit_prog
    lea  rdi, [src_path]
    mov  rsi, [arg_ptrs + rbx * 8]
    call copy_cstr
    mov  r12, rax               ; src_len

    test ebp, ebp
    jz   .cp_direct_dst
    lea  rdi, [dst_path]
    mov  rsi, r14
    call copy_cstr
    push rax
    mov  rdi, [arg_ptrs + rbx * 8]
    call get_basename
    mov  rdx, rax
    pop  rsi
    lea  rdi, [dst_path]
    call append_path
    mov  r13, rax               ; dst_len
    jmp  .cp_do
.cp_direct_dst:
    lea  rdi, [dst_path]
    mov  rsi, r14
    call copy_cstr
    mov  r13, rax

.cp_do:
    lea  rdi, [src_path]
    call check_is_dir
    test eax, eax
    jz   .cp_single_file
    cmp  byte [flag_r], 0
    jne  .cp_recurse
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
    jmp  .cp_next
.cp_recurse:
    push rbp
    push r14
    push r15
    push rbx
    call cp_dir_rec
    pop  rbx
    pop  r15
    pop  r14
    pop  rbp
    jmp  .cp_next

.cp_single_file:
    lea  rdi, [src_path]
    lea  rsi, [dst_path]
    call cp_file
    test eax, eax
    jz   .cp_next
    lea  rdi, [src_path]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err

.cp_next:
    inc  rbx
    jmp  .cp_loop

; =============================================================================
; asm-touch
; =============================================================================
cmd_touch_main:
    mov  r12, rdi
    mov  r13, rsi
    mov  ebx, 1
    xor  r14d, r14d
    xor  r15d, r15d
.tc_opt:
    cmp  rbx, r12
    jge  .tc_done_opt
    mov  rdi, [r13 + rbx * 8]
    test r14d, r14d
    jnz  .tc_add
    cmp  byte [rdi], '-'
    jne  .tc_add
    cmp  byte [rdi + 1], 'c'
    jne  .tc_dd
    cmp  byte [rdi + 2], 0
    jne  .tc_add
    mov  byte [flag_c], 1
    inc  rbx
    jmp  .tc_opt
.tc_dd:
    cmp  byte [rdi + 1], '-'
    jne  .tc_add
    cmp  byte [rdi + 2], 0
    jne  .tc_add
    mov  r14d, 1
    inc  rbx
    jmp  .tc_opt
.tc_add:
    cmp  r15, MAX_ARGS
    jge  .tc_skip
    mov  [arg_ptrs + r15 * 8], rdi
    inc  r15
.tc_skip:
    inc  rbx
    jmp  .tc_opt

.tc_done_opt:
    test r15, r15
    jnz  .tc_loop_i
    xor  edi, edi
    lea  rsi, [err_missing]
    mov  edx, err_missing_len
    call print_err
    jmp  exit_prog

.tc_loop_i:
    xor  ebx, ebx
.tc_loop:
    cmp  rbx, r15
    jge  exit_prog
    mov  rsi, [arg_ptrs + rbx * 8]
    mov  eax, SYS_utimensat
    mov  edi, AT_FDCWD
    xor  edx, edx               ; NULL -> now
    xor  r10d, r10d
    syscall
    test rax, rax
    jns  .tc_next
    cmp  rax, ENOENT
    jne  .tc_err
    cmp  byte [flag_c], 0
    jne  .tc_next
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, [arg_ptrs + rbx * 8]
    mov  edx, O_WRONLY | O_CREAT
    mov  r10d, 0666o
    syscall
    test rax, rax
    js   .tc_err
    mov  edi, eax
    mov  eax, SYS_close
    syscall
    jmp  .tc_next
.tc_err:
    mov  rdi, [arg_ptrs + rbx * 8]
    lea  rsi, [err_fail]
    mov  edx, err_fail_len
    call print_err
.tc_next:
    inc  rbx
    jmp  .tc_loop

; =============================================================================
; Entry point & argv[0] multicall dispatch
; =============================================================================
dispatch_name:
    ; rdi = basename, r14 = argc, r15 = argv
    push rdi
    lea  rsi, [cmd_rm]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_rm
    push rdi
    lea  rsi, [cmd_rm_s]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_rm

    push rdi
    lea  rsi, [cmd_mkdir]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_mkdir
    push rdi
    lea  rsi, [cmd_mkdir_s]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_mkdir

    push rdi
    lea  rsi, [cmd_mv]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_mv
    push rdi
    lea  rsi, [cmd_mv_s]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_mv

    push rdi
    lea  rsi, [cmd_cp]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_cp
    push rdi
    lea  rsi, [cmd_cp_s]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_cp

    push rdi
    lea  rsi, [cmd_touch]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_touch
    push rdi
    lea  rsi, [cmd_touch_s]
    call streq
    pop  rdi
    test eax, eax
    jz   .d_touch

    mov  eax, 1
    ret

.d_rm:
    mov  rdi, r14
    mov  rsi, r15
    jmp  cmd_rm_main
.d_mkdir:
    mov  rdi, r14
    mov  rsi, r15
    jmp  cmd_mkdir_main
.d_mv:
    mov  rdi, r14
    mov  rsi, r15
    jmp  cmd_mv_main
.d_cp:
    mov  rdi, r14
    mov  rsi, r15
    jmp  cmd_cp_main
.d_touch:
    mov  rdi, r14
    mov  rsi, r15
    jmp  cmd_touch_main

_start:
    mov  byte [exit_code], 0
    mov  byte [flag_r], 0
    mov  byte [flag_f], 0
    mov  byte [flag_p], 0
    mov  byte [flag_c], 0

    mov  r14, [rsp]             ; argc
    lea  r15, [rsp + 8]         ; argv
    mov  rdi, [r15]
    call get_basename
    mov  rdi, rax
    call dispatch_name

    ; Not matched on argv[0]; try argv[1] (asm-fs <subcmd> ...)
    cmp  r14, 2
    jl   .usage
    mov  rdi, [r15 + 8]
    dec  r14
    add  r15, 8
    call dispatch_name

.usage:
    mov  edi, 2
    lea  rsi, [err_usage]
    mov  edx, err_usage_len
    call write_all
    mov  byte [exit_code], 1

exit_prog:
    movzx edi, byte [exit_code]
    mov  eax, SYS_exit_group
    syscall
