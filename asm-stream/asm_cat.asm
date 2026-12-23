; =============================================================================
; asm-cat — Zero-libc x86-64 + AVX-512BW NASM replacement for cat
; Features: zero-copy copy_file_range -> sendfile for plain files,
;           buffered 64 KiB read/write fallback for pipes/stdin,
;           -n line numbering with AVX-512BW newline scanning.
; =============================================================================

BITS 64
DEFAULT REL

%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_fstat           5
%define SYS_sendfile        40
%define SYS_exit_group      231
%define SYS_openat          257
%define SYS_copy_file_range 326

%define AT_FDCWD            -100
%define O_RDONLY            0
%define EINTR               -4
%define S_IFMT              0xF000
%define S_IFREG             0x8000

%define BUF_CAP             65536
%define OUT_CAP             131072
%define COPY_CHUNK          0x7ffff000

section .rodata
err_prefix:     db "asm-cat: "
err_prefix_len  equ $ - err_prefix
err_open:       db ": cannot open file", 10
err_open_len    equ $ - err_open

section .bss
alignb 64
in_buf:         resb BUF_CAP + 64
alignb 64
out_buf:        resb OUT_CAP + 64
alignb 64
stat_buf:       resb 144
out_len:        resq 1
line_no:        resq 1
at_bol:         resb 1
flag_num:       resb 1
exit_code:      resb 1
stdout_is_reg:  resb 1
num_tmp:        resb 32

section .text
global _start

; write_all(edi = fd, rsi = ptr, rdx = len) -> rax = 0 ok, <0 err
align 16
write_all:
    push rbx
    push r12
    mov  r12, rsi
    mov  rbx, rdx
.wa_loop:
    test rbx, rbx
    jz   .wa_ok
    mov  eax, SYS_write
    mov  rsi, r12
    mov  rdx, rbx
    syscall
    cmp  rax, EINTR
    je   .wa_loop
    test rax, rax
    jle  .wa_err
    add  r12, rax
    sub  rbx, rax
    jmp  .wa_loop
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

; cstrlen(rdi = str) -> rax = len
align 16
cstrlen:
    xor  rax, rax
.cs_l:
    cmp  byte [rdi + rax], 0
    je   .cs_done
    inc  rax
    jmp  .cs_l
.cs_done:
    ret

; print_err_open(rdi = path)
align 16
print_err_open:
    push rdi
    mov  edi, 2
    lea  rsi, [err_prefix]
    mov  edx, err_prefix_len
    call write_all
    pop  rdi
    push rdi
    call cstrlen
    mov  rdx, rax
    pop  rsi
    mov  edi, 2
    call write_all
    mov  edi, 2
    lea  rsi, [err_open]
    mov  edx, err_open_len
    call write_all
    mov  byte [exit_code], 1
    ret

; flush_out()
align 16
flush_out:
    mov  rdx, [out_len]
    test rdx, rdx
    jz   .fo_ret
    mov  edi, 1
    lea  rsi, [out_buf]
    call write_all
    mov  qword [out_len], 0
.fo_ret:
    ret

; out_bytes(rsi = ptr, rdx = len)
align 16
out_bytes:
    test rdx, rdx
    jz   .ob_ret
    mov  rax, [out_len]
    lea  rcx, [rax + rdx]
    cmp  rcx, OUT_CAP
    jbe  .ob_copy
    push rsi
    push rdx
    call flush_out
    pop  rdx
    pop  rsi
    cmp  rdx, OUT_CAP
    jbe  .ob_copy_zero
    mov  edi, 1
    jmp  write_all
.ob_copy_zero:
    xor  eax, eax
.ob_copy:
    push rdi
    push rcx
    lea  rdi, [out_buf + rax]
    mov  rcx, rdx
    add  [out_len], rdx
    rep  movsb
    pop  rcx
    pop  rdi
.ob_ret:
    ret

; emit_line_num() -> writes "%6llu\t" for [line_no] and increments it
align 16
emit_line_num:
    mov  rax, [line_no]
    inc  qword [line_no]
    lea  rdi, [num_tmp + 24]
    mov  byte [rdi], 9          ; '\t'
    mov  rcx, 10
    xor  r8d, r8d               ; digit count
.eln_div:
    xor  edx, edx
    div  rcx
    add  dl, '0'
    dec  rdi
    mov  [rdi], dl
    inc  r8d
    test rax, rax
    jnz  .eln_div
.eln_pad:
    cmp  r8d, 6
    jge  .eln_emit
    dec  rdi
    mov  byte [rdi], ' '
    inc  r8d
    jmp  .eln_pad
.eln_emit:
    mov  rsi, rdi
    mov  edx, r8d
    inc  edx                    ; include '\t'
    jmp  out_bytes

; find_nl_avx512(rsi = ptr, rcx = len) -> rax = offset of first '\n' or len if none
align 16
find_nl_avx512:
    xor  rax, rax
    mov  r9d, 10
    vpbroadcastb zmm1, r9d
.fn_vloop:
    mov  r8, rcx
    sub  r8, rax
    cmp  r8, 64
    jb   .fn_tail
    vpcmpeqb k1, zmm1, [rsi + rax]
    kmovq rdx, k1
    test rdx, rdx
    jnz  .fn_found
    add  rax, 64
    jmp  .fn_vloop
.fn_found:
    tzcnt rdx, rdx
    add  rax, rdx
    ret
.fn_tail:
    cmp  rax, rcx
    jae  .fn_done
    cmp  byte [rsi + rax], 10
    je   .fn_done
    inc  rax
    jmp  .fn_tail
.fn_done:
    ret

; cat_fd_numbered(r12d = fd)
align 16
cat_fd_numbered:
    push rbx
    push r13
    push r14
    push r15
.cfn_read:
    mov  eax, SYS_read
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  edx, BUF_CAP
    syscall
    cmp  rax, EINTR
    je   .cfn_read
    test rax, rax
    jle  .cfn_done
    mov  r13, rax               ; total bytes read
    xor  r14, r14               ; cursor
.cfn_loop:
    cmp  r14, r13
    jae  .cfn_read
    cmp  byte [at_bol], 0
    je   .cfn_scan
    call emit_line_num
    mov  byte [at_bol], 0
.cfn_scan:
    lea  rsi, [in_buf + r14]
    mov  rcx, r13
    sub  rcx, r14
    call find_nl_avx512         ; rax = offset or rcx
    mov  rbx, r13
    sub  rbx, r14               ; remaining
    cmp  rax, rbx
    jae  .cfn_no_nl
    ; found '\n' at rax
    lea  rdx, [rax + 1]         ; include '\n'
    lea  rsi, [in_buf + r14]
    add  r14, rdx
    call out_bytes
    mov  byte [at_bol], 1
    jmp  .cfn_loop
.cfn_no_nl:
    lea  rsi, [in_buf + r14]
    mov  rdx, rbx
    add  r14, rbx
    call out_bytes
    jmp  .cfn_read
.cfn_done:
    pop  r15
    pop  r14
    pop  r13
    pop  rbx
    ret

; cat_fd_raw(r12d = fd, r13d = try_zerocopy)
align 16
cat_fd_raw:
    test r13d, r13d
    jz   .cfr_rw

    ; Check if input is regular file
    mov  eax, SYS_fstat
    mov  edi, r12d
    lea  rsi, [stat_buf]
    syscall
    test rax, rax
    js   .cfr_rw
    mov  eax, [stat_buf + 24]
    and  eax, S_IFMT
    cmp  eax, S_IFREG
    jne  .cfr_rw

    ; 1) Try copy_file_range when stdout is a regular file
    cmp  byte [stdout_is_reg], 0
    je   .cfr_sendfile
.cfr_cfr_loop:
    mov  eax, SYS_copy_file_range
    mov  edi, r12d
    xor  esi, esi
    mov  edx, 1
    xor  r10d, r10d
    mov  r8d, COPY_CHUNK
    xor  r9d, r9d
    syscall
    cmp  rax, EINTR
    je   .cfr_cfr_loop
    test rax, rax
    jz   .cfr_done
    jg   .cfr_cfr_loop
    ; error -> fall back to sendfile (may be cross-fs)

.cfr_sendfile:
    ; 2) Try sendfile(1, in_fd, NULL, COPY_CHUNK)
.cfr_sf_loop:
    mov  eax, SYS_sendfile
    mov  edi, 1
    mov  esi, r12d
    xor  edx, edx
    mov  r10d, COPY_CHUNK
    syscall
    cmp  rax, EINTR
    je   .cfr_sf_loop
    test rax, rax
    jz   .cfr_done
    jg   .cfr_sf_loop
    ; error -> fall back to read/write loop

.cfr_rw:
    ; 3) Buffered read/write fallback
.cfr_rw_loop:
    mov  eax, SYS_read
    mov  edi, r12d
    lea  rsi, [in_buf]
    mov  edx, BUF_CAP
    syscall
    cmp  rax, EINTR
    je   .cfr_rw_loop
    test rax, rax
    jle  .cfr_done
    mov  edi, 1
    lea  rsi, [in_buf]
    mov  rdx, rax
    call write_all
    test rax, rax
    js   .cfr_done
    jmp  .cfr_rw_loop
.cfr_done:
    ret

; cat_fd(r12d = fd, r13d = try_zerocopy)
align 16
cat_fd:
    cmp  byte [flag_num], 0
    jne  cat_fd_numbered
    jmp  cat_fd_raw

_start:
    mov  qword [line_no], 1
    mov  byte [at_bol], 1
    mov  byte [flag_num], 0
    mov  byte [exit_code], 0
    mov  byte [stdout_is_reg], 0

    ; Probe if stdout is a regular file
    mov  eax, SYS_fstat
    mov  edi, 1
    lea  rsi, [stat_buf]
    syscall
    test rax, rax
    js   .st_args
    mov  eax, [stat_buf + 24]
    and  eax, S_IFMT
    cmp  eax, S_IFREG
    jne  .st_args
    mov  byte [stdout_is_reg], 1

.st_args:
    mov  r14, [rsp]             ; argc
    lea  r15, [rsp + 8]         ; argv
    mov  ebx, 1                 ; arg index
    xor  ebp, ebp               ; files_seen
    xor  r13d, r13d             ; end_of_opts

.arg_loop:
    cmp  rbx, r14
    jge  .args_done
    mov  rdi, [r15 + rbx * 8]
    test r13d, r13d
    jnz  .is_file
    cmp  byte [rdi], '-'
    jne  .is_file
    mov  al, [rdi + 1]
    test al, al
    jz   .is_stdin              ; "-"
    cmp  al, '-'
    jne  .check_flags
    cmp  byte [rdi + 2], 0
    jne  .is_file
    mov  r13d, 1                ; "--"
    inc  rbx
    jmp  .arg_loop
.check_flags:
    cmp  al, 'n'
    jne  .is_file
    cmp  byte [rdi + 2], 0
    jne  .is_file
    mov  byte [flag_num], 1
    inc  rbx
    jmp  .arg_loop

.is_stdin:
    mov  ebp, 1
    mov  r12d, 0
    push r13
    xor  r13d, r13d
    call cat_fd
    pop  r13
    inc  rbx
    jmp  .arg_loop

.is_file:
    mov  ebp, 1
    push rdi
    mov  eax, SYS_openat
    mov  edi, AT_FDCWD
    mov  rsi, [rsp]
    xor  edx, edx               ; O_RDONLY
    xor  r10d, r10d
    syscall
    pop  rdi
    test rax, rax
    js   .open_fail
    mov  r12d, eax
    push r13
    mov  r13d, 1
    call cat_fd
    pop  r13
    mov  eax, SYS_close
    mov  edi, r12d
    syscall
    inc  rbx
    jmp  .arg_loop

.open_fail:
    call print_err_open
    inc  rbx
    jmp  .arg_loop

.args_done:
    test ebp, ebp
    jnz  .finish
    xor  r12d, r12d
    xor  r13d, r13d
    call cat_fd

.finish:
    cmp  byte [flag_num], 0
    je   .exit
    call flush_out
.exit:
    movzx edi, byte [exit_code]
    mov  eax, SYS_exit_group
    syscall
