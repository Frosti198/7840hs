; sys_fast.asm: Minimal x86-64 NASM syscall & string primitives for noctalia-bt-guardian
; Zero stack executable flag, System V AMD64 ABI.

BITS 64
default rel

%define SYS_write       1
%define SYS_close       3
%define SYS_openat      257

%define AT_FDCWD        -100
; O_WRONLY (1) | O_NONBLOCK (0x800) | O_CLOEXEC (0x80000)
%define O_RFKILL_FLAGS  0x80801
; struct rfkill_event { u32 idx=0; u8 type=2(BLUETOOTH); u8 op=3(CHANGE_ALL); u8 soft=0; u8 hard=0; }
%define RFKILL_UNBLOCK_BT_EVT 0x0000030200000000

section .text
global asm_rfkill_unblock_bt
global asm_case_eq_17

; int asm_rfkill_unblock_bt(const char *rfkill_path)
; Returns 0 if 8-byte rfkill_event was written successfully, else -1.
asm_rfkill_unblock_bt:
    push    rbx
    mov     eax, SYS_openat
    mov     rsi, rdi                         ; pathname
    mov     edi, AT_FDCWD
    mov     edx, O_RFKILL_FLAGS
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .err_ret
    mov     ebx, eax                         ; fd

    mov     rax, RFKILL_UNBLOCK_BT_EVT
    push    rax
    mov     eax, SYS_write
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 8
    syscall
    pop     rcx                              ; discard stack struct cleanly
    push    rax                              ; preserve write result

    mov     eax, SYS_close
    mov     edi, ebx
    syscall

    pop     rax
    cmp     rax, 8
    jne     .err_ret
    xor     eax, eax
    pop     rbx
    ret

.err_ret:
    mov     eax, -1
    pop     rbx
    ret

; int asm_case_eq_17(const char *a, const char *b)
; Case-insensitive exact match of a 17-byte MAC ("XX:XX:XX:XX:XX:XX")
; where b may end with NUL, '\n', or '\r'. Returns 1 on match, 0 otherwise.
asm_case_eq_17:
    xor     ecx, ecx
.loop:
    cmp     ecx, 17
    je      .check_term
    movzx   eax, byte [rdi + rcx]
    test    al, al
    jz      .no_match
    movzx   edx, byte [rsi + rcx]
    cmp     al, 'A'
    jb      .norm_b
    cmp     al, 'Z'
    ja      .norm_b
    or      al, 0x20
.norm_b:
    cmp     dl, 'A'
    jb      .cmp_ch
    cmp     dl, 'Z'
    ja      .cmp_ch
    or      dl, 0x20
.cmp_ch:
    cmp     al, dl
    jne     .no_match
    inc     ecx
    jmp     .loop

.check_term:
    movzx   edx, byte [rsi + 17]
    test    dl, dl
    jz      .match
    cmp     dl, 10                           ; '\n'
    je      .match
    cmp     dl, 13                           ; '\r'
    je      .match
.no_match:
    xor     eax, eax
    ret
.match:
    mov     eax, 1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
