; ds4-clone-tune: Pure x86-64 NASM static ELF64 kernel axis & joydev calibrator (nostdlib, 0 .so deps)
; Invoked synchronously by udev on both USB (0003:054C:*) and Bluetooth (0005:054C:*) connect.
; Tunes:
;   - evdev ABS_X/ABS_Y/ABS_RX/ABS_RY (0,1,3,4) [0..255] -> fuzz=3, flat=10 (~4% center deadzone)
;   - evdev ABS_Z/ABS_RZ (2,5) L2/R2 [0..255]              -> fuzz=2, flat=0 (linear travel)
;   - joydev /dev/input/js* JS_CORR_BROKEN centered sticks (0,1,3,4 via JSIOCGAXMAP) -> [118..138]

BITS 64
default rel

%define SYS_close       3
%define SYS_ioctl       16
%define SYS_exit_group  231
%define SYS_openat      257

%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_RDWR          2

; Linux input ioctls (sizeof(struct input_absinfo) == 24 == 0x18)
%define EVIOCGABS_BASE  0x80184540
%define EVIOCSABS_BASE  0x401845c0

; Linux joystick ioctls (sizeof(struct js_corr) == 36 == 0x24)
%define JSIOCGAXES      0x80016a11
%define JSIOCSCORR      0x40246a21
%define JSIOCGCORR      0x80246a22
%define JSIOCGAXMAP     0x80406a32
%define JS_CORR_BROKEN  1

section .rodata
stick_axes: db 0, 1, 3, 4
trig_axes:  db 2, 5
str_event:  db "event", 0

section .bss
abs_buf:    resb 24
num_axes:   resb 1
axmap_buf:  resb 64
alignb 8
corr_buf:   resb 2048                        ; up to 56 axes * 36 bytes

section .text
global _start

_start:
    mov     r12, rsp
    mov     r13, [r12]                       ; argc
    mov     rbx, 1
.arg_loop:
    cmp     rbx, r13
    jge     .done_exit
    mov     rdi, [r12 + rbx*8 + 8]           ; argv[rbx]
    test    rdi, rdi
    jz      .next_arg
    call    process_device
.next_arg:
    inc     rbx
    jmp     .arg_loop

.done_exit:
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

; process_device(rdi = devpath)
process_device:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r14, rdi                         ; save devpath

    ; Find basename after last '/'
    mov     r13, rdi
    mov     rsi, rdi
.base_lp:
    mov     al, [rsi]
    test    al, al
    jz      .base_done
    cmp     al, '/'
    jne     .base_nxt
    lea     r13, [rsi + 1]
.base_nxt:
    inc     rsi
    jmp     .base_lp
.base_done:

    ; Open device (try O_RDWR, fallback O_RDONLY)
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    mov     rsi, r14
    mov     edx, O_RDWR
    xor     r10d, r10d
    syscall
    test    rax, rax
    jns     .opened
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    mov     rsi, r14
    xor     edx, edx                         ; O_RDONLY
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .ret_proc
.opened:
    mov     r12d, eax                        ; fd

    ; Dispatch by basename: "event*" vs "js*"
    mov     rdi, r13
    lea     rsi, [rel str_event]
    mov     ecx, 5
    call    has_prefix
    test    eax, eax
    jnz     .do_evdev

    cmp     word [r13], 0x736a               ; "js" little-endian
    je      .do_joydev
    jmp     .close_fd

.do_evdev:
    ; Tune analog sticks: ABS_X(0), ABS_Y(1), ABS_RX(3), ABS_RY(4) -> fuzz=3, flat=10
    lea     r14, [rel stick_axes]
    xor     ebx, ebx
.stick_lp:
    cmp     ebx, 4
    jge     .do_triggers
    movzx   edi, byte [r14 + rbx]
    mov     esi, 3
    mov     edx, 10
    call    tune_evdev_axis
    inc     ebx
    jmp     .stick_lp

.do_triggers:
    ; Tune L2/R2 triggers: ABS_Z(2), ABS_RZ(5) -> fuzz=2, flat=0 (linear travel)
    lea     r14, [rel trig_axes]
    xor     ebx, ebx
.trig_lp:
    cmp     ebx, 2
    jge     .close_fd
    movzx   edi, byte [r14 + rbx]
    mov     esi, 2
    xor     edx, edx
    call    tune_evdev_axis
    inc     ebx
    jmp     .trig_lp

.do_joydev:
    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, JSIOCGAXES
    lea     rdx, [rel num_axes]
    syscall
    test    rax, rax
    js      .close_fd

    movzx   r14d, byte [rel num_axes]
    cmp     r14d, 1
    jb      .close_fd
    cmp     r14d, 32
    ja      .close_fd

    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, JSIOCGAXMAP
    lea     rdx, [rel axmap_buf]
    syscall
    test    rax, rax
    js      .close_fd

    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, JSIOCGCORR
    lea     rdx, [rel corr_buf]
    syscall
    test    rax, rax
    js      .close_fd

    xor     ebx, ebx
    lea     rsi, [rel corr_buf]
    lea     rdi, [rel axmap_buf]
.corr_lp:
    cmp     ebx, r14d
    jge     .apply_corr
    ; Skip non-JS_CORR_BROKEN entries
    cmp     word [rsi + 34], JS_CORR_BROKEN
    jne     .corr_next
    ; Only tune analog stick axes ABS_X(0), ABS_Y(1), ABS_RX(3), ABS_RY(4); leave triggers linear
    movzx   eax, byte [rdi + rbx]
    cmp     eax, 1
    jle     .chk_bounds                      ; ABS_X(0) or ABS_Y(1)
    cmp     eax, 3
    je      .chk_bounds                      ; ABS_RX(3)
    cmp     eax, 4
    jne     .corr_next                       ; skip ABS_Z(2), ABS_RZ(5), hats
.chk_bounds:
    ; Only tune centered [0..255] sticks where original center bounds sit near ~127..128
    mov     eax, [rsi + 0]                   ; coef[0] (low center bound)
    mov     ecx, [rsi + 4]                   ; coef[1] (high center bound)
    cmp     eax, 110
    jl      .corr_next
    cmp     ecx, 146
    jg      .corr_next
    mov     edx, ecx
    sub     edx, eax
    cmp     edx, 30
    jg      .corr_next

    mov     dword [rsi + 0], 118             ; 128 - 10 deadzone
    mov     dword [rsi + 4], 138             ; 128 + 10 deadzone
    mov     dword [rsi + 8], 4549753         ; (1 << 29) / 118
    mov     dword [rsi + 12], 4588640        ; (1 << 29) / 117
.corr_next:
    add     rsi, 36
    inc     ebx
    jmp     .corr_lp

.apply_corr:
    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, JSIOCSCORR
    lea     rdx, [rel corr_buf]
    syscall

.close_fd:
    mov     eax, SYS_close
    mov     edi, r12d
    syscall
.ret_proc:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tune_evdev_axis(r12d=fd, edi=axis, esi=fuzz, edx=flat)
tune_evdev_axis:
    push    r14
    push    r15
    push    rbp
    mov     ebp, edi                         ; axis
    mov     r14d, esi                        ; target fuzz
    mov     r15d, edx                        ; target flat

    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, EVIOCGABS_BASE
    add     esi, ebp
    lea     rdx, [rel abs_buf]
    syscall
    test    rax, rax
    js      .done_axis

    ; Only tune standard 0..255 DualShock analog axes
    cmp     dword [rel abs_buf + 4], 0       ; minimum == 0
    jne     .done_axis
    cmp     dword [rel abs_buf + 8], 255     ; maximum == 255
    jne     .done_axis

    mov     [rel abs_buf + 12], r14d         ; fuzz
    mov     [rel abs_buf + 16], r15d         ; flat

    mov     eax, SYS_ioctl
    mov     edi, r12d
    mov     esi, EVIOCSABS_BASE
    add     esi, ebp
    lea     rdx, [rel abs_buf]
    syscall

.done_axis:
    pop     rbp
    pop     r15
    pop     r14
    ret

; has_prefix(rdi=str, rsi=prefix, ecx=len) -> eax = 1 or 0
has_prefix:
    xor     edx, edx
.lp:
    cmp     edx, ecx
    je      .yes
    mov     al, [rdi + rdx]
    cmp     al, [rsi + rdx]
    jne     .no
    inc     edx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret
