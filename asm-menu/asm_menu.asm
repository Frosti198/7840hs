; =============================================================================
; asm-menu: Pure x86-64 NASM + AVX-512 Static Wayland Overlay Menu
; Zero libc, zero libwayland, zero freetype. Direct Linux syscalls + raw Wayland
; wire protocol (wl_compositor, wl_shm + memfd_create, zwlr_layer_shell_v1,
; wl_seat/wl_keyboard). Nord Dark UI with 8x16 ASCII + Russian Cyrillic font.
;
; Usage: printf "Item 1\nItem 2\n" | asm-menu [-p "Prompt > "]
; Exit:  0 + selected line on stdout (Enter), 1 on cancel (Esc / closed)
; =============================================================================
BITS 64
default rel

; --- Linux x86-64 syscall numbers ---
%define SYS_read          0
%define SYS_write         1
%define SYS_close         3
%define SYS_poll          7
%define SYS_mmap          9
%define SYS_munmap        11
%define SYS_socket        41
%define SYS_connect       42
%define SYS_sendmsg       46
%define SYS_recvmsg       47
%define SYS_exit          60
%define SYS_ftruncate     77
%define SYS_memfd_create  319

%define AF_UNIX           1
%define SOCK_STREAM       1
%define SOL_SOCKET        1
%define SCM_RIGHTS        1
%define PROT_READ         1
%define PROT_WRITE        2
%define MAP_SHARED        1
%define POLLIN            1

; --- Wayland fixed object IDs (MUST be strictly sequential in creation order!) ---
%define ID_DISPLAY        1
%define ID_REGISTRY       2
%define ID_SYNC1          3
%define ID_COMPOSITOR     4
%define ID_SHM            5
%define ID_LAYER_SHELL    6
%define ID_SEAT           7
%define ID_POOL           8
%define ID_BUFFER         9
%define ID_SURFACE        10
%define ID_LAYER_SURFACE  11
%define ID_KEYBOARD       12

; --- UI geometry (2x HiDPI physical pixels, wl_surface.set_buffer_scale(2)) ---
; Logical size: 640 x (win_h / 2) -> razor-sharp on 2880x1800 HiDPI!
%define WIN_W             1280
%define MAX_VIS_ROWS      10
%define PAD_X             56
%define PAD_TOP           36
%define PAD_BOT           36
%define PROMPT_H          52
%define INNER_PAD         16
%define LIST_Y            (PAD_TOP + PROMPT_H + INNER_PAD)
%define ROW_H             56
%define CARD_R            24
%define SEL_R             12

; Wayland ARGB8888 premultiplied alpha (Nord Dark @ 90% opacity)
%define COL_BG            0xE6292F3A
%define COL_BORDER        0xFF4C566A
%define COL_SEL_BG        0xFF434C5E
%define COL_ACCENT        0xFF88C0D0
%define COL_TEXT          0xFFD8DEE9
%define COL_TEXT_SEL      0xFFECEFF4
%define COL_PROMPT        0xFF88C0D0
%define COL_DIM           0xFF616E88

%define STDIN_CAP         65536
%define MAX_ITEMS         256
%define QUERY_CAP         64
%define RX_CAP            16384

section .rodata
align 8
str_def_prompt:   db "asm-menu > ", 0
str_def_wl:       db "wayland-0", 0
str_memfd_name:   db "asm-menu-shm", 0
str_ns:           db "asm-menu", 0
str_ns_len        equ $ - str_ns

str_wl_comp:      db "wl_compositor", 0
str_wl_shm:       db "wl_shm", 0
str_wl_seat:      db "wl_seat", 0
str_wlr_ls:       db "zwlr_layer_shell_v1", 0

str_env_wld:      db "WAYLAND_DISPLAY=", 0
str_env_xrd:      db "XDG_RUNTIME_DIR=", 0

str_err_wl:       db "asm-menu: cannot connect to Wayland display", 10
str_err_wl_len    equ $ - str_err_wl
str_err_proto:    db "asm-menu: compositor lacks wl_shm/zwlr_layer_shell_v1/wl_seat", 10
str_err_proto_len equ $ - str_err_proto
str_arg_index:    db "--index", 0
str_empty_msg:    db "(no matches)", 0
newline_ch:       db 10

; Linux evdev scancode (0..63) -> lowercase ASCII (0 = non-printable)
align 16
evdev_ascii:
    db 0, 0, '1','2','3','4','5','6','7','8','9','0','-','=', 0, 0   ; 0..15
    db 'q','w','e','r','t','y','u','i','o','p','[',']', 0, 0,'a','s' ; 16..31
    db 'd','f','g','h','j','k','l',';', 39,'`', 0, 92,'z','x','c','v'; 32..47
    db 'b','n','m',',','.','/', 0, '*', 0, ' ', 0, 0, 0, 0, 0, 0     ; 48..63

align 16
%include "font_data.inc"

section .bss
align 16
stdin_buf:        resb STDIN_CAP
stdin_len:        resq 1

item_ptrs:        resq MAX_ITEMS
item_lens:        resd MAX_ITEMS
icon_ptrs:        resq MAX_ITEMS
item_cnt:         resd 1

filt_idx:         resd MAX_ITEMS
filt_cnt:         resd 1
sel_idx:          resd 1

query_buf:        resb QUERY_CAP + 4
query_len:        resd 1

prompt_ptr:       resq 1
index_mode:       resd 1
num_tmp:          resb 16
env_wld:          resq 1
env_xrd:          resq 1

sock_addr:        resb 110
wl_fd:            resd 1
shm_fd:           resd 1
shm_size:         resq 1
fb_ptr:           resq 1
win_h:            resd 1
vis_rows:         resd 1

; Discovered global names & versions
g_comp_name:      resd 1
g_shm_name:       resd 1
g_ls_name:        resd 1
g_seat_name:      resd 1
g_seat_ver:       resd 1

sync1_done:       resd 1
configured:       resd 1
closed_flag:      resd 1
accepted:         resd 1
cancelled:        resd 1

rx_buf:           resb RX_CAP
rx_len:           resq 1
tx_buf:           resb 512
cmsg_buf:         resb 256
iov_tmp:          resq 2
msghdr_tmp:       resb 56
pollfd_tmp:       resb 8
rep_key:          resd 1
rep_timeout:      resd 1

section .text
global asm_menu_main
extern draw_png_thumb
extern draw_png_preview

; =============================================================================
; Entry point: int asm_menu_main(int argc, char** argv, char** envp)
; =============================================================================
asm_menu_main:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; argc
    mov     r13, rsi                ; argv
    mov     r14, rdx                ; envp

    lea     rax, [str_def_prompt]
    mov     [prompt_ptr], rax

    ; Parse argv for -p <prompt>, --index (and ignore --dmenu, --minimal-lines, -w/-l <arg>)
    mov     rcx, 1
.arg_loop:
    cmp     rcx, r12
    jge     .args_done
    mov     rdi, [r13 + rcx*8]
    cmp     byte [rdi], '-'
    jne     .arg_next
    cmp     byte [rdi + 1], 'p'
    jne     .chk_wl_arg
    cmp     byte [rdi + 2], 0
    jne     .chk_wl_arg
    inc     rcx
    cmp     rcx, r12
    jge     .args_done
    mov     rax, [r13 + rcx*8]
    mov     [prompt_ptr], rax
    jmp     .arg_next
.chk_wl_arg:
    ; skip -w <N> or -l <N>
    cmp     byte [rdi + 1], 'w'
    je      .chk_wl_zero
    cmp     byte [rdi + 1], 'l'
    jne     .chk_idx_arg
.chk_wl_zero:
    cmp     byte [rdi + 2], 0
    jne     .chk_idx_arg
    inc     rcx
    jmp     .arg_next
.chk_idx_arg:
    push    rcx
    lea     rsi, [str_arg_index]
    call    str_eq
    pop     rcx
    test    eax, eax
    jz      .arg_next
    mov     dword [index_mode], 1
.arg_next:
    inc     rcx
    jmp     .arg_loop

.args_done:
    ; Walk envp (already in r14)
.env_loop:
    mov     rdi, [r14]
    test    rdi, rdi
    jz      .env_done
    lea     rsi, [str_env_wld]
    call    str_prefix
    test    rax, rax
    jz      .chk_xrd
    mov     [env_wld], rax
    jmp     .env_next
.chk_xrd:
    lea     rsi, [str_env_xrd]
    call    str_prefix
    test    rax, rax
    jz      .env_next
    mov     [env_xrd], rax
.env_next:
    add     r14, 8
    jmp     .env_loop

.env_done:
    ; 1. Read all menu items from stdin
    call    read_stdin_items
    cmp     dword [item_cnt], 0
    je      .exit_cancel

    ; Compute window height based on item count (at least 6 rows tall if any PNG exists so preview is large!)
    mov     eax, [item_cnt]
    cmp     eax, MAX_VIS_ROWS
    jle     .rows_ok
    mov     eax, MAX_VIS_ROWS
.rows_ok:
    mov     [vis_rows], eax
    mov     edx, eax
    cmp     edx, 6
    jge     .h_calc
    ; Check if any item has an icon
    xor     ecx, ecx
.chk_any_icon:
    cmp     ecx, [item_cnt]
    jge     .h_calc
    cmp     qword [icon_ptrs + rcx*8], 0
    jne     .min_rows_6
    inc     ecx
    jmp     .chk_any_icon
.min_rows_6:
    mov     edx, 6
.h_calc:
    imul    edx, ROW_H
    add     edx, LIST_Y + PAD_BOT
    mov     [win_h], edx

    ; Initialize filtered list (all items)
    call    refilter_items

    ; 2. Connect to Wayland socket
    call    wl_connect
    test    eax, eax
    js      .err_wl_exit

    ; 3. wl_display.get_registry(ID_REGISTRY) + wl_display.sync(ID_SYNC1)
    call    wl_send_init_registry

    ; 4. Pump events until sync1_done
.wait_sync1:
    cmp     dword [sync1_done], 0
    jne     .sync1_ok
    call    wl_recv_and_dispatch
    test    eax, eax
    jle     .exit_cancel
    jmp     .wait_sync1

.sync1_ok:
    ; Verify required globals
    cmp     dword [g_comp_name], 0
    je      .err_proto_exit
    cmp     dword [g_shm_name], 0
    je      .err_proto_exit
    cmp     dword [g_ls_name], 0
    je      .err_proto_exit
    cmp     dword [g_seat_name], 0
    je      .err_proto_exit

    ; 5. Bind globals + create shm framebuffer + create layer_surface + keyboard
    call    wl_bind_and_setup
    test    eax, eax
    js      .exit_cancel

    ; 6. Wait for layer_surface.configure
.wait_cfg:
    cmp     dword [configured], 0
    jne     .cfg_ok
    cmp     dword [closed_flag], 0
    jne     .exit_cancel
    call    wl_recv_and_dispatch
    test    eax, eax
    jle     .exit_cancel
    jmp     .wait_cfg

.cfg_ok:
    ; Initial render + attach + commit
    call    render_and_present
    mov     dword [rep_key], 0
    mov     dword [rep_timeout], -1

    ; 7. Main event loop (poll on wl_fd, 0% idle CPU; timeout active only while key held)
.main_loop:
    cmp     dword [accepted], 0
    jne     .do_accept
    cmp     dword [cancelled], 0
    jne     .exit_cancel
    cmp     dword [closed_flag], 0
    jne     .exit_cancel

    ; poll(&pollfd_tmp, 1, rep_timeout)
    mov     eax, [wl_fd]
    mov     dword [pollfd_tmp], eax
    mov     word [pollfd_tmp + 4], POLLIN
    mov     word [pollfd_tmp + 6], 0
    mov     eax, SYS_poll
    lea     rdi, [pollfd_tmp]
    mov     esi, 1
    mov     edx, [rep_timeout]
    syscall
    test    eax, eax
    js      .main_loop
    jz      .do_repeat

    call    wl_recv_and_dispatch
    test    eax, eax
    jle     .exit_cancel
    jmp     .main_loop

.do_repeat:
    mov     eax, [rep_key]
    test    eax, eax
    jz      .rep_stop
    mov     dword [rep_timeout], 55         ; ~18 steps/sec (medium smooth speed)
    call    handle_key
    jmp     .main_loop
.rep_stop:
    mov     dword [rep_timeout], -1
    jmp     .main_loop

.do_accept:
    ; Output selected item (or 0-based decimal index if --index) + '\n' to stdout
    cmp     dword [filt_cnt], 0
    je      .exit_cancel
    mov     eax, [sel_idx]
    mov     ebx, [filt_idx + rax*4]
    cmp     dword [index_mode], 0
    jne     .emit_index

    mov     rsi, [item_ptrs + rbx*8]
    mov     edx, [item_lens + rbx*4]
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    jmp     .emit_nl

.emit_index:
    ; Format ebx (0..255+) as decimal ASCII into num_tmp
    mov     eax, ebx
    lea     rdi, [num_tmp + 15]
    mov     byte [rdi], 10          ; trailing '\n'
    mov     ecx, 1                  ; len = 1
    mov     r8d, 10
.itoa_lp:
    xor     edx, edx
    div     r8d
    add     dl, '0'
    dec     rdi
    mov     [rdi], dl
    inc     ecx
    test    eax, eax
    jnz     .itoa_lp
    mov     eax, SYS_write
    mov     rsi, rdi
    mov     edx, ecx
    mov     edi, 1
    syscall
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

.emit_nl:
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [newline_ch]
    mov     edx, 1
    syscall
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

.err_wl_exit:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [str_err_wl]
    mov     edx, str_err_wl_len
    syscall
    jmp     .exit_cancel

.err_proto_exit:
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [str_err_proto]
    mov     edx, str_err_proto_len
    syscall

.exit_cancel:
    mov     eax, SYS_exit
    mov     edi, 1
    syscall

; =============================================================================
; Helpers: string prefix & equality
; =============================================================================
; rdi = haystack, rsi = prefix -> rax = ptr after prefix or 0
str_prefix:
.lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .match
    cmp     al, [rdi]
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.match:
    mov     rax, rdi
    ret
.no:
    xor     eax, eax
    ret

; rdi = s1, rsi = s2 -> eax = 1 if equal else 0
str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; rdi = nul-terminated str -> eax = len
str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .dn
    inc     eax
    jmp     .lp
.dn:
    ret

; =============================================================================
; Read stdin and split lines into item_ptrs / item_lens
; =============================================================================
read_stdin_items:
    xor     r12, r12                ; total bytes read
.rd_loop:
    mov     edx, STDIN_CAP - 1
    sub     edx, r12d
    jle     .rd_done
    mov     eax, SYS_read
    xor     edi, edi
    lea     rsi, [stdin_buf + r12]
    syscall
    test    rax, rax
    jle     .rd_done
    add     r12, rax
    jmp     .rd_loop
.rd_done:
    mov     byte [stdin_buf + r12], 0
    mov     [stdin_len], r12

    ; Parse lines
    lea     rsi, [stdin_buf]
    lea     r13, [stdin_buf + r12]
    xor     ecx, ecx                ; item_cnt
.line_loop:
    cmp     rsi, r13
    jge     .parse_done
    cmp     ecx, MAX_ITEMS
    jge     .parse_done
    mov     rdi, rsi                ; line start
.scan_nl:
    cmp     rsi, r13
    jge     .end_line
    cmp     byte [rsi], 10
    je      .end_line
    inc     rsi
    jmp     .scan_nl
.end_line:
    mov     rax, rsi
    sub     rax, rdi                ; line len
    ; strip trailing \r
    test    rax, rax
    jz      .skip_empty
    cmp     byte [rdi + rax - 1], 13
    jne     .store_item
    dec     rax
    test    rax, rax
    jz      .skip_empty
.store_item:
    ; Split at first NUL byte: display text before NUL, optional "icon\x1f<path>" after NUL
    mov     byte [rdi + rax], 0     ; NUL-terminate entire line in place (for icon path!)
    xor     r8d, r8d
.nul_scan:
    cmp     r8d, eax
    jge     .nul_done
    cmp     byte [rdi + r8], 0
    je      .nul_found
    inc     r8d
    jmp     .nul_scan
.nul_found:
    ; Check for "icon\x1f" (5 bytes) right after NUL
    lea     r9d, [r8d + 6]
    cmp     r9d, eax
    jge     .nul_done
    cmp     byte [rdi + r8 + 1], 'i'
    jne     .nul_done
    cmp     byte [rdi + r8 + 2], 'c'
    jne     .nul_done
    cmp     byte [rdi + r8 + 3], 'o'
    jne     .nul_done
    cmp     byte [rdi + r8 + 4], 'n'
    jne     .nul_done
    cmp     byte [rdi + r8 + 5], 0x1F
    jne     .nul_done
    lea     r10, [rdi + r8 + 6]
    mov     [icon_ptrs + rcx*8], r10
.nul_done:
    ; Trim leading spaces/tabs from display text so copied indented/newline text is never blank
    xor     r9d, r9d
.trim_lp:
    cmp     r9d, r8d
    jge     .trim_done
    mov     dl, byte [rdi + r9]
    cmp     dl, ' '
    je      .trim_inc
    cmp     dl, 9
    je      .trim_inc
    jmp     .trim_done
.trim_inc:
    inc     r9d
    jmp     .trim_lp
.trim_done:
    lea     r10, [rdi + r9]
    sub     r8d, r9d
    mov     [item_ptrs + rcx*8], r10
    mov     [item_lens + rcx*4], r8d
    inc     ecx
.skip_empty:
    cmp     rsi, r13
    jge     .parse_done
    inc     rsi                     ; skip '\n'
    jmp     .line_loop
.parse_done:
    mov     [item_cnt], ecx
    ret

; =============================================================================
; Case-insensitive substring filter (ASCII)
; =============================================================================
refilter_items:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    xor     r12d, r12d              ; i = 0
    xor     r13d, r13d              ; out_cnt = 0
    mov     r14d, [query_len]

.item_lp:
    cmp     r12d, [item_cnt]
    jge     .done
    test    r14d, r14d
    jz      .match_yes

    ; Substring search query_buf[0..r14d) in item[r12d]
    mov     rsi, [item_ptrs + r12*8]
    mov     edx, [item_lens + r12*4]
    sub     edx, r14d
    js      .next_item

    xor     ecx, ecx                ; pos = 0..edx
.pos_lp:
    cmp     ecx, edx
    jg      .next_item
    xor     ebx, ebx                ; k = 0..r14d-1
.cmp_lp:
    cmp     ebx, r14d
    jge     .match_yes
    lea     r15d, [ecx + ebx]
    movzx   eax, byte [rsi + r15]
    ; fold ASCII A-Z -> a-z
    cmp     al, 'A'
    jb      .no_fold1
    cmp     al, 'Z'
    ja      .no_fold1
    add     al, 32
.no_fold1:
    movzx   r8d, byte [query_buf + rbx]
    cmp     al, r8b
    jne     .pos_next
    inc     ebx
    jmp     .cmp_lp
.pos_next:
    inc     ecx
    jmp     .pos_lp

.match_yes:
    mov     [filt_idx + r13*4], r12d
    inc     r13d
.next_item:
    inc     r12d
    jmp     .item_lp

.done:
    mov     [filt_cnt], r13d
    cmp     dword [sel_idx], r13d
    jl      .sel_ok
    xor     eax, eax
    mov     [sel_idx], eax
.sel_ok:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Wayland UNIX Socket Connect
; =============================================================================
wl_connect:
    ; Build sockaddr_un in sock_addr: sun_family=AF_UNIX (2 bytes), path (108 bytes)
    mov     word [sock_addr], AF_UNIX
    lea     rdi, [sock_addr + 2]

    mov     rsi, [env_wld]
    test    rsi, rsi
    jnz     .have_wld
    lea     rsi, [str_def_wl]
.have_wld:
    cmp     byte [rsi], '/'
    je      .copy_wld_only

    mov     rdx, [env_xrd]
    test    rdx, rdx
    jz      .copy_wld_only
.cp_xrd:
    mov     al, [rdx]
    test    al, al
    jz      .add_slash
    mov     [rdi], al
    inc     rdi
    inc     rdx
    jmp     .cp_xrd
.add_slash:
    mov     byte [rdi], '/'
    inc     rdi
.copy_wld_only:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rdi
    inc     rsi
    test    al, al
    jnz     .copy_wld_only

    ; socket(AF_UNIX, SOCK_STREAM, 0)
    mov     eax, SYS_socket
    mov     edi, AF_UNIX
    mov     esi, SOCK_STREAM
    xor     edx, edx
    syscall
    test    eax, eax
    js      .fail
    mov     [wl_fd], eax

    ; connect(fd, &sock_addr, 110)
    mov     edi, eax
    mov     eax, SYS_connect
    lea     rsi, [sock_addr]
    mov     edx, 110
    syscall
    test    eax, eax
    js      .fail
    xor     eax, eax
    ret
.fail:
    mov     eax, -1
    ret

; =============================================================================
; Send raw Wayland buffer (rsi = ptr, edx = len)
; =============================================================================
wl_send:
    mov     eax, SYS_write
    mov     edi, [wl_fd]
    syscall
    ret

; Send Wayland buffer + 1 FD via SCM_RIGHTS (rsi = ptr, edx = len, ecx = fd)
wl_send_fd:
    push    rbx
    mov     [iov_tmp], rsi
    mov     [iov_tmp + 8], rdx

    ; Zero msghdr_tmp (56 bytes)
    lea     rdi, [msghdr_tmp]
    xor     eax, eax
    push    rcx
    mov     ecx, 7
    rep     stosq
    pop     rcx

    ; Fill msghdr
    lea     rax, [iov_tmp]
    mov     [msghdr_tmp + 16], rax  ; msg_iov
    mov     qword [msghdr_tmp + 24], 1 ; msg_iovlen
    lea     rax, [cmsg_buf]
    mov     [msghdr_tmp + 32], rax  ; msg_control
    mov     qword [msghdr_tmp + 40], 24 ; CMSG_SPACE(4) = 24 on x86-64

    ; Fill cmsghdr: cmsg_len=20 (CMSG_LEN(4)), cmsg_level=SOL_SOCKET, cmsg_type=SCM_RIGHTS, fd
    mov     qword [cmsg_buf + 0], 20
    mov     dword [cmsg_buf + 8], SOL_SOCKET
    mov     dword [cmsg_buf + 12], SCM_RIGHTS
    mov     dword [cmsg_buf + 16], ecx
    mov     dword [cmsg_buf + 20], 0

    mov     eax, SYS_sendmsg
    mov     edi, [wl_fd]
    lea     rsi, [msghdr_tmp]
    xor     edx, edx
    syscall
    pop     rbx
    ret

; =============================================================================
; Send wl_display.get_registry(2) + wl_display.sync(7)
; =============================================================================
wl_send_init_registry:
    lea     rdi, [tx_buf]
    ; get_registry: obj=1, op=1, size=12, new_id=2
    mov     dword [rdi + 0], ID_DISPLAY
    mov     dword [rdi + 4], (12 << 16) | 1
    mov     dword [rdi + 8], ID_REGISTRY
    ; sync: obj=1, op=0, size=12, new_id=7
    mov     dword [rdi + 12], ID_DISPLAY
    mov     dword [rdi + 16], (12 << 16) | 0
    mov     dword [rdi + 20], ID_SYNC1
    mov     rsi, rdi
    mov     edx, 24
    jmp     wl_send

; =============================================================================
; Helper: append wl_registry.bind(name, iface_str, ver, new_id) to tx_buf
; edi = global_name, rsi = iface_str, edx = ver, ecx = new_id
; =============================================================================
wl_send_bind:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi               ; name
    mov     r13d, edx               ; ver
    mov     r14d, ecx               ; new_id

    mov     rdi, rsi
    call    str_len
    inc     eax                     ; len including NUL
    mov     ebx, eax                ; str_len_nul
    add     eax, 3
    and     eax, ~3                 ; padded_len
    lea     r8d, [eax + 24]         ; total msg size = 8 + 4(name) + 4(slen) + padded + 4(ver) + 4(id)

    lea     rdi, [tx_buf]
    mov     dword [rdi + 0], ID_REGISTRY
    mov     edx, r8d
    shl     edx, 16                 ; opcode = 0
    mov     dword [rdi + 4], edx
    mov     dword [rdi + 8], r12d
    mov     dword [rdi + 12], ebx

    ; Zero pad area then copy string
    lea     rdx, [rdi + 16]
    mov     ecx, eax
    shr     ecx, 2
    push    rdi
    mov     rdi, rdx
    push    rax
    xor     eax, eax
    rep     stosd
    pop     rax
    pop     rdi

    ; Copy ebx bytes from rsi to tx_buf+16
    mov     ecx, ebx
    lea     r9, [rdi + 16]
.cp_s:
    mov     dl, [rsi]
    mov     [r9], dl
    inc     rsi
    inc     r9
    dec     ecx
    jnz     .cp_s

    ; Append ver and new_id at tx_buf + 16 + padded_len
    mov     dword [rdi + 16 + rax], r13d
    mov     dword [rdi + 20 + rax], r14d

    mov     rsi, rdi
    mov     edx, r8d
    call    wl_send

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; =============================================================================
; Bind globals, allocate shm framebuffer, create layer_surface + keyboard
; =============================================================================
wl_bind_and_setup:
    ; Bind wl_compositor (id=3, v4)
    mov     edi, [g_comp_name]
    lea     rsi, [str_wl_comp]
    mov     edx, 4
    mov     ecx, ID_COMPOSITOR
    call    wl_send_bind

    ; Bind wl_shm (id=4, v1)
    mov     edi, [g_shm_name]
    lea     rsi, [str_wl_shm]
    mov     edx, 1
    mov     ecx, ID_SHM
    call    wl_send_bind

    ; Bind zwlr_layer_shell_v1 (id=5, v1)
    mov     edi, [g_ls_name]
    lea     rsi, [str_wlr_ls]
    mov     edx, 1
    mov     ecx, ID_LAYER_SHELL
    call    wl_send_bind

    ; Bind wl_seat (id=6, min(ver, 5))
    mov     edi, [g_seat_name]
    lea     rsi, [str_wl_seat]
    mov     edx, [g_seat_ver]
    cmp     edx, 5
    jle     .sver_ok
    mov     edx, 5
.sver_ok:
    mov     ecx, ID_SEAT
    call    wl_send_bind

    ; Allocate SHM buffer via memfd_create + ftruncate + mmap
    mov     eax, [win_h]
    imul    eax, WIN_W * 4
    mov     [shm_size], rax

    mov     eax, SYS_memfd_create
    lea     rdi, [str_memfd_name]
    xor     esi, esi
    syscall
    test    eax, eax
    js      .fail
    mov     [shm_fd], eax

    mov     edi, eax
    mov     eax, SYS_ftruncate
    mov     rsi, [shm_size]
    syscall
    test    eax, eax
    js      .fail

    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, [shm_size]
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_SHARED
    mov     r8d, [shm_fd]
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .fail
    mov     [fb_ptr], rax

    ; Send wl_shm.create_pool(ID_POOL, fd=shm_fd, size=shm_size)
    lea     rdi, [tx_buf]
    mov     dword [rdi + 0], ID_SHM
    mov     dword [rdi + 4], (16 << 16) | 0
    mov     dword [rdi + 8], ID_POOL
    mov     eax, [shm_size]
    mov     dword [rdi + 12], eax
    mov     rsi, rdi
    mov     edx, 16
    mov     ecx, [shm_fd]
    call    wl_send_fd

    ; Batch: create_buffer + create_surface + get_layer_surface + set_size + set_anchor + set_kb + commit + get_keyboard
    lea     rdi, [tx_buf]
    xor     ebx, ebx

    ; wl_shm_pool.create_buffer(ID_BUFFER, 0, WIN_W, win_h, WIN_W*4, 0=ARGB8888) [32 bytes]
    mov     dword [rdi + rbx + 0], ID_POOL
    mov     dword [rdi + rbx + 4], (32 << 16) | 0
    mov     dword [rdi + rbx + 8], ID_BUFFER
    mov     dword [rdi + rbx + 12], 0
    mov     dword [rdi + rbx + 16], WIN_W
    mov     eax, [win_h]
    mov     dword [rdi + rbx + 20], eax
    mov     dword [rdi + rbx + 24], WIN_W * 4
    mov     dword [rdi + rbx + 28], 0
    add     ebx, 32

    ; wl_compositor.create_surface(ID_SURFACE) [12 bytes]
    mov     dword [rdi + rbx + 0], ID_COMPOSITOR
    mov     dword [rdi + rbx + 4], (12 << 16) | 0
    mov     dword [rdi + rbx + 8], ID_SURFACE
    add     ebx, 12

    ; zwlr_layer_shell_v1.get_layer_surface(ID_LAYER_SURFACE, ID_SURFACE, 0, 3=OVERLAY, "asm-menu") [40 bytes]
    mov     dword [rdi + rbx + 0], ID_LAYER_SHELL
    mov     dword [rdi + rbx + 4], (40 << 16) | 0
    mov     dword [rdi + rbx + 8], ID_LAYER_SURFACE
    mov     dword [rdi + rbx + 12], ID_SURFACE
    mov     dword [rdi + rbx + 16], 0
    mov     dword [rdi + rbx + 20], 3          ; ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY
    mov     dword [rdi + rbx + 24], str_ns_len ; 9 bytes ("asm-menu\0")
    mov     rax, qword [str_ns]
    mov     qword [rdi + rbx + 28], rax
    mov     dword [rdi + rbx + 36], 0          ; NUL + 3 pad bytes
    add     ebx, 40

    ; zwlr_layer_surface_v1.set_size(WIN_W/2, win_h/2) [logical size @ scale=2] [16 bytes]
    mov     dword [rdi + rbx + 0], ID_LAYER_SURFACE
    mov     dword [rdi + rbx + 4], (16 << 16) | 0
    mov     dword [rdi + rbx + 8], WIN_W / 2
    mov     eax, [win_h]
    shr     eax, 1
    mov     dword [rdi + rbx + 12], eax
    add     ebx, 16

    ; wl_surface.set_buffer_scale(2) [opcode 8, 12 bytes]
    mov     dword [rdi + rbx + 0], ID_SURFACE
    mov     dword [rdi + rbx + 4], (12 << 16) | 8
    mov     dword [rdi + rbx + 8], 2
    add     ebx, 12

    ; zwlr_layer_surface_v1.set_anchor(0 = center) [12 bytes]
    mov     dword [rdi + rbx + 0], ID_LAYER_SURFACE
    mov     dword [rdi + rbx + 4], (12 << 16) | 1
    mov     dword [rdi + rbx + 8], 0
    add     ebx, 12

    ; zwlr_layer_surface_v1.set_keyboard_interactivity(1 = EXCLUSIVE) [12 bytes]
    mov     dword [rdi + rbx + 0], ID_LAYER_SURFACE
    mov     dword [rdi + rbx + 4], (12 << 16) | 4
    mov     dword [rdi + rbx + 8], 1
    add     ebx, 12

    ; wl_surface.commit() [8 bytes] (triggers configure)
    mov     dword [rdi + rbx + 0], ID_SURFACE
    mov     dword [rdi + rbx + 4], (8 << 16) | 6
    add     ebx, 8

    ; wl_seat.get_keyboard(ID_KEYBOARD) [12 bytes]
    mov     dword [rdi + rbx + 0], ID_SEAT
    mov     dword [rdi + rbx + 4], (12 << 16) | 1
    mov     dword [rdi + rbx + 8], ID_KEYBOARD
    add     ebx, 12

    mov     rsi, rdi
    mov     edx, ebx
    call    wl_send
    xor     eax, eax
    ret

.fail:
    mov     eax, -1
    ret

; =============================================================================
; Receive Wayland messages (closing any ancillary FDs like keymap) & dispatch
; =============================================================================
wl_recv_and_dispatch:
    push    rbx
    push    r12
    push    r13
    push    r14

    mov     r12, [rx_len]
    lea     rax, [rx_buf + r12]
    mov     [iov_tmp], rax
    mov     rax, RX_CAP
    sub     rax, r12
    mov     [iov_tmp + 8], rax

    lea     rdi, [msghdr_tmp]
    xor     eax, eax
    mov     ecx, 7
    rep     stosq

    lea     rax, [iov_tmp]
    mov     [msghdr_tmp + 16], rax
    mov     qword [msghdr_tmp + 24], 1
    lea     rax, [cmsg_buf]
    mov     [msghdr_tmp + 32], rax
    mov     qword [msghdr_tmp + 40], 256

    mov     eax, SYS_recvmsg
    mov     edi, [wl_fd]
    lea     rsi, [msghdr_tmp]
    xor     edx, edx
    syscall
    test    rax, rax
    jle     .ret_err

    add     r12, rax
    mov     [rx_len], r12

    ; Close any received FDs in cmsg_buf (e.g. wl_keyboard.keymap fd)
    mov     rcx, [msghdr_tmp + 40]  ; msg_controllen
    cmp     rcx, 16
    jb      .no_cmsg
    cmp     dword [cmsg_buf + 8], SOL_SOCKET
    jne     .no_cmsg
    cmp     dword [cmsg_buf + 12], SCM_RIGHTS
    jne     .no_cmsg
    mov     rax, [cmsg_buf + 0]     ; cmsg_len
    sub     rax, 16
    shr     rax, 2                  ; num fds
    xor     ebx, ebx
.close_fds:
    cmp     rbx, rax
    jge     .no_cmsg
    mov     edi, dword [cmsg_buf + 16 + rbx*4]
    push    rax
    push    rbx
    mov     eax, SYS_close
    syscall
    pop     rbx
    pop     rax
    inc     rbx
    jmp     .close_fds
.no_cmsg:

    ; Parse complete Wayland messages in rx_buf[0..r12)
    xor     r13, r13                ; offset = 0
.msg_lp:
    mov     rax, r12
    sub     rax, r13
    cmp     rax, 8
    jb      .compact

    lea     rbx, [rx_buf + r13]
    mov     r14d, dword [rbx + 4]
    mov     ecx, r14d
    shr     ecx, 16                 ; msg size
    and     r14d, 0xFFFF            ; opcode
    cmp     ecx, 8
    jb      .ret_err
    cmp     rax, rcx
    jb      .compact

    mov     edi, dword [rbx + 0]    ; obj_id
    push    rcx
    call    wl_dispatch_one
    pop     rcx
    add     r13, rcx
    jmp     .msg_lp

.compact:
    mov     rcx, r12
    sub     rcx, r13
    mov     [rx_len], rcx
    test    rcx, rcx
    jz      .ret_ok
    test    r13, r13
    jz      .ret_ok
    lea     rdi, [rx_buf]
    lea     rsi, [rx_buf + r13]
    rep     movsb
.ret_ok:
    mov     eax, 1
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.ret_err:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; edi = obj_id, r14d = opcode, rbx = msg_ptr
wl_dispatch_one:
    ; wl_display (ID_DISPLAY=1) -> error (op 0): obj(+8), code(+12), slen(+16), msg(+20)
    cmp     edi, ID_DISPLAY
    jne     .chk_sync
    cmp     r14d, 0
    jne     .done
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [rbx + 20]
    mov     edx, dword [rbx + 16]
    test    edx, edx
    jz      .done
    dec     edx
    syscall
    mov     eax, SYS_write
    mov     edi, 2
    lea     rsi, [newline_ch]
    mov     edx, 1
    syscall
    ret

.chk_sync:
    ; wl_callback (ID_SYNC1) -> done (op 0)
    cmp     edi, ID_SYNC1
    jne     .chk_reg
    cmp     r14d, 0
    jne     .done
    mov     dword [sync1_done], 1
    ret

.chk_reg:
    ; wl_registry (ID_REGISTRY) -> global (op 0)
    cmp     edi, ID_REGISTRY
    jne     .chk_ls
    cmp     r14d, 0
    jne     .done
    ; payload: u32 name (+8), u32 slen (+12), str (+16), u32 ver (+16+padded)
    mov     r8d, dword [rbx + 8]    ; global name
    mov     r9d, dword [rbx + 12]   ; slen
    mov     r10d, r9d
    add     r10d, 3
    and     r10d, ~3                ; padded
    mov     r11d, dword [rbx + 16 + r10] ; version

    lea     rdi, [rbx + 16]
    lea     rsi, [str_wl_comp]
    call    str_eq
    test    eax, eax
    jz      .r_shm
    mov     [g_comp_name], r8d
    ret
.r_shm:
    lea     rdi, [rbx + 16]
    lea     rsi, [str_wl_shm]
    call    str_eq
    test    eax, eax
    jz      .r_ls
    mov     [g_shm_name], r8d
    ret
.r_ls:
    lea     rdi, [rbx + 16]
    lea     rsi, [str_wlr_ls]
    call    str_eq
    test    eax, eax
    jz      .r_seat
    mov     [g_ls_name], r8d
    ret
.r_seat:
    lea     rdi, [rbx + 16]
    lea     rsi, [str_wl_seat]
    call    str_eq
    test    eax, eax
    jz      .done
    mov     [g_seat_name], r8d
    mov     [g_seat_ver], r11d
    ret

.chk_ls:
    ; zwlr_layer_surface_v1 (ID_LAYER_SURFACE)
    cmp     edi, ID_LAYER_SURFACE
    jne     .chk_kb
    cmp     r14d, 0                 ; configure(serial, w, h)
    jne     .chk_ls_closed
    ; ack_configure(serial)
    mov     eax, dword [rbx + 8]
    lea     rdi, [tx_buf]
    mov     dword [rdi + 0], ID_LAYER_SURFACE
    mov     dword [rdi + 4], (12 << 16) | 6
    mov     dword [rdi + 8], eax
    mov     rsi, rdi
    mov     edx, 12
    call    wl_send
    mov     dword [configured], 1
    ret
.chk_ls_closed:
    cmp     r14d, 1                 ; closed()
    jne     .done
    mov     dword [closed_flag], 1
    ret

.chk_kb:
    ; wl_keyboard (ID_KEYBOARD): leave (op 2) or key (op 3): serial(+8), time(+12), key(+16), state(+20)
    cmp     edi, ID_KEYBOARD
    jne     .done
    cmp     r14d, 2                 ; wl_keyboard.leave -> stop any active repeat
    je      .kb_stop_rep
    cmp     r14d, 3
    jne     .done
    mov     eax, dword [rbx + 16]   ; evdev keycode
    cmp     dword [rbx + 20], 0     ; state == WL_KEYBOARD_KEY_STATE_RELEASED
    je      .kb_released
    cmp     dword [rbx + 20], 1     ; state == WL_KEYBOARD_KEY_STATE_PRESSED
    jne     .done
    ; Arm repeat for navigation/backspace keys (Down=108, Up=103, Backspace=14)
    cmp     eax, 108
    je      .kb_arm_rep
    cmp     eax, 103
    je      .kb_arm_rep
    cmp     eax, 14
    je      .kb_arm_rep
    mov     dword [rep_key], 0
    mov     dword [rep_timeout], -1
    jmp     handle_key
.kb_arm_rep:
    mov     [rep_key], eax
    mov     dword [rep_timeout], 250        ; 250ms initial hold delay
    jmp     handle_key
.kb_released:
    cmp     eax, [rep_key]
    jne     .done
.kb_stop_rep:
    mov     dword [rep_key], 0
    mov     dword [rep_timeout], -1
    ret

.done:
    ret

; =============================================================================
; Keyboard handler (eax = Linux evdev scancode)
; =============================================================================
handle_key:
    cmp     eax, 1                  ; KEY_ESC
    je      .k_esc
    cmp     eax, 28                 ; KEY_ENTER
    je      .k_enter
    cmp     eax, 96                 ; KEY_KPENTER
    je      .k_enter
    cmp     eax, 103                ; KEY_UP
    je      .k_up
    cmp     eax, 108                ; KEY_DOWN
    je      .k_down
    cmp     eax, 14                 ; KEY_BACKSPACE
    je      .k_bs

    ; Printable ASCII from evdev_ascii[0..63]
    cmp     eax, 63
    ja      .k_ret
    lea     rdx, [evdev_ascii]
    movzx   ecx, byte [rdx + rax]
    test    cl, cl
    jz      .k_ret
    mov     edx, [query_len]
    cmp     edx, QUERY_CAP - 1
    jge     .k_ret
    mov     [query_buf + rdx], cl
    inc     edx
    mov     byte [query_buf + rdx], 0
    mov     [query_len], edx
    call    refilter_items
    jmp     render_and_present

.k_bs:
    mov     edx, [query_len]
    test    edx, edx
    jz      .k_ret
    dec     edx
    mov     byte [query_buf + rdx], 0
    mov     [query_len], edx
    call    refilter_items
    jmp     render_and_present

.k_up:
    mov     edx, [filt_cnt]
    test    edx, edx
    jz      .k_ret
    mov     eax, [sel_idx]
    dec     eax
    jns     .set_sel
    lea     eax, [edx - 1]
    jmp     .set_sel

.k_down:
    mov     edx, [filt_cnt]
    test    edx, edx
    jz      .k_ret
    mov     eax, [sel_idx]
    inc     eax
    cmp     eax, edx
    jl      .set_sel
    xor     eax, eax
.set_sel:
    mov     [sel_idx], eax
    jmp     render_and_present

.k_enter:
    mov     dword [accepted], 1
    ret
.k_esc:
    mov     dword [cancelled], 1
.k_ret:
    ret

; =============================================================================
; AVX-512 ARGB8888 Fuzzel-Style Renderer (Rounded AA Card + 8-bit AA Font)
; =============================================================================
; fill_rect(edi=x, esi=y, edx=w, ecx=h, r8d=argb)
fill_rect:
    push    rbx
    push    r12
    vpbroadcastd zmm0, r8d
    mov     r9, [fb_ptr]
    mov     r10d, esi               ; cur_y
    add     ecx, esi                ; end_y
.y_lp:
    cmp     r10d, ecx
    jge     .y_done
    mov     eax, r10d
    imul    eax, WIN_W
    add     eax, edi
    lea     r11, [r9 + rax*4]       ; row ptr
    mov     r12d, edx               ; rem pixels
.x_avx:
    cmp     r12d, 16
    jl      .x_tail
    vmovdqu32 [r11], zmm0
    add     r11, 64
    sub     r12d, 16
    jmp     .x_avx
.x_tail:
    test    r12d, r12d
    jz      .y_next
    mov     dword [r11], r8d
    add     r11, 4
    dec     r12d
    jmp     .x_tail
.y_next:
    inc     r10d
    jmp     .y_lp
.y_done:
    pop     r12
    pop     rbx
    ret

; fill_rounded_rect(edi=x, esi=y, edx=w, ecx=h, r8d=fill_col, r9d=border_col_or_0, r10d=radius)
; Smoothly clips corners to radius r10d; if r9d != 0 draws 1px border (and clears outside to 0 if x==0).
fill_rounded_rect:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; Stack locals: [rsp+0]=x0, [rsp+4]=y0, [rsp+8]=w, [rsp+12]=h, [rsp+16]=fill, [rsp+20]=border, [rsp+24]=R, [rsp+28]=R2, [rsp+32]=(R-1)^2
    mov     [rsp + 0], edi
    mov     [rsp + 4], esi
    mov     [rsp + 8], edx
    mov     [rsp + 12], ecx
    mov     [rsp + 16], r8d
    mov     [rsp + 20], r9d
    mov     [rsp + 24], r10d
    mov     eax, r10d
    imul    eax, eax
    mov     [rsp + 28], eax         ; R^2
    mov     eax, r10d
    dec     eax
    imul    eax, eax
    mov     [rsp + 32], eax         ; (R-1)^2

    mov     r15, [fb_ptr]
    xor     r12d, r12d              ; ly = 0..h-1
.ry_lp:
    cmp     r12d, [rsp + 12]
    jge     .ry_done

    ; Compute dy from rounded corner vertical band (0 if in middle)
    xor     r13d, r13d              ; dy = 0
    mov     eax, [rsp + 24]         ; R
    cmp     r12d, eax
    jl      .dy_top
    mov     ebx, [rsp + 12]
    sub     ebx, eax                ; h - R
    cmp     r12d, ebx
    jge     .dy_bot
    jmp     .dy_ready
.dy_top:
    sub     eax, 1
    sub     eax, r12d               ; (R - 1) - ly
    mov     r13d, eax
    jmp     .dy_ready
.dy_bot:
    mov     r13d, r12d
    sub     r13d, ebx               ; ly - (h - R)
.dy_ready:
    mov     eax, [rsp + 4]
    add     eax, r12d               ; py = y0 + ly
    imul    eax, WIN_W
    add     eax, [rsp + 0]
    lea     rbp, [r15 + rax*4]      ; row ptr

    ; Fast path: middle rows (dy == 0)
    test    r13d, r13d
    jnz     .rx_slow
    mov     eax, [rsp + 16]         ; fill
    vpbroadcastd zmm0, eax
    mov     ecx, [rsp + 8]          ; w
    mov     rdi, rbp
.mid_avx:
    cmp     ecx, 16
    jl      .mid_tail
    vmovdqu32 [rdi], zmm0
    add     rdi, 64
    sub     ecx, 16
    jmp     .mid_avx
.mid_tail:
    test    ecx, ecx
    jz      .mid_border
    mov     dword [rdi], eax
    add     rdi, 4
    dec     ecx
    jmp     .mid_tail
.mid_border:
    mov     eax, [rsp + 20]         ; border
    test    eax, eax
    jz      .ry_next
    mov     dword [rbp], eax
    mov     ecx, [rsp + 8]
    dec     ecx
    mov     dword [rbp + rcx*4], eax
    jmp     .ry_next

.rx_slow:
    mov     r14d, r13d
    imul    r14d, r14d              ; dy^2
    xor     ecx, ecx                ; lx = 0..w-1
.rx_lp:
    cmp     ecx, [rsp + 8]
    jge     .ry_next

    ; Compute dx from corner horizontal band
    xor     edx, edx
    mov     eax, [rsp + 24]         ; R
    cmp     ecx, eax
    jl      .dx_left
    mov     ebx, [rsp + 8]
    sub     ebx, eax                ; w - R
    cmp     ecx, ebx
    jge     .dx_right
    jmp     .dx_ready
.dx_left:
    dec     eax
    sub     eax, ecx
    mov     edx, eax
    jmp     .dx_ready
.dx_right:
    mov     edx, ecx
    sub     edx, ebx
.dx_ready:
    ; If dx == 0 (top/bottom straight edge)
    test    edx, edx
    jnz     .chk_corner
    mov     eax, [rsp + 20]
    test    eax, eax
    jz      .put_fill
    cmp     r12d, 0
    je      .put_border
    mov     ebx, [rsp + 12]
    dec     ebx
    cmp     r12d, ebx
    je      .put_border
    jmp     .put_fill

.chk_corner:
    imul    edx, edx
    add     edx, r14d               ; dist2 = dx^2 + dy^2
    cmp     edx, [rsp + 28]         ; > R^2 -> outside
    jg      .put_out
    mov     eax, [rsp + 20]
    test    eax, eax
    jz      .put_fill
    cmp     edx, [rsp + 32]         ; >= (R-1)^2 -> 1px rounded border
    jge     .put_border
.put_fill:
    mov     eax, [rsp + 16]
    mov     dword [rbp + rcx*4], eax
    jmp     .rx_next
.put_border:
    mov     eax, [rsp + 20]
    mov     dword [rbp + rcx*4], eax
    jmp     .rx_next
.put_out:
    cmp     dword [rsp + 0], 0      ; outer card clears outside corners to transparent 0
    jne     .rx_next
    mov     dword [rbp + rcx*4], 0
.rx_next:
    inc     ecx
    jmp     .rx_lp

.ry_next:
    inc     r12d
    jmp     .ry_lp

.ry_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; draw_glyph_aa(edi=x, esi=y, edx=glyph_idx, r8d=fg_argb)
; 8-bit alpha-blended 10x20 JetBrains Mono NL Medium glyph
draw_glyph_aa:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     edx, 160
    ja      .g_done
    imul    edx, GLYPH_BYTES        ; * 200 bytes
    lea     r9, [font_aa + rdx]
    mov     r10, [fb_ptr]

    ; Unpack fg R, G, B into r13d (R), r14d (G), r15d (B)
    mov     r13d, r8d
    shr     r13d, 16
    and     r13d, 0xFF
    mov     r14d, r8d
    shr     r14d, 8
    and     r14d, 0xFF
    mov     r15d, r8d
    and     r15d, 0xFF

    ; Precompute starting framebuffer pointer and max_rows = min(GLYPH_H, win_h - y)
    mov     eax, [win_h]
    sub     eax, esi
    jle     .g_done
    cmp     eax, GLYPH_H
    jle     .rows_clamped
    mov     eax, GLYPH_H
.rows_clamped:
    push    rax                     ; [rsp] = max_rows
    mov     eax, esi
    imul    eax, WIN_W
    add     eax, edi
    lea     r12, [r10 + rax*4]      ; dst row ptr

    xor     r11d, r11d              ; row = 0..max_rows-1
.gy_lp:
    cmp     r11d, [rsp]
    jge     .g_done_pop

    xor     ebx, ebx                ; col = 0..GLYPH_W-1
.gx_lp:
    cmp     ebx, GLYPH_W
    jge     .gy_next
    movzx   ecx, byte [r9]          ; alpha = 0..255
    inc     r9
    test    ecx, ecx
    jz      .gx_next
    cmp     ecx, 255
    jne     .gx_blend
    mov     dword [r12 + rbx*4], r8d
    jmp     .gx_next

.gx_blend:
    mov     eax, dword [r12 + rbx*4] ; bg ARGB (keep in eax across R/G/B)
    mov     ebp, 255
    sub     ebp, ecx                ; inv_a = 255 - a

    ; Preserve bg alpha (or boost softly by glyph coverage: outA = bgA + ((255-bgA)*a)>>8)
    mov     edx, eax
    shr     edx, 24                 ; bgA
    mov     esi, 255
    sub     esi, edx
    imul    esi, ecx
    shr     esi, 8
    add     edx, esi
    shl     edx, 24
    push    rdx                     ; [rsp] = outA << 24

    ; R = (fgR*a + bgR*inv_a + 128) >> 8
    mov     edx, eax
    shr     edx, 16
    and     edx, 0xFF
    imul    edx, ebp
    mov     esi, r13d
    imul    esi, ecx
    add     esi, edx
    add     esi, 128
    shr     esi, 8
    shl     esi, 16
    or      [rsp], rsi

    ; G = (fgG*a + bgG*inv_a + 128) >> 8
    mov     edx, eax
    shr     edx, 8
    and     edx, 0xFF
    imul    edx, ebp
    mov     esi, r14d
    imul    esi, ecx
    add     esi, edx
    add     esi, 128
    shr     esi, 8
    shl     esi, 8
    or      [rsp], rsi

    ; B = (fgB*a + bgB*inv_a + 128) >> 8
    mov     edx, eax
    and     edx, 0xFF
    imul    edx, ebp
    mov     esi, r15d
    imul    esi, ecx
    add     esi, edx
    add     esi, 128
    shr     esi, 8
    pop     rdx
    or      edx, esi

    mov     dword [r12 + rbx*4], edx

.gx_next:
    inc     ebx
    jmp     .gx_lp

.gy_next:
    add     r12, WIN_W * 4
    inc     r11d
    jmp     .gy_lp

.g_done_pop:
    pop     rax
.g_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; draw_utf8_text(rdi=str, esi=len, edx=x, ecx=y, r8d=color, r9d=max_x) -> eax=final_x
draw_utf8_text:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; str
    mov     r13d, esi               ; rem_len
    mov     r14d, edx               ; cur_x
    mov     r15d, ecx               ; y
    mov     ebx, r9d                ; max_x

.t_lp:
    test    r13d, r13d
    jle     .t_done
    lea     eax, [r14d + GLYPH_W]
    cmp     eax, ebx
    jg      .t_done

    movzx   eax, byte [r12]
    inc     r12
    dec     r13d

    cmp     al, 0x80
    jb      .ascii
    cmp     al, 0xD0
    je      .utf2
    cmp     al, 0xD1
    je      .utf2
    ; Common 2-byte symbols (e.g., × = C3 97)
    cmp     al, 0xC3
    jne     .chk_utf3
    test    r13d, r13d
    jle     .t_done
    movzx   ecx, byte [r12]
    inc     r12
    dec     r13d
    cmp     cl, 0x97
    jne     .t_lp
    mov     eax, 'x' - 0x20
    jmp     .emit_g
.chk_utf3:
    cmp     al, 0xE0
    jb      .skip1
    cmp     al, 0xF0
    jb      .utf3
    sub     r13d, 3
    add     r12, 3
    jmp     .t_lp
.utf3:
    ; Map common 3-byte UTF-8 box-drawing & punctuation so copied terminal output is readable
    cmp     r13d, 2
    jl      .t_done
    movzx   ecx, byte [r12]         ; byte 2
    movzx   edx, byte [r12 + 1]     ; byte 3
    add     r12, 2
    sub     r13d, 2
    cmp     al, 0xE2
    jne     .t_lp
    cmp     cl, 0x94                ; box-drawing ─ │ ┌ ┐ └ ┘ ┼
    jne     .u3_80
    cmp     dl, 0x82                ; │
    je      .emit_pipe
    mov     eax, '-' - 0x20
    jmp     .emit_g
.emit_pipe:
    mov     eax, '|' - 0x20
    jmp     .emit_g
.u3_80:
    cmp     cl, 0x80                ; — – • …
    jne     .u3_arr
    cmp     dl, 0xA2                ; •
    je      .emit_star
    cmp     dl, 0xA6                ; …
    je      .emit_dot
    cmp     dl, 0x93                ; –
    je      .emit_dash
    cmp     dl, 0x94                ; —
    je      .emit_dash
    jmp     .t_lp
.u3_arr:
    cmp     cl, 0x86                ; →
    jne     .u3_bul
    mov     eax, '>' - 0x20
    jmp     .emit_g
.u3_bul:
    cmp     cl, 0x97                ; ● ○
    jne     .t_lp
.emit_star:
    mov     eax, '*' - 0x20
    jmp     .emit_g
.emit_dot:
    mov     eax, '.' - 0x20
    jmp     .emit_g
.emit_dash:
    mov     eax, '-' - 0x20
    jmp     .emit_g
.skip1:
    dec     r13d
    inc     r12
    jmp     .t_lp

.utf2:
    test    r13d, r13d
    jle     .t_done
    movzx   ecx, byte [r12]
    inc     r12
    dec     r13d
    and     eax, 0x1F
    shl     eax, 6
    and     ecx, 0x3F
    or      eax, ecx
    cmp     eax, 0x0401             ; Ё
    je      .g_yo_up
    cmp     eax, 0x0451             ; ё
    je      .g_yo_lo
    cmp     eax, 0x0410
    jb      .t_lp
    cmp     eax, 0x044F
    ja      .t_lp
    sub     eax, 0x0410
    add     eax, 95
    jmp     .emit_g
.g_yo_up:
    mov     eax, 159
    jmp     .emit_g
.g_yo_lo:
    mov     eax, 160
    jmp     .emit_g

.ascii:
    cmp     al, 0x20
    jb      .t_lp
    cmp     al, 0x7E
    ja      .t_lp
    sub     eax, 0x20

.emit_g:
    push    r8
    mov     edi, r14d
    mov     esi, r15d
    mov     edx, eax
    call    draw_glyph_aa
    pop     r8
    add     r14d, GLYPH_W
    jmp     .t_lp

.t_done:
    mov     eax, r14d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Render full fuzzel-style frame and commit to Wayland surface
render_and_present:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; 1. Rounded outer card (radius=12, 1px Nord border, transparent corners)
    xor     edi, edi
    xor     esi, esi
    mov     edx, WIN_W
    mov     ecx, [win_h]
    mov     r8d, COL_BG
    mov     r9d, COL_BORDER
    mov     r10d, CARD_R
    call    fill_rounded_rect

    ; 2. Clean fuzzel-style prompt line at top (2x HiDPI coordinates)
    mov     rdi, [prompt_ptr]
    call    str_len
    mov     esi, eax
    mov     rdi, [prompt_ptr]
    mov     edx, PAD_X
    mov     ecx, PAD_TOP + 8
    mov     r8d, COL_PROMPT
    mov     r9d, WIN_W - PAD_X
    call    draw_utf8_text
    mov     r12d, eax               ; x after prompt

    mov     esi, [query_len]
    test    esi, esi
    jz      .draw_cursor
    lea     rdi, [query_buf]
    mov     edx, r12d
    mov     ecx, PAD_TOP + 8
    mov     r8d, COL_TEXT_SEL
    mov     r9d, WIN_W - PAD_X - 8
    call    draw_utf8_text
    mov     r12d, eax

.draw_cursor:
    ; Crisp 3px (1.5 logical px) vertical bar cursor (like fuzzel)
    mov     edi, r12d
    mov     esi, PAD_TOP + 9
    mov     edx, 3
    mov     ecx, 34
    mov     r8d, COL_ACCENT
    call    fill_rect

    ; 3. Draw visible menu rows
    mov     r12d, [filt_cnt]
    test    r12d, r12d
    jnz     .have_rows
    lea     rdi, [str_empty_msg]
    mov     esi, 12
    mov     edx, PAD_X
    mov     ecx, LIST_Y + 10
    mov     r8d, COL_DIM
    mov     r9d, WIN_W - PAD_X
    call    draw_utf8_text
    jmp     .present

.have_rows:
    xor     r13d, r13d              ; scroll_top = 0
    mov     eax, [sel_idx]
    mov     ebx, [vis_rows]
    cmp     eax, ebx
    jl      .scroll_ok
    sub     eax, ebx
    inc     eax
    mov     r13d, eax
.scroll_ok:

    ; Check if currently selected item has a PNG icon -> enable large right-side preview pane!
    xor     r15d, r15d              ; r15d = list_max_x (WIN_W - PAD_X normally, or 660 when preview active)
    mov     r15d, WIN_W - PAD_X
    mov     eax, [sel_idx]
    cmp     eax, r12d
    jge     .no_prev_pane
    mov     ecx, [filt_idx + rax*4]
    mov     r10, [icon_ptrs + rcx*8]
    test    r10, r10
    jz      .no_prev_pane

    ; Draw large preview card on the right half: x=680, y=LIST_Y, w=552, h=(win_h - LIST_Y - PAD_BOT)
    mov     r15d, 650               ; clamp list column width so text never overlaps preview
    push    rcx
    push    r10
    mov     edi, 680
    mov     esi, LIST_Y
    mov     edx, 552
    mov     ecx, [win_h]
    sub     ecx, LIST_Y + PAD_BOT
    mov     r8d, 0xFF232832         ; slightly darker inner card for screenshot contrast
    mov     r9d, COL_BORDER
    mov     r10d, 14
    call    fill_rounded_rect
    pop     r10
    pop     rcx

    ; Call draw_png_preview(fb, WIN_W, win_h, dst_x=692, dst_y=LIST_Y+12, box_w=528, box_h=h-24, path, item_idx)
    push    r12
    push    r13
    mov     eax, [win_h]
    sub     eax, LIST_Y + PAD_BOT + 24
    sub     rsp, 32
    mov     [rsp + 0], rax          ; arg7: box_h
    mov     [rsp + 8], r10          ; arg8: path
    mov     [rsp + 16], rcx         ; arg9: item_idx
    mov     rdi, [fb_ptr]
    mov     esi, WIN_W
    mov     edx, [win_h]
    mov     ecx, 692
    mov     r8d, LIST_Y + 12
    mov     r9d, 528
    call    draw_png_preview
    add     rsp, 32
    pop     r13
    pop     r12

.no_prev_pane:
    xor     r14d, r14d              ; row_i = 0..vis_rows-1
.row_lp:
    cmp     r14d, [vis_rows]
    jge     .present
    lea     eax, [r13d + r14d]
    cmp     eax, r12d
    jge     .present

    mov     ebx, r14d
    imul    ebx, ROW_H
    add     ebx, LIST_Y             ; row_y

    cmp     eax, [sel_idx]
    jne     .row_normal

    ; Fuzzel-style clean rounded selection highlight pill (r=12 @ 2x), width respects preview pane
    push    rax
    mov     edi, PAD_X - 18
    mov     esi, ebx
    mov     edx, r15d
    sub     edx, PAD_X - 28
    mov     ecx, ROW_H - 4
    mov     r8d, COL_SEL_BG
    xor     r9d, r9d
    mov     r10d, SEL_R
    call    fill_rounded_rect
    pop     rax

    mov     r8d, COL_TEXT_SEL
    jmp     .draw_row_txt
.row_normal:
    mov     r8d, COL_TEXT
.draw_row_txt:
    mov     ecx, [filt_idx + rax*4] ; orig item index
    mov     r10, [icon_ptrs + rcx*8]
    mov     edx, PAD_X              ; text_x
    test    r10, r10
    jz      .no_icon

    ; Draw 44x44 PNG thumbnail on left of row, shift text right by 58px
    push    rax
    push    rcx
    push    r8
    push    r10
    sub     rsp, 32
    mov     [rsp + 0], r10          ; arg7: path
    mov     [rsp + 8], rcx          ; arg8: item_idx
    mov     rdi, [fb_ptr]
    mov     esi, WIN_W
    mov     edx, [win_h]
    mov     ecx, PAD_X
    lea     r8d, [ebx + 4]
    mov     r9d, 44
    call    draw_png_thumb
    add     rsp, 32
    pop     r10
    pop     r8
    pop     rcx
    pop     rax
    mov     edx, PAD_X + 58

.no_icon:
    mov     rdi, [item_ptrs + rcx*8]
    mov     esi, [item_lens + rcx*4]
    lea     ecx, [ebx + 10]
    mov     r9d, r15d
    call    draw_utf8_text

    inc     r14d
    jmp     .row_lp

.present:
    ; wl_surface.attach(ID_BUFFER, 0, 0) + damage(0, 0, WIN_W, win_h) + commit()
    lea     rdi, [tx_buf]
    ; attach [20 bytes]
    mov     dword [rdi + 0], ID_SURFACE
    mov     dword [rdi + 4], (20 << 16) | 1
    mov     dword [rdi + 8], ID_BUFFER
    mov     dword [rdi + 12], 0
    mov     dword [rdi + 16], 0
    ; damage [24 bytes]
    mov     dword [rdi + 20], ID_SURFACE
    mov     dword [rdi + 24], (24 << 16) | 2
    mov     dword [rdi + 28], 0
    mov     dword [rdi + 32], 0
    mov     dword [rdi + 36], WIN_W
    mov     eax, [win_h]
    mov     dword [rdi + 40], eax
    ; commit [8 bytes]
    mov     dword [rdi + 44], ID_SURFACE
    mov     dword [rdi + 48], (8 << 16) | 6

    mov     rsi, rdi
    mov     edx, 52
    call    wl_send

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
