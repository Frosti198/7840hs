# 7840hs — Linux Tools, Drivers & Assembly Utilities

Набор нативных системных утилит, драйверов, плагинов и патчей, написанных для ноутбука **MECHREVO WUJIE 14 (AMD Ryzen 7 7840HS, CachyOS / Niri / Noctalia Shell)**.

## Состав репозитория

| Каталог | Описание | Стек |
| :--- | :--- | :--- |
| `asm-bt-guardian/` | Нативный фоновый демон автоподключения Bluetooth и DS4 (замена Python-скрипта, `~726 KB` PSS) | `x86-64 NASM` + `C23 sd-bus` |
| `asm-clip/` | Автономный менеджер буфера обмена Wayland (`zwlr_data_control_manager_v1`), текст + PNG, 7-дневный TTL и интеграция с `fuzzel` | `x86-64 NASM` (`0` `.so`) |
| `asm-fetch/` | Быстрый системный информер с `AVX-512BW` парсингом `/proc/meminfo` | `x86-64 NASM` (`0` `.so`) |
| `asm-grep/` | Статический рекурсивный `grep` на `AVX-512BW` (`8.5 КБ`, `0` `.so`, до `7.19 GiB/s`, `2.13×` быстрее `ripgrep` на обходе дерева) | `x86-64 NASM` (`0` `.so`) |
| `asm-ls/` | Нативная статическая замена `ls` на прямых сисколах `getdents64` (`4.2 КБ`, `0` `.so`) | `x86-64 NASM` (`0` `.so`) |
| `asm-menu/` | Нативное Wayland-меню (`zwlr_layer_shell_v1` + `wl_shm` + `wl_keyboard` + `AVX-512` рендерер + 8×16 ASCII/Кириллица, `7.5 КБ`, `0` `.so`) | `x86-64 NASM` (`0` `.so`) |
| `asm-niri-game-mode/` | Нативный демон и one-shot клиент игрового режима Niri (`7.7 КБ`, `44 КБ` RAM в `--watch` vs `30.7 МБ` Python, `107.6×` быстрее) | `x86-64 NASM` (`0` `.so`) |
| `asm-niri-msg/` | Прямой UNIX-сокет клиент `$NIRI_SOCKET` с прозрачным `execve`-fallback (`3.6 КБ`, `0.50 мс` P50, `29.5×` быстрее `niri msg`) | `x86-64 NASM` (`0` `.so`) |
| `asm-noctalia-msg/` | Минималистичный статический IPC-клиент для сокета Noctalia Shell (`~0.19 ms` P50) | `x86-64 NASM` (`0` `.so`) |
| `asm-prompt/` | Замена `starship` (`Nord Minimal Clean`, zero-fork `.git/HEAD`, парсер `/etc/localtime` TZif v2, `3.8 КБ`, `~0.40 мс`) | `x86-64 NASM` (`0` `.so`) |
| `asm-rust-c-bench/` | 7 микро-бенчмарков с замером через `perf_event_open`: C vs Rust vs AVX-512 NASM | `C` / `Rust` / `x86-64 NASM` |
| `av1-cleanroom-bench/` | Clean-room AV1 DSP ядра (`mc_8tap`, `idct_8x8_x4`, `cdef_8x8`, `wiener_7x7`): AVX-512 NASM vs C23 vs `dav1d` (`270.4 FPS` 4K 16T) | `x86-64 NASM` + `C23` |
| `ds4-clone-pro/` | Калибратор осей ядра (`EVIOCSABS`/`JSIOCSCORR`) + udev/BlueZ-правила для реплик DualShock 4 | `x86-64 NASM` + `udev` |
| `fast-dpdfnet-ladspa/` | LADSPA-плагин нейросетевого шумодава микрофона Fast-DPDFNet INT8 (ONNX Runtime) для PipeWire | `C` + `ONNX Runtime` + `LADSPA` |
| `fiio-dsp/` | HID-контроллер аппаратного PEQ FiiO JD10 / JA11 + `udev`-правила | `Rust` + `hidapi` |
| `ft9201-driver/` | Нативный C/`libusb` драйвер сканера `FocalTech FT9201 / FT9368` (`2808:9338`, `64x80`) + `libfprint-patch/` + `pam_ft_dual.so` | `C11` + `libusb-1.0` + `libfprint` |
| `jd10-hifi/` | Hi-Fi DSP v3 для FiiO JD10 (порт-сбалансированный 4×-batched ZMM 8-stage LADSPA, `1975× RT` на `low-power`) + inline PipeWire `filter-graph` | `x86-64 NASM` + `C23` + `PipeWire` |
| `larpercord-patch/` | Патч `src/ui/root.zig` (скрытие пустого `+` на вкладке «Друзья») + `.desktop`, `settings.kdl`, правило Niri | `Zig` / `KDL` |
| `max-opt-bench/` | Бенчмарк максимальных оптимизаций (`-O3 -march=native -ffast-math`, Rust LTO) vs ручной AVX-512 NASM | `C23` / `Rust` / `x86-64 NASM` |
| `noctalia-plugins/` | Локальный плагин `wifi-dns-inspector` для Noctalia Shell | `Luau` / `TOML` |
| `radeon-780m-suite/` | Патчи Mesa 27.0 RDNA3 (`gfx1103`), ядерный драйвер `phoenix_smu_pmf` и A/B бенчмарки | `C` / `Mesa` / `DKMS` |
| `rocm-rdna3-gemm/` | Кастомные HIP/RDNA 3 `gfx1103` WMMA GEMM (`4.62 TFLOPS` FP16 = `2.76×–3.94×` быстрее `rocBLAS`, `8.07 TOPS` INT8) + Wave32 Dual-Issue (`2.01×`/такт) + телеметрия `GFLOPS/W` | `HIP` / `RDNA3 ISA` / `rocBLAS` |
| `ytm-spt/` | Форк `ytmusic-tui` с 5-панельным дизайном `spotify-tui` (`spt`) и оптимизацией (`6.7 МБ`, `10` потоков, `0.00%` idle CPU) | `Rust` (`ratatui` + `libmpv2`) |
| `zen-yt-av1/` | CSP-immune WebExtension v2.6.0 для принудительного аппаратного AV1 на YouTube в Zen Browser / Gecko | `JS` (`WebExtension`) |
| `zram-bench-opt/` | AVX-512 byte-shuffle бенчмарк (`zstd`/`lz4`) и multi-compressor настройка ZRAM | `x86-64 NASM` + `C` |

## Быстрая сборка и проверка

Зависимости для сборки (Arch/CachyOS):
```bash
sudo pacman -S --needed base-devel nasm rust libusb systemd-libs meson ninja python
```

Сборка всех 7 нативных проектов и запуск базовых проверок:
```bash
make all
make test
```

Упаковать чистые исходники в один архив `dist/7840hs.tar.gz`:
```bash
make bundle
```

Очистка сборочных артефактов:
```bash
make clean
```

> Примечание: полные mock/live `test_suite.py` внутри отдельных каталогов (`make -C <dir> test`) устанавливают бинарники в `~/.local/bin` и тестируют живые user-сервисы/Wayland, поэтому в корневом `make test` запускаются без перезаписи активных бинарников.

## Сборка патченного `libfprint` для `FT9201 / FT9368` (`2808:9338`)

1. Скачайте проприетарный Windows matcher DLL и соберите патченный `libfprint v1.94.10`:
   ```bash
   cd ft9201-driver/libfprint-patch
   ./scripts/fetch-blobs.sh
   ./scripts/build.sh
   ```
2. Установите side-by-side `libfprint-2.so.2`, `udev`-правило и PAM для `sudo`:
   ```bash
   cd ..
   make all
   sudo ./install_root.sh
   ```
