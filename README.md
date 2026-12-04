# 7840hs — Linux Tools, Drivers & Assembly Utilities

Набор нативных системных утилит, драйверов, плагинов и патчей, написанных для ноутбука **MECHREVO WUJIE 14 (AMD Ryzen 7 7840HS, CachyOS / Niri / Noctalia Shell)**.

## Состав репозитория

| Каталог | Описание | Стек |
| :--- | :--- | :--- |
| `asm-bt-guardian/` | Нативный фоновый демон автоподключения Bluetooth и DS4 (замена Python-скрипта, `~726 KB` PSS) | `x86-64 NASM` + `C23 sd-bus` |
| `asm-clip/` | Автономный менеджер буфера обмена Wayland (`zwlr_data_control_manager_v1`), текст + PNG, 7-дневный TTL и интеграция с `fuzzel` | `x86-64 NASM` (`0` `.so`) |
| `asm-fetch/` | Быстрый системный информер с `AVX-512BW` парсингом `/proc/meminfo` | `x86-64 NASM` (`0` `.so`) |
| `asm-noctalia-msg/` | Минималистичный статический IPC-клиент для сокета Noctalia Shell (`~0.19 ms` P50) | `x86-64 NASM` (`0` `.so`) |
| `asm-rust-c-bench/` | 7 микро-бенчмарков с замером через `perf_event_open`: C vs Rust vs AVX-512 NASM | `C` / `Rust` / `x86-64 NASM` |
| `ds4-clone-pro/` | Калибратор осей ядра (`EVIOCSABS`/`JSIOCSCORR`) + udev/BlueZ-правила для реплик DualShock 4 | `x86-64 NASM` + `udev` |
| `ft9201-driver/` | Нативный C/`libusb` драйвер сканера `FocalTech FT9201 / FT9368` (`2808:9338`, `64x80`) + `libfprint-patch/` | `C11` + `libusb-1.0` + `libfprint` |
| `noctalia-plugins/` | Локальный плагин `wifi-dns-inspector` для Noctalia Shell | `Luau` / `TOML` |
| `larpercord-patch/` | Патч `src/ui/root.zig` (скрытие пустого `+` на вкладке «Друзья») + `.desktop`, `settings.kdl`, правило Niri | `Zig` / `KDL` |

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
