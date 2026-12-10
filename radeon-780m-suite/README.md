# AMD Ryzen 7 7840HS / Radeon 780M (Phoenix, RDNA 3) Linux Tuning Suite

Custom Linux graphics driver patches (**Mesa 27.0 RADV / ACO / RadeonSI**) and a native Linux kernel **`platform_profile`** power driver (**`phoenix_smu_pmf`**) built and verified on **Mechrevo Wujie 14 (Ryzen 7 7840HS, Radeon 780M, 16 GB LPDDR5X-7500, CachyOS Linux 7.3)**.

---

## Components

### 1. Native Kernel `platform_profile` Driver (`kernel-driver/phoenix_smu_pmf.c`)
For AMD Phoenix laptops (Family `0x19`, Model `0x74`/`0x75`) without ACPI `AMDI0102` PMF support. Registers `/sys/class/platform-profile/` so `powerprofilesctl` (and desktop applets / GameMode) directly control APU wattage via kernel `amd_smn_read`/`amd_smn_write` (no `ryzenadj`, no `/dev/mem`):

| `powerprofilesctl` Profile | STAPM | Fast PPT | Slow PPT | Tctl Temp |
| :--- | ---: | ---: | ---: | ---: |
| `power-saver` (`low-power`) | 20 W | 25 W | 20 W | 80 °C |
| `balanced` | 35 W | 42 W | 35 W | 85 °C |
| `performance` | 54 W | 60 W | 54 W | 90 °C |

**Install with DKMS (auto-loads on boot & rebuilds on kernel updates):**
```bash
sudo pacman -S --needed dkms
sudo cp -r kernel-driver /usr/src/phoenix-smu-pmf-1.0
sudo dkms add -m phoenix-smu-pmf -v 1.0
sudo dkms build -m phoenix-smu-pmf -v 1.0
sudo dkms install -m phoenix-smu-pmf -v 1.0
echo phoenix_smu_pmf | sudo tee /etc/modules-load.d/phoenix-smu-pmf.conf
```

---

### 2. Custom Mesa RADV / ACO / RadeonSI Patch (`patches/780m-gfx1103.patch`)
Targeted RDNA 3 iGPU optimizations (isolated install, does not modify system Mesa):
- **Dedicated SDMA Hardware Transfer Queue (`QUEUE_TRANSFER_BIT`)** enabled by default on GFX11 APUs (offloads buffer/texture transfers from GFX and Async Compute queues used by FSR 4.1.2 Lite).
- **2× Wider ACO ILP / VOPD Scheduler Window (`num_nodes: 32 → 64`, `uint64_t`)** in `aco_scheduler_ilp.cpp` for better RDNA 3 `VOPD` dual-issue pairing and DDR5/LDS latency hiding.
- **L2 Cache (`GL2C`, 2 MB) Optimization:** `fpovs_per_batch = 255` (RADV + RadeonSI), 4-RB alpha-test binning fix (`max_render_backends > 4`), and `ACCESS_NON_TEMPORAL` (`SLC=1`) for streaming buffer clears/copies.
- **MRT-Safe Smart Adaptive Hardware VRS (`RADV_780M_VRS=2x1|2x2|off`):** hardware VRS on single-target high-res (`>= 1920px`) 3D depth passes, keeping 2D UI, text, edges, and MRT G-buffer/motion vectors at native `1×1`.
- **RDNA 3 APU Defaults:** `use_ngg_culling = true`, `cs_wave_size = 32` (native for WMMA), `ge_wave_size = 32`, `ps_wave_size = 64`, `always_valid_bos`.

**Build isolated Mesa:**
```bash
git clone --depth=1 https://gitlab.freedesktop.org/mesa/mesa.git mesa
git -C mesa apply ../patches/780m-gfx1103.patch
./build.sh patched
```

**Run games (Steam Launch Options):**
```bash
# Default (Smart VRS 2x1 + SDMA + ACO 64-node + L2 + NGG + Wave32)
/home/erolox/780m/run-with-780m-driver.sh %command%

# Native 1x1 (e.g. Source 2 / Dota 2)
RADV_780M_VRS=off /home/erolox/780m/run-with-780m-driver.sh %command%
```

---

## Verified Benchmarks (`2880×1800`, Wayland, AC)

- **Vulkan (`vkmark`, `2880×1800`, 29W steady-state):**
  - Stock `Mesa 26.3.1` @ 6400 MT/s: `5162`
  - Stock `Mesa 26.3.1` @ 7500 MT/s: `5571` (**+7.92%**)
  - **Patched `Mesa 27.0` @ 7500 MT/s:** **`5725`** (**+10.91% total**, `vertex` **+18.2%**, `texture` **+16.3%**)
- **Hardware L2 Cache (`GL2C_0003` / `GL2C_0043`, `glmark2-wayland`, `2880×1800`):**
  - `fpovs_per_batch=255`: **−5.9% L2 misses to DDR5** (`505,311 → 475,640`), **−7.0% L2 requests**, **+5.84% FPS** (`4316 → 4568`).
- **Dota 2 (`timedemo`, 2499 frames, `7500 MT/s`):**
  - Stock @ 29W: `65.25 fps` (P95 `18.6 ms`)
  - Stock @ 54W: `68.31 fps` (P95 `17.5 ms`)
  - **Patched @ 54W (`phoenix_smu_pmf`):** **`70.42 fps`** (**+7.92% total / +3.09% vs Stock @ 54W**, P95 `17.1 ms`, peak `57.1W / 81.0°C`).
