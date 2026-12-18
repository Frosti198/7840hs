use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

pub const KT_VID: u16 = 0x31B2;
pub const JD10_PID: u16 = 0x3212;

const RPT_ID: u8 = 0x4B;
const RPT_SIZE: usize = 11;
const CMD_READ: u8 = 0x52;  // 'R'
const CMD_WRITE: u8 = 0x57; // 'W'

// Verified live register map for FiiO JD10 (KT0231, Protocol 0x0300)
pub const REG_PROTO: u32 = 0x01;
pub const REG_CHIP: u32 = 0x02;
pub const REG_DATE: u32 = 0x0A;
pub const REG_TIME: u32 = 0x0E;
pub const REG_GIT: u32 = 0x12;
pub const REG_PRODUCT: u32 = 0x2C;

// 6-band hardware DAC PEQ (Headphones)
pub const REG_DAC_EQ_EN: u32 = 0x34;
pub const REG_DAC_EQ_BASE: u32 = 0x35;
// 6-band hardware ADC PEQ (Inline Microphone)
pub const REG_ADC_EQ_EN: u32 = 0x41;
pub const REG_ADC_EQ_BASE: u32 = 0x42;
pub const NUM_BANDS: usize = 6;

// Band B_reg bit 19 (hi16 bit 3 = 0x0008): active band flag on KT0231 proto 0x0300
const BAND_ACTIVE_BIT: u32 = 0x0008_0000;

/// Exact factory FiiO JD10 hardware tuning (backed up from 0x35..0x40 before any modification).
pub const FACTORY_JD10_BANDS: [EqBand; NUM_BANDS] = [
    EqBand { freq_hz: 198, gain_db: -2.5, q: 0.500, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 1085, gain_db: 3.0, q: 0.700, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 2880, gain_db: -4.8, q: 0.700, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 3345, gain_db: 5.9, q: 2.100, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 4300, gain_db: -4.0, q: 5.000, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 6495, gain_db: 10.0, q: 2.900, filter_type: FilterType::Peak, active: true },
];

/// Optimal hardware pre-conditioning for FiiO JD10 inline mic (0% CPU, runs before USB/neural denoiser):
/// HPF 85 Hz (rumble/wind/cable thumps), -2 dB @ 250 Hz (mud), +2.5 dB @ 3200 Hz (clarity), -2 dB @ 7500 Hz (de-ess).
pub const OPTIMAL_MIC_BANDS: [EqBand; NUM_BANDS] = [
    EqBand { freq_hz: 85, gain_db: 0.0, q: 0.707, filter_type: FilterType::HighPass, active: true },
    EqBand { freq_hz: 250, gain_db: -2.0, q: 1.200, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 3200, gain_db: 2.5, q: 1.400, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 7500, gain_db: -2.0, q: 2.000, filter_type: FilterType::Peak, active: true },
    EqBand { freq_hz: 1000, gain_db: 0.0, q: 0.700, filter_type: FilterType::Peak, active: false },
    EqBand { freq_hz: 4000, gain_db: 0.0, q: 0.700, filter_type: FilterType::Peak, active: false },
];

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
}

const POLLIN: i16 = 0x0001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    Peak = 0,
    LowPass = 1,
    HighPass = 2,
    LowShelf = 3,
    HighShelf = 4,
}

impl FilterType {
    pub fn from_u32(v: u32) -> Self {
        match v & 0x7 {
            1 => Self::LowPass,
            2 => Self::HighPass,
            3 => Self::LowShelf,
            4 => Self::HighShelf,
            _ => Self::Peak,
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "p" | "pk" | "peak" | "bell" | "peaking" => Some(Self::Peak),
            "lp" | "lpf" | "lowpass" => Some(Self::LowPass),
            "hp" | "hpf" | "highpass" => Some(Self::HighPass),
            "ls" | "lsq" | "lsc" | "lowshelf" | "lo-shelf" => Some(Self::LowShelf),
            "hs" | "hsq" | "hsc" | "highshelf" | "hi-shelf" => Some(Self::HighShelf),
            _ => None,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Peak => "PK",
            Self::LowPass => "LPF",
            Self::HighPass => "HPF",
            Self::LowShelf => "LS",
            Self::HighShelf => "HS",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqBand {
    pub freq_hz: u16,
    pub gain_db: f32,
    pub q: f32,
    pub filter_type: FilterType,
    pub active: bool,
}

impl EqBand {
    pub fn flat(freq_hz: u16) -> Self {
        Self {
            freq_hz,
            gain_db: 0.0,
            q: 0.700,
            filter_type: FilterType::Peak,
            active: false,
        }
    }

    pub fn encode(self) -> (u32, u32) {
        let freq = self.freq_hz.clamp(20, 20000) as u32;
        let gain_x10 = (self.gain_db.clamp(-24.0, 12.0) * 10.0).round() as i16 as u16 as u32;
        let a_reg = (freq << 16) | gain_x10;

        let ftype = (self.filter_type as u32) & 0x7;
        let active_flag = if self.active { BAND_ACTIVE_BIT } else { 0 };
        let q_x1000 = (self.q.clamp(0.1, 20.0) * 1000.0).round() as u16 as u32;
        let b_reg = active_flag | (ftype << 16) | q_x1000;
        (a_reg, b_reg)
    }

    pub fn decode(a_reg: u32, b_reg: u32) -> Self {
        let freq_hz = ((a_reg >> 16) & 0xFFFF) as u16;
        let gain_x10 = (a_reg & 0xFFFF) as u16 as i16;
        let gain_db = gain_x10 as f32 / 10.0;
        let active = (b_reg & BAND_ACTIVE_BIT) != 0;
        let filter_type = FilterType::from_u32((b_reg >> 16) & 0x7);
        let q = (b_reg & 0xFFFF) as f32 / 1000.0;
        Self {
            freq_hz,
            gain_db,
            q,
            filter_type,
            active,
        }
    }
}

pub struct KtHid {
    file: File,
    pub path: PathBuf,
}

impl KtHid {
    pub fn find_device(vid: u16, pid: u16) -> Option<PathBuf> {
        let vid_s = format!("{vid:04X}");
        let pid_s = format!("{pid:04X}");
        let mut entries: Vec<_> = fs::read_dir("/sys/class/hidraw")
            .ok()?
            .filter_map(|e| e.ok())
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let uevent_path = entry.path().join("device/uevent");
            if let Ok(text) = fs::read_to_string(&uevent_path) {
                let up = text.to_ascii_uppercase();
                if up.contains(&vid_s) && up.contains(&pid_s) {
                    return Some(PathBuf::from("/dev").join(entry.file_name()));
                }
            }
        }
        None
    }

    pub fn open_jd10() -> Result<Self, String> {
        let path = Self::find_device(KT_VID, JD10_PID).ok_or_else(|| {
            format!(
                "FiiO JD10 ({KT_VID:04X}:{JD10_PID:04X}) not found in /sys/class/hidraw. Is it plugged in?"
            )
        })?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                format!(
                    "Cannot open {}: {e}\nHint: run `sudo /home/erolox/Games/fiio-dsp/install_udev.sh` to grant non-root uaccess.",
                    path.display()
                )
            })?;
        Ok(Self { file, path })
    }

    fn xfer(&mut self, tx: [u8; RPT_SIZE], timeout_ms: i32) -> Result<[u8; RPT_SIZE], String> {
        self.file
            .write_all(&tx)
            .map_err(|e| format!("HID write failed: {e}"))?;
        thread::sleep(Duration::from_millis(5));

        let mut pfd = PollFd {
            fd: self.file.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        let ready = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if ready < 0 {
            return Err("HID poll() error".to_string());
        }
        if ready == 0 {
            return Err(format!("HID read timeout ({timeout_ms}ms)"));
        }
        let mut rx = [0u8; RPT_SIZE];
        let n = self
            .file
            .read(&mut rx)
            .map_err(|e| format!("HID read failed: {e}"))?;
        if n < RPT_SIZE {
            return Err(format!("Short HID read: {n} bytes"));
        }
        Ok(rx)
    }

    pub fn read_reg(&mut self, addr: u32) -> Result<u32, String> {
        let tx = build_packet(addr, CMD_READ, 0);
        let rx = self.xfer(tx, 500)?;
        if rx[0] != RPT_ID || rx[5] != CMD_READ {
            return Err(format!("Unexpected read reply: {:02X?}", rx));
        }
        Ok(u32::from_le_bytes([rx[7], rx[8], rx[9], rx[10]]))
    }

    pub fn write_reg(&mut self, addr: u32, value: u32) -> Result<u32, String> {
        let tx = build_packet(addr, CMD_WRITE, value);
        let rx = self.xfer(tx, 500)?;
        if rx[0] != RPT_ID || rx[5] != CMD_WRITE {
            return Err(format!("Unexpected write reply: {:02X?}", rx));
        }
        Ok(u32::from_le_bytes([rx[7], rx[8], rx[9], rx[10]]))
    }

    pub fn read_ascii_string(&mut self, start_reg: u32, count: u32) -> String {
        let mut bytes = Vec::with_capacity((count * 4) as usize);
        for i in 0..count {
            if let Ok(v) = self.read_reg(start_reg + i) {
                for b in v.to_le_bytes() {
                    if b == 0 {
                        return String::from_utf8_lossy(&bytes).trim().to_string();
                    }
                    if b.is_ascii_graphic() || b == b' ' {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    pub fn read_dac_eq(&mut self) -> Result<(bool, [EqBand; NUM_BANDS]), String> {
        let en = (self.read_reg(REG_DAC_EQ_EN)? & 1) != 0;
        let mut bands = [EqBand::flat(1000); NUM_BANDS];
        for (i, slot) in bands.iter_mut().enumerate() {
            let base = REG_DAC_EQ_BASE + (i as u32) * 2;
            let a = self.read_reg(base)?;
            let b = self.read_reg(base + 1)?;
            *slot = EqBand::decode(a, b);
        }
        Ok((en, bands))
    }

    pub fn set_dac_eq_enabled(&mut self, enabled: bool) -> Result<(), String> {
        let cur = self.read_reg(REG_DAC_EQ_EN)?;
        let next = if enabled { cur | 1 } else { cur & !1 };
        self.write_reg(REG_DAC_EQ_EN, next)?;
        Ok(())
    }

    pub fn write_dac_band(&mut self, idx: usize, band: EqBand) -> Result<(), String> {
        if idx >= NUM_BANDS {
            return Err(format!("Band index {idx} out of range (0..{})", NUM_BANDS - 1));
        }
        let (a, b) = band.encode();
        let base = REG_DAC_EQ_BASE + (idx as u32) * 2;
        self.write_reg(base, a)?;
        self.write_reg(base + 1, b)?;
        Ok(())
    }

    pub fn read_adc_eq(&mut self) -> Result<(bool, [EqBand; NUM_BANDS]), String> {
        let en = (self.read_reg(REG_ADC_EQ_EN)? & 1) != 0;
        let mut bands = [EqBand::flat(1000); NUM_BANDS];
        for (i, slot) in bands.iter_mut().enumerate() {
            let base = REG_ADC_EQ_BASE + (i as u32) * 2;
            let a = self.read_reg(base)?;
            let b = self.read_reg(base + 1)?;
            *slot = EqBand::decode(a, b);
        }
        Ok((en, bands))
    }

    pub fn set_adc_eq_enabled(&mut self, enabled: bool) -> Result<(), String> {
        let cur = self.read_reg(REG_ADC_EQ_EN)?;
        let next = if enabled { cur | 1 } else { cur & !1 };
        self.write_reg(REG_ADC_EQ_EN, next)?;
        Ok(())
    }

    pub fn write_adc_band(&mut self, idx: usize, band: EqBand) -> Result<(), String> {
        if idx >= NUM_BANDS {
            return Err(format!("Band index {idx} out of range (0..{})", NUM_BANDS - 1));
        }
        let (a, b) = band.encode();
        let base = REG_ADC_EQ_BASE + (idx as u32) * 2;
        self.write_reg(base, a)?;
        self.write_reg(base + 1, b)?;
        Ok(())
    }
}

pub fn build_packet(addr: u32, cmd: u8, value: u32) -> [u8; RPT_SIZE] {
    let a = addr.to_le_bytes();
    let v = value.to_le_bytes();
    [RPT_ID, a[0], a[1], a[2], a[3], cmd, 0x00, v[0], v[1], v[2], v[3]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_encode_decode_matches_live_jd10_factory_registers() {
        // Live JD10 factory Band #0: 0x35=0x00C6FFE7, 0x36=0x000801F4 -> 198 Hz, -2.5 dB, Q=0.500, PK, active
        let dec = EqBand::decode(0x00C6_FFE7, 0x0008_01F4);
        assert_eq!(dec.freq_hz, 198);
        assert!((dec.gain_db - (-2.5)).abs() < 0.01);
        assert!((dec.q - 0.500).abs() < 0.001);
        assert_eq!(dec.filter_type, FilterType::Peak);
        assert!(dec.active);
        assert_eq!(dec.encode(), (0x00C6_FFE7, 0x0008_01F4));
    }

    #[test]
    fn packet_layout_matches_kt_spec() {
        let pkt = build_packet(0x35, CMD_READ, 0);
        assert_eq!(pkt, [0x4B, 0x35, 0x00, 0x00, 0x00, 0x52, 0x00, 0, 0, 0, 0]);
    }
}
