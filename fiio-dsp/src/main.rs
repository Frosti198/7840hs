mod hid;
mod presets;

use std::env;
use std::path::Path;
use std::process::ExitCode;

use hid::{
    EqBand, FACTORY_JD10_BANDS, FilterType, KtHid, NUM_BANDS, OPTIMAL_MIC_BANDS, REG_CHIP,
    REG_DATE, REG_GIT, REG_PRODUCT, REG_PROTO, REG_TIME,
};

fn print_usage() {
    eprintln!(
        "fiio-dsp — Native Hardware DSP Controller for FiiO JD10 (KTMicro KT0231, 31b2:3212)\n\
         \n\
         Usage:\n\
         \x20 fiio-dsp status                                  Read chip firmware & 6-band DAC PEQ (read-only)\n\
         \x20 fiio-dsp eq <on|off>                             Enable or bypass hardware DAC PEQ\n\
         \x20 fiio-dsp band <0..5> <freq> <gain_db> <q> [type] Set one hardware PEQ band (type: pk|ls|hs|lpf|hpf)\n\
         \x20 fiio-dsp apply <preset.json|txt>                 Import EasyEffects JSON or AutoEQ TXT into JD10 DSP\n\
         \x20 fiio-dsp factory                                 Restore original FiiO JD10 factory 6-band tuning\n\
         \x20 fiio-dsp mic <optimal|off|reset>                 Configure hardware ADC/Mic PEQ (HPF 85Hz + voice)\n\
         \x20 fiio-dsp reset                                   Flatten all 6 hardware PEQ bands to 0 dB\n\
         \x20 fiio-dsp read <hex_addr>                         Read raw 32-bit DSP register (read-only)"
    );
}

fn cmd_status(dev: &mut KtHid) -> Result<(), String> {
    let product = dev.read_ascii_string(REG_PRODUCT, 3);
    let chip = dev.read_ascii_string(REG_CHIP, 2);
    let proto = dev.read_reg(REG_PROTO)?;
    let date = dev.read_ascii_string(REG_DATE, 3);
    let time = dev.read_ascii_string(REG_TIME, 2);
    let git = dev.read_ascii_string(REG_GIT, 2);
    let (eq_en, bands) = dev.read_dac_eq()?;
    let (mic_en, mic_bands) = dev.read_adc_eq()?;

    println!("Device:   {product} (KT{chip}, proto 0x{proto:04X}) @ {}", dev.path.display());
    println!("Firmware: {date} {time} ({git})");
    println!("DAC PEQ:  {}", if eq_en { "ENABLED" } else { "BYPASSED" });
    println!("  Band |  Freq Hz | Gain dB |     Q | Type | Active");
    println!("  -----+----------+---------+-------+------+-------");
    for (i, b) in bands.iter().enumerate() {
        println!(
            "    #{i} | {:>8} | {:>+7.1} | {:>5.3} | {:<4} | {}",
            b.freq_hz,
            b.gain_db,
            b.q,
            b.filter_type.short_name(),
            if b.active { "ON" } else { "OFF" }
        );
    }
    println!("ADC Mic:  {}", if mic_en { "ENABLED" } else { "BYPASSED" });
    for (i, b) in mic_bands.iter().enumerate() {
        if b.active || b.gain_db.abs() >= 0.05 {
            println!(
                "    #{i} | {:>8} | {:>+7.1} | {:>5.3} | {:<4} | {}",
                b.freq_hz,
                b.gain_db,
                b.q,
                b.filter_type.short_name(),
                if b.active { "ON" } else { "OFF" }
            );
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    let mut dev = KtHid::open_jd10()?;

    match args[0].as_str() {
        "status" => cmd_status(&mut dev),
        "eq" => {
            let on = match args.get(1).map(|s| s.as_str()) {
                Some("on" | "1" | "true") => true,
                Some("off" | "0" | "false") => false,
                _ => return Err("Usage: fiio-dsp eq <on|off>".to_string()),
            };
            dev.set_dac_eq_enabled(on)?;
            println!("Hardware DAC PEQ -> {}", if on { "ENABLED" } else { "BYPASSED" });
            Ok(())
        }
        "band" => {
            if args.len() < 5 {
                return Err(
                    "Usage: fiio-dsp band <0..5> <freq> <gain_db> <q> [pk|ls|hs|lpf|hpf]".to_string(),
                );
            }
            let idx: usize = args[1].parse().map_err(|_| "Invalid band index (0..5)")?;
            let freq_hz: u16 = args[2].parse().map_err(|_| "Invalid freq_hz")?;
            let gain_db: f32 = args[3].parse().map_err(|_| "Invalid gain_db")?;
            let q: f32 = args[4].parse().map_err(|_| "Invalid Q")?;
            let filter_type = args
                .get(5)
                .map(|s| FilterType::from_str(s).ok_or_else(|| format!("Unknown filter type '{s}'")))
                .transpose()?
                .unwrap_or(FilterType::Peak);

            let band = EqBand {
                freq_hz,
                gain_db,
                q,
                filter_type,
                active: gain_db.abs() >= 0.05,
            };
            dev.write_dac_band(idx, band)?;
            dev.set_dac_eq_enabled(true)?;
            println!(
                "Band #{idx} -> {} Hz  {:+.1} dB  Q={:.3}  {}",
                band.freq_hz,
                band.gain_db,
                band.q,
                band.filter_type.short_name()
            );
            Ok(())
        }
        "apply" => {
            let file = args.get(1).ok_or("Usage: fiio-dsp apply <preset.json|txt>")?;
            let parsed = presets::parse_preset_file(Path::new(file))?;
            let hw_bands = presets::fit_to_hardware(&parsed);

            for (i, b) in hw_bands.iter().enumerate() {
                dev.write_dac_band(i, *b)?;
            }
            dev.set_dac_eq_enabled(true)?;

            println!(
                "Applied '{}' ({} source bands -> {NUM_BANDS} hardware bands):",
                file,
                parsed.bands.len()
            );
            for (i, b) in hw_bands.iter().enumerate() {
                println!(
                    "  Band #{i}: {:>5} Hz  {:>+5.1} dB  Q={:.3}  {}  [{}]",
                    b.freq_hz,
                    b.gain_db,
                    b.q,
                    b.filter_type.short_name(),
                    if b.active { "ON" } else { "OFF" }
                );
            }
            Ok(())
        }
        "factory" => {
            for (i, b) in FACTORY_JD10_BANDS.iter().enumerate() {
                dev.write_dac_band(i, *b)?;
            }
            dev.set_dac_eq_enabled(true)?;
            println!("Restored original FiiO JD10 factory 6-band DSP tuning.");
            Ok(())
        }
        "mic" => {
            match args.get(1).map(|s| s.as_str()) {
                Some("optimal") => {
                    for (i, b) in OPTIMAL_MIC_BANDS.iter().enumerate() {
                        dev.write_adc_band(i, *b)?;
                    }
                    dev.set_adc_eq_enabled(true)?;
                    println!("Applied optimal hardware ADC/Mic pre-conditioning (HPF 85Hz + voice clarity, 0% CPU).");
                }
                Some("off") => {
                    dev.set_adc_eq_enabled(false)?;
                    println!("Hardware ADC/Mic PEQ -> BYPASSED");
                }
                Some("reset") => {
                    let freqs = [61, 122, 184, 248, 316, 392];
                    for (i, &f) in freqs.iter().enumerate() {
                        dev.write_adc_band(i, EqBand::flat(f))?;
                    }
                    println!("Hardware ADC/Mic PEQ flattened.");
                }
                _ => return Err("Usage: fiio-dsp mic <optimal|off|reset>".to_string()),
            }
            Ok(())
        }
        "reset" => {
            let freqs = [64, 250, 1000, 2500, 6000, 12000];
            for (i, &f) in freqs.iter().enumerate() {
                dev.write_dac_band(i, EqBand::flat(f))?;
            }
            println!("Hardware DAC PEQ flattened (all {NUM_BANDS} bands = 0.0 dB).");
            Ok(())
        }
        "read" => {
            let raw = args.get(1).ok_or("Usage: fiio-dsp read <hex_addr>")?;
            let addr = u32::from_str_radix(raw.trim_start_matches("0x"), 16)
                .map_err(|_| "Invalid hex register address")?;
            let val = dev.read_reg(addr)?;
            println!("reg[0x{addr:02X}] = 0x{val:08X} ({val})");
            Ok(())
        }
        other => Err(format!("Unknown subcommand '{other}'. Run `fiio-dsp --help`.")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
