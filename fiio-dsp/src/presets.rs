use std::fs;
use std::path::Path;

use crate::hid::{EqBand, FilterType, NUM_BANDS};

#[derive(Debug, Clone)]
pub struct ParsedPreset {
    pub preamp_db: f32,
    pub bands: Vec<EqBand>,
}

/// Parses either an EasyEffects output `.json` preset or an AutoEQ `ParametricEq.txt` file.
pub fn parse_preset_file(path: &Path) -> Result<ParsedPreset, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("json")
        || text.trim_start().starts_with('{')
    {
        parse_easyeffects_json(&text)
    } else {
        parse_autoeq_txt(&text)
    }
}

/// Minimal dependency-free parser for EasyEffects `output.equalizer.left.bandN` JSON.
fn parse_easyeffects_json(text: &str) -> Result<ParsedPreset, String> {
    let eq_pos = text
        .find("\"equalizer\"")
        .ok_or("No \"equalizer\" section found in EasyEffects JSON")?;
    let eq_slice = &text[eq_pos..];

    let preamp_db = find_json_number(eq_slice, "\"input-gain\"").unwrap_or(0.0);

    let left_pos = eq_slice
        .find("\"left\"")
        .ok_or("No \"left\" channel section in equalizer JSON")?;
    let left_slice = &eq_slice[left_pos..];
    let end_pos = left_slice.find("\"right\"").unwrap_or(left_slice.len());
    let bands_block = &left_slice[..end_pos];

    let mut bands = Vec::new();
    for idx in 0..32 {
        let key = format!("\"band{idx}\"");
        let Some(pos) = bands_block.find(&key) else {
            continue;
        };
        let rest = &bands_block[pos..];
        let Some(open) = rest.find('{') else { continue };
        let Some(close) = rest[open..].find('}') else { continue };
        let obj = &rest[open..open + close + 1];

        if obj.contains("\"mute\": true") {
            continue;
        }
        let freq = find_json_number(obj, "\"frequency\"").unwrap_or(1000.0);
        let gain = find_json_number(obj, "\"gain\"").unwrap_or(0.0);
        let q = find_json_number(obj, "\"q\"").unwrap_or(1.0);
        let ftype = find_json_string(obj, "\"type\"")
            .and_then(|s| FilterType::from_str(&s))
            .unwrap_or(FilterType::Peak);

        bands.push(EqBand {
            freq_hz: freq.round().clamp(20.0, 20000.0) as u16,
            gain_db: gain,
            q: q.clamp(0.1, 20.0),
            filter_type: ftype,
            active: gain.abs() >= 0.05,
        });
    }

    if bands.is_empty() {
        return Err("No EQ bands found in JSON preset".to_string());
    }
    Ok(ParsedPreset { preamp_db, bands })
}

/// Parses EqualizerAPO / AutoEQ `ParametricEq.txt` (`Preamp: -3.2 dB`, `Filter 1: ON PK Fc 64 Hz Gain 2.5 dB Q 1.41`).
fn parse_autoeq_txt(text: &str) -> Result<ParsedPreset, String> {
    let mut preamp_db = 0.0_f32;
    let mut bands = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Preamp:") {
            if let Some(tok) = rest.split_whitespace().next()
                && let Ok(v) = tok.parse::<f32>()
            {
                preamp_db = v;
            }
            continue;
        }
        if !line.starts_with("Filter") {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if !toks.iter().any(|&t| t.eq_ignore_ascii_case("ON")) {
            continue;
        }
        let mut ftype = FilterType::Peak;
        let mut freq = 1000.0_f32;
        let mut gain = 0.0_f32;
        let mut q = 1.0_f32;

        for w in toks.windows(2) {
            match w[0] {
                "PK" | "LS" | "LSC" | "HS" | "HSC" | "LP" | "HP" => {
                    if let Some(ft) = FilterType::from_str(w[0]) {
                        ftype = ft;
                    }
                }
                "Fc" => {
                    if let Ok(v) = w[1].parse::<f32>() {
                        freq = v;
                    }
                }
                "Gain" => {
                    if let Ok(v) = w[1].parse::<f32>() {
                        gain = v;
                    }
                }
                "Q" => {
                    if let Ok(v) = w[1].parse::<f32>() {
                        q = v;
                    }
                }
                _ => {}
            }
        }
        for &t in &toks {
            if matches!(t, "PK" | "LS" | "LSC" | "HS" | "HSC" | "LP" | "HP")
                && let Some(ft) = FilterType::from_str(t)
            {
                ftype = ft;
            }
        }
        bands.push(EqBand {
            freq_hz: freq.round().clamp(20.0, 20000.0) as u16,
            gain_db: gain,
            q: q.clamp(0.1, 20.0),
            filter_type: ftype,
            active: gain.abs() >= 0.05,
        });
    }

    if bands.is_empty() {
        return Err("No active Filter lines found in AutoEQ file".to_string());
    }
    Ok(ParsedPreset { preamp_db, bands })
}

/// Fits an arbitrary number of bands into the hardware's 6 PEQ slots by selecting the
/// top-6 most impactful non-zero bands (sorted back by frequency).
pub fn fit_to_hardware(preset: &ParsedPreset) -> [EqBand; NUM_BANDS] {
    let mut active: Vec<EqBand> = preset
        .bands
        .iter()
        .copied()
        .filter(|b| b.gain_db.abs() >= 0.05)
        .collect();

    if active.len() > NUM_BANDS {
        active.sort_by(|a, b| b.gain_db.abs().total_cmp(&a.gain_db.abs()));
        active.truncate(NUM_BANDS);
    }
    active.sort_by_key(|b| b.freq_hz);

    let default_freqs = [64, 250, 1000, 2500, 6000, 12000];
    let mut out = [EqBand::flat(1000); NUM_BANDS];
    for i in 0..NUM_BANDS {
        out[i] = active
            .get(i)
            .copied()
            .unwrap_or_else(|| EqBand::flat(default_freqs[i]));
    }
    out
}

fn find_json_number(s: &str, key: &str) -> Option<f32> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let colon = rest.find(':')?;
    let val_str = rest[colon + 1..].trim_start();
    let end = val_str
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(val_str.len());
    val_str[..end].parse::<f32>().ok()
}

fn find_json_string(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let after = after.strip_prefix('"')?;
    let end = after.find('"')?;
    Some(after[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_autoeq_txt_and_fits_6_bands() {
        let txt = "Preamp: -4.2 dB\nFilter 1: ON PK Fc 32 Hz Gain 4.0 dB Q 1.5\nFilter 2: ON LS Fc 105 Hz Gain 2.5 dB Q 0.71\nFilter 3: ON PK Fc 1000 Hz Gain -2.0 dB Q 1.4\n";
        let p = parse_autoeq_txt(txt).unwrap();
        assert_eq!(p.bands.len(), 3);
        assert!((p.preamp_db - (-4.2)).abs() < 0.01);
        let hw = fit_to_hardware(&p);
        assert_eq!(hw[0].freq_hz, 32);
        assert_eq!(hw[1].filter_type, FilterType::LowShelf);
        assert!(hw[0].active);
        assert!(!hw[5].active);
    }
}
