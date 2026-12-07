//! Checks that playback speed changes pitch and output length through the public resamplers.
//! Covers speed combined with sample-rate conversion, preliminary decimation, and streaming,
//! plus chunk-size reporting and invalid ratios. Rodio pacing, duration, and seeking tests
//! are in `src/rodio.rs`.

use ardftsrc::{Config, Error, InterleavedResampler, PlanarResampler, RealtimeResampler, Speed};

/// Generates a mono sine wave at `hz` hertz for `seconds`, sampled at `rate` frames per second.
fn sine(rate: usize, hz: f64, seconds: f64) -> Vec<f64> {
    let frames = (rate as f64 * seconds) as usize;
    (0..frames)
        .map(|frame| 0.5 * (2.0 * std::f64::consts::PI * hz * frame as f64 / rate as f64).sin())
        .collect()
}

fn run_interleaved(config: Config, input: &[f64]) -> Vec<f64> {
    let mut resampler = InterleavedResampler::<f64>::new(config).unwrap();
    resampler.process_all(input).unwrap().interleave()
}

/// Estimates a mono sine wave's frequency in hertz from its rising zero crossings.
///
/// Uses the middle half to avoid start/end effects, and interpolates crossing positions
/// between samples for a more precise estimate.
fn measured_frequency(samples: &[f64], rate: usize) -> f64 {
    let start = samples.len() / 4;
    let end = samples.len() * 3 / 4;
    let crossings: Vec<f64> = (start..end - 1)
        .filter(|&i| samples[i] < 0.0 && samples[i + 1] >= 0.0)
        .map(|i| i as f64 + samples[i] / (samples[i] - samples[i + 1]))
        .collect();
    let (first, last) = (crossings[0], crossings[crossings.len() - 1]);
    (crossings.len() - 1) as f64 * rate as f64 / (last - first)
}

#[test]
fn speed_scales_pitch_and_length() {
    let rate = 44_100;
    let input = sine(rate, 1_000.0, 2.0);

    // Include 19619/20000 (0.98095) to exercise larger fraction terms with FFTs up to 80,000 points.
    for (num, den) in [(5u64, 4u64), (4, 5), (49, 50), (19_619, 20_000)] {
        let speed = Speed::new(num, den).unwrap();
        let config = Config::new(rate, rate, 1).with_speed(speed);
        let output = run_interleaved(config, &input);

        // At equal sample rates, output length is input length divided by speed, rounded up.
        let expected_len = (input.len() as u128 * den as u128).div_ceil(num as u128) as usize;
        assert_eq!(output.len(), expected_len, "length at speed {speed}");

        let expected_hz = 1_000.0 * speed.as_f64();
        let hz = measured_frequency(&output, rate);
        assert!(
            (hz - expected_hz).abs() / expected_hz < 1e-6,
            "speed {speed}: expected {expected_hz} Hz, measured {hz} Hz"
        );
    }
}

#[test]
fn speed_with_rate_change_keeps_output_rate() {
    // A 2% slowdown lowers the 1,000 Hz tone to 980 Hz while the output uses 48 kHz.
    let input = sine(44_100, 1_000.0, 1.0);
    let config = Config::new(44_100, 48_000, 1).with_speed(Speed::new(49, 50).unwrap());
    let output = run_interleaved(config, &input);

    assert_eq!(output.len(), (input.len() * 48_000 * 50).div_ceil(44_100 * 49));
    let hz = measured_frequency(&output, 48_000);
    assert!((hz - 980.0).abs() < 1e-3, "measured {hz} Hz");
}

#[test]
fn speed_matches_relabelled_input_rate() {
    // Playing 44.1 kHz audio at twice the speed uses the same frame ratio as treating
    // the samples as 88.2 kHz input and converting to 44.1 kHz. Expect identical samples.
    let input = sine(44_100, 1_000.0, 0.5);
    let with_speed = run_interleaved(Config::new(44_100, 44_100, 1).with_speed(Speed::new(2, 1).unwrap()), &input);
    let relabelled = run_interleaved(Config::new(88_200, 44_100, 1), &input);
    assert_eq!(with_speed, relabelled);

    let with_speed = run_interleaved(Config::new(48_000, 48_000, 1).with_speed(Speed::new(1, 2).unwrap()), &input);
    let relabelled = run_interleaved(Config::new(24_000, 48_000, 1), &input);
    assert_eq!(with_speed, relabelled);
}

#[test]
fn speed_with_decimation_and_odd_ratio_keeps_pitch() {
    // Speed 9/8 combines with 96 kHz to 12 kHz conversion to give a 9:1 frame ratio.
    // Two input-halving stages leave an exact 9:4 ratio for the FFT stage.
    // The resulting 1,200 Hz tone has 10 samples per cycle, making zero crossings easy to measure.
    let input = sine(96_000, 3_200.0 / 3.0, 1.0);
    let config = Config::new(96_000, 12_000, 1)
        .with_speed(Speed::new(9, 8).unwrap())
        .with_decimate(true);
    let geometry = config.chunk_geometry().unwrap();
    assert_eq!(geometry.decimation_stages, 2);

    let output = run_interleaved(config, &input);
    assert_eq!(output.len(), (input.len() * 12_000 * 8).div_ceil(96_000 * 9));
    let hz = measured_frequency(&output, 12_000);
    assert!((hz - 1_200.0).abs() < 1e-3, "measured {hz} Hz");
}

#[test]
fn planar_streaming_honours_speed() {
    let rate = 44_100;
    let input = sine(rate, 1_000.0, 2.0);
    let config = Config::new(rate, rate, 1).with_speed(Speed::new(4, 5).unwrap());

    let mut resampler = PlanarResampler::<f64>::new(config).unwrap();
    assert_eq!(resampler.expected_output_size(input.len()), input.len() * 5 / 4);
    let output = resampler.process_all(&[input.as_slice()]).unwrap();
    let output = output.get_channel(0).unwrap();
    assert_eq!(output.len(), input.len() * 5 / 4);
    let hz = measured_frequency(output, rate);
    assert!((hz - 800.0).abs() < 1e-3, "measured {hz} Hz");
}

#[test]
fn realtime_streaming_honours_speed() {
    let rate = 44_100;
    let input = sine(rate, 1_000.0, 2.0);
    let config = Config::new(rate, rate, 1).with_speed(Speed::new(5, 4).unwrap());
    let mut resampler = RealtimeResampler::<f64>::new(config).unwrap();

    // Use blocks that do not align with processing chunks, then collect all output after finalization.
    let mut output = Vec::new();
    let mut read_buffer = vec![0.0; 1000];
    for block in input.chunks(777) {
        resampler.write_samples(block).unwrap();
    }
    resampler.finalize().unwrap();
    while let Some(written) = resampler.read_samples(&mut read_buffer) {
        output.extend_from_slice(&read_buffer[..written]);
    }

    assert_eq!(output.len(), input.len() * 4 / 5);
    let hz = measured_frequency(&output, rate);
    assert!((hz - 1_250.0).abs() < 1e-3, "measured {hz} Hz");
}

#[test]
fn odd_decimated_ratio_at_unit_speed_keeps_pitch() {
    // Converting 44.1 kHz to 2.45 kHz gives an 18:1 ratio. Three input-halving stages
    // leave 18:8, or 9:4; preserving this fraction avoids a pitch error from integer rounding.
    let input = sine(44_100, 245.0, 2.0);
    let config = Config::new(44_100, 2_450, 1).with_decimate(true);
    assert_eq!(config.chunk_geometry().unwrap().decimation_stages, 3);

    let output = run_interleaved(config, &input);
    assert_eq!(output.len(), input.len() / 18);
    // Ten samples per cycle make the unchanged 245 Hz pitch easy to measure.
    let hz = measured_frequency(&output, 2_450);
    assert!((hz - 245.0).abs() < 1e-3, "measured {hz} Hz");
}

#[test]
fn unit_speed_same_rate_is_passthrough() {
    let input = sine(44_100, 1_000.0, 0.25);
    let output = run_interleaved(Config::new(44_100, 44_100, 1).with_speed(Speed::ONE), &input);
    assert_eq!(output, input);

    // Matching sample rates must still change output length when playback speed is not 1.
    let output = run_interleaved(Config::new(44_100, 44_100, 1).with_speed(Speed::new(3, 2).unwrap()), &input);
    assert_ne!(output.len(), input.len());
}

#[test]
fn chunk_geometry_reports_large_ratios() {
    let normal = Config::new(44_100, 48_000, 2).chunk_geometry().unwrap();
    assert_eq!(normal.input_chunk_frames, 2352);
    assert_eq!(normal.output_chunk_frames, 2560);
    assert_eq!(normal.max_fft_size(), 5120);

    // At equal sample rates, this exact decimal requires the large frame ratio 9809549:10000000.
    let speed: Speed = "0.9809549".parse().unwrap();
    let large = Config::new(44_100, 44_100, 2).with_speed(speed).chunk_geometry().unwrap();
    assert_eq!(large.input_chunk_frames, 2 * 9_809_549);
    assert_eq!(large.output_chunk_frames, 2 * 10_000_000);
    assert_eq!(large.max_fft_size(), 40_000_000);

    // Allowing a small speed error reduces the largest FFT to fewer than 20,000 points here.
    let approx = Speed::approximate(speed.as_f64(), 4096).unwrap();
    let small = Config::new(44_100, 44_100, 2).with_speed(approx).chunk_geometry().unwrap();
    assert!(small.max_fft_size() < 20_000);
}

#[test]
fn huge_terms_that_cancel_size_output_correctly() {
    // Large rate and speed terms cancel to a 1:1 ratio; output sizing must use that reduced ratio.
    let max = u64::MAX;
    let config = Config::new((max - 1) as usize, max as usize, 1).with_speed(Speed::new(max, max - 1).unwrap());
    let resampler = InterleavedResampler::<f64>::new(config).unwrap();
    assert_eq!(resampler.expected_output_size(2), 2);
}

#[test]
fn rejects_unrepresentable_ratios() {
    // Reject a ratio that cannot produce usable chunks within the FFT size limit.
    let speed = Speed::new(u64::from(u32::MAX), u64::from(u32::MAX) - 1).unwrap();
    let config = Config::new(44_100, 44_100, 1).with_speed(speed);
    assert_eq!(config.validate(), Err(Error::RatioTooLarge));
    assert!(matches!(InterleavedResampler::<f64>::new(config), Err(Error::RatioTooLarge)));

    // Here the chunk factor is capped at 1, and the chunk lengths must be even, so no factor fits
    // the FFT size limit.
    let speed = Speed::new(600_000_000, 599_999_999).unwrap();
    let config = Config::new(44_100, 44_100, 1).with_speed(speed);
    assert_eq!(config.chunk_geometry(), Err(Error::RatioTooLarge));

    // Every accepted geometry stays within the FFT size limit.
    let speed = Speed::new(300_000_000, 299_999_999).unwrap();
    let geometry = Config::new(44_100, 44_100, 1).with_speed(speed).chunk_geometry().unwrap();
    assert!(geometry.max_fft_size() <= i32::MAX as usize);
}
