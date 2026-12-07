use std::fmt;
use std::str::FromStr;

use crate::Error;

/// Playback speed as an exact fraction `num / den`.
///
/// Varispeed changes pitch and duration together, like changing a turntable's speed.
/// A speed above `1` plays faster, raises pitch, and produces fewer output frames.
/// A speed below `1` plays slower, lowers pitch, and produces more output frames.
/// For example, `2/1` plays in half the time at twice the original pitch.
///
/// Apply it with [`Config::with_speed`](crate::Config::with_speed). Audio is still written
/// at the configured output sample rate.
///
/// # Memory, latency, and precision
///
/// Audio is processed in blocks called chunks. Their sizes depend on the reduced ratio
/// `input_rate * num : output_rate * den`. Large terms, such as `9809549/10000000`, can
/// require chunks containing millions of frames (one sample per channel per frame).
/// Larger chunks use more memory and increase the delay before streaming output is available.
///
/// With very large chunks, an entire audio stream is more likely to be shorter than one chunk.
/// If that stream starts abruptly, the default [`Extrapolation::Lpc`](crate::Extrapolation::Lpc),
/// which predicts audio beyond the stream's ends, can introduce an error in the last few output
/// samples (around -80 dB in tests with a sine wave). Higher sample precision does not remove
/// this error. Check chunk sizes with
/// [`Config::chunk_geometry`](crate::Config::chunk_geometry) before creating a resampler.
/// [`Speed::approximate`] can reduce chunk sizes in exchange for a small speed error;
/// check the resulting sizes and speed error for your application.
///
/// # Example
///
/// ```rust
/// use ardftsrc::{Config, Speed};
///
/// // Play about 1.9% slower with lower pitch, keeping the 44.1 kHz output rate.
/// let speed: Speed = "0.9809549".parse()?;
/// let config = Config::new(44_100, 44_100, 2).with_speed(speed);
/// # Ok::<(), ardftsrc::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Speed {
    num: u64,
    den: u64,
}

impl Speed {
    /// Normal playback speed (`1/1`), with no change to pitch or duration.
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Creates an exact playback speed from `num / den` and reduces it to lowest terms.
    ///
    /// For example, `Speed::new(98, 100)` stores `49/50`, for playback 2% slower.
    /// Returns [`Error::InvalidSpeed`] if the numerator or denominator is zero.
    pub fn new(num: u64, den: u64) -> Result<Self, Error> {
        if num == 0 || den == 0 {
            return Err(Error::InvalidSpeed { num, den });
        }
        let divisor = gcd(num, den);
        Ok(Self {
            num: num / divisor,
            den: den / divisor,
        })
    }

    /// Finds the closest speed to `value` using a fraction with both terms at most `max_term`.
    ///
    /// Use this when an exact decimal or fraction requires too much memory or buffering.
    /// For example, `Speed::approximate(0.9809549, 4096)` gives a nearby speed with smaller
    /// terms. Values outside `1 / max_term ..= max_term` use the nearest endpoint.
    ///
    /// This limits the speed's numerator and denominator, not the processing chunk size.
    /// Sample rates also affect chunk sizes; check the result with
    /// [`Config::chunk_geometry`](crate::Config::chunk_geometry). Use [`Speed::as_f64`] to
    /// compare the chosen speed with the requested value.
    ///
    /// Returns [`Error::InvalidSpeedValue`] for zero, negative, infinite, or NaN values,
    /// or [`Error::InvalidSpeedMaxTerm`] if `max_term` is zero.
    pub fn approximate(value: f64, max_term: u32) -> Result<Self, Error> {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::InvalidSpeedValue(value));
        }
        if max_term == 0 {
            return Err(Error::InvalidSpeedMaxTerm);
        }

        // Outside the range of positive bounded fractions, the nearest endpoint is best.
        let max = u64::from(max_term);
        if value >= max as f64 {
            return Self::new(max, 1);
        }
        if value <= 1.0 / max as f64 {
            return Self::new(1, max);
        }

        // Convert the stored float to an exact fraction before comparing candidates.
        // The range checks above keep its terms small enough for u128 arithmetic.
        let (p, q) = exact_fraction(value);
        let (num, den) = best_bounded_fraction(p, q, u128::from(max_term));
        Self::new(num, den)
    }

    /// Returns the numerator of the speed fraction after reduction to lowest terms.
    #[must_use]
    pub fn num(&self) -> u64 {
        self.num
    }

    /// Returns the denominator of the speed fraction after reduction to lowest terms.
    #[must_use]
    pub fn den(&self) -> u64 {
        self.den
    }

    /// Returns a floating-point estimate of the speed for display or comparison.
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl Default for Speed {
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for Speed {
    /// Formats the reduced fraction as `num/den`, such as `3/2` or `1/1`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

impl FromStr for Speed {
    type Err = Error;

    /// Parses an integer, decimal, or fraction without floating-point rounding.
    ///
    /// Examples include `"2"`, `"0.98"`, `".25"`, `"3."`, and `"49/50"`. Surrounding
    /// whitespace and whitespace around `/` are allowed. The result is reduced to lowest terms.
    ///
    /// Signs, exponents, missing fraction terms, and other invalid syntax return
    /// [`Error::ParseSpeed`]. The unreduced numerator and denominator must each fit in a
    /// `u64`; long decimals can exceed this limit even if they would simplify afterward.
    /// A zero numerator or denominator returns [`Error::InvalidSpeed`].
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        let parse_error = || Error::ParseSpeed(s.to_string());

        // Each side of a fraction must contain digits, with optional surrounding whitespace.
        if let Some((num, den)) = s.split_once('/') {
            let num = parse_digits(num.trim()).ok_or_else(parse_error)?;
            let den = parse_digits(den.trim()).ok_or_else(parse_error)?;
            return Self::new(num, den);
        }

        // Build an exact decimal fraction using a power-of-ten denominator.
        // Integers, leading decimal points (.25), and trailing decimal points (3.) are allowed.
        let (int_part, frac_part) = s.split_once('.').unwrap_or((s, ""));
        if int_part.is_empty() && frac_part.is_empty() {
            return Err(parse_error());
        }
        let digits = format!("{int_part}{frac_part}");
        let num = parse_digits(&digits).ok_or_else(parse_error)?;
        let exponent = u32::try_from(frac_part.len()).map_err(|_| parse_error())?;
        let den = 10u64.checked_pow(exponent).ok_or_else(parse_error)?;
        Self::new(num, den)
    }
}

/// Parses one or more ASCII digits as a `u64`; returns `None` for invalid text or overflow.
fn parse_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Returns the exact fraction represented by a positive, normal `f64`.
///
/// The denominator is a power of two. The caller must first restrict the value to
/// `1 / max_term < value < max_term`, where `max_term` is a non-zero `u32`, as in
/// [`Speed::approximate`]. This keeps the bit shifts within the supported range.
fn exact_fraction(value: f64) -> (u128, u128) {
    let bits = value.to_bits();
    let mantissa = u128::from((bits & ((1u64 << 52) - 1)) | (1u64 << 52));
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
    debug_assert!((-85..0).contains(&exponent), "value out of the supported range");
    let mut p = mantissa;
    let mut shift = -exponent as u32;

    // Remove factors of two shared by the numerator and denominator.
    let twos = p.trailing_zeros().min(shift);
    p >>= twos;
    shift -= twos;
    (p, 1u128 << shift)
}

/// Finds the closest fraction to `p / q` with both terms at most `max`.
///
/// Successive continued-fraction approximations avoid checking every possible fraction.
/// The caller must supply a ratio strictly between `1 / max` and `max`, with terms small
/// enough that the intermediate products fit in `u128` and the result fits in `u64`.
fn best_bounded_fraction(p: u128, q: u128, max: u128) -> (u64, u64) {
    // Keep the two latest continued-fraction approximations (convergents): h1/k1 and h2/k2.
    // Remainders let us compare their errors without floating-point rounding.
    let (mut h1, mut k1, mut h2, mut k2) = (1u128, 0u128, 0u128, 1u128);
    let (mut num, mut den) = (p, q);
    let mut r2 = q;
    loop {
        let a = num / den;
        let r = num % den;
        let h = a * h1 + h2;
        let k = a * k1 + k2;
        if h > max || k > max {
            // The next approximation exceeds the limit. Compare the previous one with the
            // furthest intermediate fraction (semiconvergent) that still fits.
            let t = ((max - h2) / h1).min((max - k2) / k1);
            if t == 0 {
                break;
            }
            let (sh, sk) = (t * h1 + h2, t * k1 + k2);

            // Compare absolute errors by cross-multiplying, cancelling the common factor q.
            // The previous fraction has error den / (q * k1); the intermediate
            // fraction has error (r2 - t * den) / (q * sk).
            let r1 = den;
            if (r2 - t * r1) * k1 < r1 * sk {
                return (sh as u64, sk as u64);
            }
            break;
        }
        (h2, k2, h1, k1) = (h1, k1, h, k);
        r2 = den;
        (num, den) = (den, r);
        if r == 0 {
            break;
        }
    }
    (h1 as u64, k1 as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_reduces_and_rejects_zero() {
        let speed = Speed::new(2, 4).unwrap();
        assert_eq!((speed.num(), speed.den()), (1, 2));
        assert_eq!(speed, Speed::new(1, 2).unwrap());
        assert!(matches!(Speed::new(0, 1), Err(Error::InvalidSpeed { .. })));
        assert!(matches!(Speed::new(1, 0), Err(Error::InvalidSpeed { .. })));
    }

    #[test]
    fn parses_decimals_exactly() {
        let speed: Speed = "0.9809549".parse().unwrap();
        assert_eq!((speed.num(), speed.den()), (9_809_549, 10_000_000));
        let speed: Speed = "1.5".parse().unwrap();
        assert_eq!((speed.num(), speed.den()), (3, 2));
        let speed: Speed = " 2 ".parse().unwrap();
        assert_eq!(speed, Speed::new(2, 1).unwrap());
        let speed: Speed = ".25".parse().unwrap();
        assert_eq!(speed, Speed::new(1, 4).unwrap());
        let speed: Speed = "3.".parse().unwrap();
        assert_eq!(speed, Speed::new(3, 1).unwrap());
        let speed: Speed = "1.000".parse().unwrap();
        assert_eq!(speed, Speed::ONE);
    }

    #[test]
    fn parses_fractions() {
        let speed: Speed = "147/160".parse().unwrap();
        assert_eq!((speed.num(), speed.den()), (147, 160));
        let speed: Speed = "10 / 20".parse().unwrap();
        assert_eq!(speed, Speed::new(1, 2).unwrap());
    }

    #[test]
    fn rejects_malformed_strings() {
        for bad in ["", ".", "-1", "+1", "1e3", "1.2.3", "a", "1/", "/2", "1/2/3", "0x10", "1/-2"] {
            assert!(matches!(bad.parse::<Speed>(), Err(Error::ParseSpeed(_))), "{bad:?} should not parse");
        }
        assert!(matches!("0".parse::<Speed>(), Err(Error::InvalidSpeed { .. })));
        assert!(matches!("0/5".parse::<Speed>(), Err(Error::InvalidSpeed { .. })));
        // 20 fractional digits overflow the u64 denominator.
        assert!(matches!("0.00000000000000000001".parse::<Speed>(), Err(Error::ParseSpeed(_))));
    }

    #[test]
    fn display_round_trips() {
        let speed = Speed::new(9_809_549, 10_000_000).unwrap();
        assert_eq!(speed.to_string(), "9809549/10000000");
        assert_eq!(speed.to_string().parse::<Speed>().unwrap(), speed);
    }

    #[test]
    fn approximate_finds_known_best_fractions() {
        // Classic best approximations of pi.
        let pi = Speed::approximate(std::f64::consts::PI, 1000).unwrap();
        assert_eq!((pi.num(), pi.den()), (355, 113));
        let pi = Speed::approximate(std::f64::consts::PI, 10).unwrap();
        assert_eq!((pi.num(), pi.den()), (3, 1));
        let pi = Speed::approximate(std::f64::consts::PI, 22).unwrap();
        assert_eq!((pi.num(), pi.den()), (22, 7));
        // The next convergent (355/113) is out of bounds, so the last convergent wins.
        let pi = Speed::approximate(std::f64::consts::PI, 340).unwrap();
        assert_eq!((pi.num(), pi.den()), (333, 106));
        // A semiconvergent between 22/7 and 333/106 beats both convergents within the bound.
        let pi = Speed::approximate(std::f64::consts::PI, 200).unwrap();
        assert_eq!((pi.num(), pi.den()), (179, 57));
        // Exact values come back exactly.
        assert_eq!(Speed::approximate(0.75, 100).unwrap(), Speed::new(3, 4).unwrap());
        assert_eq!(Speed::approximate(1.0, 1).unwrap(), Speed::ONE);
    }

    #[test]
    fn approximate_bounds_both_terms() {
        // Above 1 the numerator is the larger term, so it must be bounded too.
        let speed = Speed::approximate(1.0 / 0.9809549, 65_536).unwrap();
        assert!(speed.num() <= 65_536 && speed.den() <= 65_536);
        let speed = Speed::approximate(0.9809549, 65_536).unwrap();
        assert!(speed.num() <= 65_536 && speed.den() <= 65_536);
        assert!((speed.as_f64() - 0.9809549).abs() < 1e-9);
    }

    #[test]
    fn approximate_is_best_within_bound() {
        // Brute-force check against every fraction with small terms.
        let max = 60u64;
        for value in [0.123_456, 0.5, 0.9809549, 1.0194, 1.618_033_988_749_895, 7.77, 41.3] {
            let got = Speed::approximate(value, max as u32).unwrap();
            let got_err = (got.as_f64() - value).abs();
            for den in 1..=max {
                for num in 1..=max {
                    let err = (num as f64 / den as f64 - value).abs();
                    assert!(got_err <= err + 1e-15, "{value}: got {got}, but {num}/{den} is closer");
                }
            }
        }
    }

    #[test]
    fn approximate_clamps_and_rejects() {
        assert_eq!(Speed::approximate(1e9, 100).unwrap(), Speed::new(100, 1).unwrap());
        assert_eq!(Speed::approximate(1e-9, 100).unwrap(), Speed::new(1, 100).unwrap());
        assert!(matches!(Speed::approximate(0.0, 100), Err(Error::InvalidSpeedValue(_))));
        assert!(matches!(Speed::approximate(-1.0, 100), Err(Error::InvalidSpeedValue(_))));
        assert!(matches!(Speed::approximate(f64::NAN, 100), Err(Error::InvalidSpeedValue(_))));
        assert!(matches!(Speed::approximate(f64::INFINITY, 100), Err(Error::InvalidSpeedValue(_))));
        assert!(matches!(Speed::approximate(1.0, 0), Err(Error::InvalidSpeedMaxTerm)));
    }
}
