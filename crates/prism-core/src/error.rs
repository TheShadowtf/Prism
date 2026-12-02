use core::fmt;

/// Errors returned by the Prism perceptual hashing engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrismError {
    /// Image dimensions are zero, too small (< 16px), or exceed safety bounds (> 16384px).
    InvalidDimensions { width: u32, height: u32 },
    /// Pixel buffer length does not match `width * height * 3` (canonical sRGB).
    BufferSizeMismatch { expected: usize, actual: usize },
    /// Image has insufficient luminance variance (blank, solid color, or flat gradient).
    LowEntropy { variance: u32 },
    /// Serialized keypoint buffer is malformed or exceeds capacity.
    SerializationError(&'static str),
}

impl fmt::Display for PrismError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions: {}x{}", width, height)
            }
            Self::BufferSizeMismatch { expected, actual } => {
                write!(f, "pixel buffer size mismatch: expected {}, got {}", expected, actual)
            }
            Self::LowEntropy { variance } => {
                write!(f, "image rejected due to low entropy (luminance variance={})", variance)
            }
            Self::SerializationError(msg) => write!(f, "serialization error: {}", msg),
        }
    }
}

impl std::error::Error for PrismError {}
