//! Local Mandarin dictionary decoding and revision-safe input sessions.
pub mod decoder;
pub mod dictionary;
#[cfg(feature = "ibus")]
pub mod ibus;
pub mod learning;
pub mod model;
pub mod session;
pub use decoder::{Candidate, CandidateSource, Decoder};
pub use dictionary::Dictionary;
pub use session::Session;

#[cfg(test)]
mod tests;
