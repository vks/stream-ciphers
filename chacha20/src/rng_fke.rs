//! Fast-key-erasure ChaCha CSPRNGs providing forward secrecy.
//!
//! Unlike the seekable [`ChaCha20Rng`][crate::ChaCha20Rng] family, the RNGs in
//! this module implement D. J. Bernstein's *fast-key-erasure* construction
//! (<https://blog.cr.yp.to/20170723-random.html>): on every refill the generator
//! reserves the first 32 bytes of its own fresh keystream to become its new key,
//! destroying the previous key, and hands out the remaining bytes as random
//! output. Because the old key is overwritten on each refill, an attacker who
//! compromises the RNG state at some point in time cannot reconstruct any output
//! produced before that point.
//!
//! # Security scope
//!
//! This provides *backtracking resistance* (a.k.a. forward secrecy) only. It does
//! **not** provide *prediction resistance*: no fresh entropy is mixed in on
//! refill, so an attacker who learns the current state can compute all future
//! output. Reseed from a fresh entropy source if prediction resistance is needed.
//!
//! These generators are deliberately *not* seekable and expose no seed/state
//! serialization, since those operations are fundamentally incompatible with
//! erasing the key on every refill.

use core::fmt;

use rand_core::{Infallible, SeedableRng, TryCryptoRng, TryRng, block::Generator};

#[cfg(feature = "zeroize")]
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{
    ChaChaCore, R8, R12, R20,
    rng::{BUFFER_SIZE, Seed},
    variants::Legacy,
};

/// Number of leading buffer words reserved on each refill to form the next key
/// (256-bit key = 8 × 32-bit words). These words are never handed to the caller.
const KEY_WORDS: usize = 8;

/// Overwrite a buffer word with zero using a volatile write.
///
/// A plain `*slot = 0` assignment is a dead store here — the buffer is fully
/// overwritten on the next refill and never read in between — so the optimizer
/// would be free to elide it, defeating the erasure. A volatile write cannot be
/// elided, which is what the forward-secrecy guarantee requires. This is done
/// unconditionally (not behind the `zeroize` feature) because it is load-bearing
/// for the security property, not mere drop-time hygiene.
#[inline(always)]
fn erase_word(slot: &mut u32) {
    // SAFETY: `slot` is a valid, aligned, writable reference to a single `u32`.
    unsafe { core::ptr::write_volatile(slot, 0) }
}

macro_rules! impl_chacha_rng_fke {
    ($Rng:ident, $rounds:ident, $doc_rounds:literal) => {
        #[doc = concat!(
            "A fast-key-erasure CSPRNG based on the ChaCha stream cipher with ",
            $doc_rounds,
            " rounds.\n\nProvides forward secrecy (backtracking resistance): the key is \
             erased and replaced from fresh keystream on every refill, so past output \
             cannot be reconstructed from a later compromise of the state. See the \
             [module docs][crate::rng_fke] for the security scope and caveats."
        )]
        pub struct $Rng {
            /// ChaCha core; the current key lives in `state[4..12]`, the counter in
            /// `state[12..14]`, and the nonce (fixed to zero) in `state[14..16]`.
            core: ChaChaCore<$rounds, Legacy>,
            /// Buffered keystream words. After a refill, words `0..KEY_WORDS` hold the
            /// (already consumed) next key and output is served from `KEY_WORDS`.
            buffer: [u32; BUFFER_SIZE],
            /// Cursor into `buffer`; `BUFFER_SIZE` means "exhausted, refill required".
            pos: usize,
        }

        impl $Rng {
            /// Generate a fresh block of keystream and ratchet the key forward.
            fn refill(&mut self) {
                // Reset the counter; the nonce stays zero. Nonce reuse is safe because
                // the key is fresh on every refill (fast key erasure).
                self.core.state[12] = 0;
                self.core.state[13] = 0;

                // Fill the buffer with keystream produced under the *current* key,
                // reusing the SIMD-accelerated block generator.
                self.core.generate(&mut self.buffer);

                // Ratchet: the first 32 bytes become the new key, destroying the old
                // one. `copy_from_slice` into the live state is a genuine (non-elidable)
                // overwrite, since the next `generate` reads it back.
                self.core.state[4..12].copy_from_slice(&self.buffer[..KEY_WORDS]);

                // Scrub the reserved key words from the buffer so the new key is never
                // handed out (defense in depth; it already lives in `state`).
                for slot in &mut self.buffer[..KEY_WORDS] {
                    erase_word(slot);
                }

                self.pos = KEY_WORDS;
            }

            /// Take the next output word, erasing it from the buffer as it leaves.
            #[inline]
            fn take_u32(&mut self) -> u32 {
                if self.pos >= BUFFER_SIZE {
                    self.refill();
                }
                let word = self.buffer[self.pos];
                // Erase the returned word so a later state compromise cannot recover
                // already-emitted output from the buffer.
                erase_word(&mut self.buffer[self.pos]);
                self.pos += 1;
                word
            }

            /// Take the next `u64` as two `u32` words, low word first.
            #[inline]
            fn take_u64(&mut self) -> u64 {
                let lo = self.take_u32();
                let hi = self.take_u32();
                (u64::from(hi) << 32) | u64::from(lo)
            }

            /// Fill `dest`, consuming and erasing whole buffer words. Any unused bytes
            /// of a partially consumed final word are discarded (and erased), keeping
            /// erasure word-granular.
            fn take_bytes(&mut self, dest: &mut [u8]) {
                let mut read = 0;
                while read < dest.len() {
                    if self.pos >= BUFFER_SIZE {
                        self.refill();
                    }
                    let bytes = self.buffer[self.pos].to_le_bytes();
                    let n = core::cmp::min(4, dest.len() - read);
                    dest[read..read + n].copy_from_slice(&bytes[..n]);
                    erase_word(&mut self.buffer[self.pos]);
                    self.pos += 1;
                    read += n;
                }
            }
        }

        impl SeedableRng for $Rng {
            type Seed = Seed;

            #[inline]
            fn from_seed(seed: Self::Seed) -> Self {
                let core = ChaChaCore::new_internal(&seed, &[0u8; 8]);
                let mut this = Self {
                    core,
                    buffer: [0u32; BUFFER_SIZE],
                    pos: BUFFER_SIZE,
                };
                // Ratchet immediately so the caller's seed is replaced in `state` and
                // never lingers as the live key.
                this.refill();
                this
            }
        }

        impl TryRng for $Rng {
            type Error = Infallible;

            #[inline]
            fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
                Ok(self.take_u32())
            }
            #[inline]
            fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
                Ok(self.take_u64())
            }
            #[inline]
            fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
                self.take_bytes(dest);
                Ok(())
            }
        }

        impl TryCryptoRng for $Rng {}

        #[cfg(feature = "zeroize")]
        impl Drop for $Rng {
            fn drop(&mut self) {
                // Wipe any still-buffered (unconsumed) output on drop. Consumed words
                // are already erased by `erase_word`; the core's own `Drop` wipes the
                // key state.
                self.buffer.zeroize();
            }
        }

        #[cfg(feature = "zeroize")]
        impl ZeroizeOnDrop for $Rng {}

        // Custom `Debug` that does not expose the internal state.
        impl fmt::Debug for $Rng {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($Rng), " {{ ... }}"))
            }
        }
    };
}

impl_chacha_rng_fke!(ChaCha8RngFke, R8, "8");
impl_chacha_rng_fke!(ChaCha12RngFke, R12, "12");
impl_chacha_rng_fke!(ChaCha20RngFke, R20, "20");

#[cfg(test)]
mod tests {
    use super::*;
    use rand_core::Rng;

    #[test]
    fn deterministic_from_seed() {
        let seed = [7u8; 32];
        let mut a = ChaCha20RngFke::from_seed(seed);
        let mut b = ChaCha20RngFke::from_seed(seed);
        // Span several refills (each refill yields 56 words = 224 bytes of output).
        for _ in 0..1000 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn different_seeds_differ() {
        let mut a = ChaCha20RngFke::from_seed([1u8; 32]);
        let mut b = ChaCha20RngFke::from_seed([2u8; 32]);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn fill_bytes_matches_word_stream() {
        // `fill_bytes` on a word-multiple length must equal the concatenated LE words.
        let seed = [42u8; 32];
        let mut a = ChaCha20RngFke::from_seed(seed);
        let mut b = ChaCha20RngFke::from_seed(seed);

        let mut buf = [0u8; 400]; // 100 words, spans multiple refills
        a.fill_bytes(&mut buf);
        for chunk in buf.chunks_exact(4) {
            assert_eq!(chunk, b.next_u32().to_le_bytes());
        }
    }

    #[test]
    fn refill_ratchets_the_key() {
        let mut rng = ChaCha20RngFke::from_seed([0u8; 32]);
        let mut key_before = [0u32; KEY_WORDS];
        key_before.copy_from_slice(&rng.core.state[4..12]);
        // Drain the current buffer (56 output words) to force a refill.
        for _ in 0..BUFFER_SIZE {
            let _ = rng.next_u32();
        }
        let mut key_after = [0u32; KEY_WORDS];
        key_after.copy_from_slice(&rng.core.state[4..12]);
        assert_ne!(key_before, key_after, "key must change on refill");
    }

    #[test]
    fn output_never_reveals_next_key() {
        // The reserved first 8 words of each block become the next key and must not
        // appear as returned output: the first returned word must be buffer word 8,
        // i.e. output starts after the key region.
        let rng = ChaCha20RngFke::from_seed([3u8; 32]);
        assert_eq!(rng.pos, KEY_WORDS, "output starts after the reserved key words");
    }

    #[test]
    fn consumed_words_are_erased() {
        // After taking a word, its buffer slot must be zeroed (forward secrecy of
        // already-returned output).
        let mut rng = ChaCha20RngFke::from_seed([9u8; 32]);
        let slot = rng.pos;
        let _ = rng.next_u32();
        assert_eq!(rng.buffer[slot], 0, "returned word must be erased from the buffer");
    }
}
