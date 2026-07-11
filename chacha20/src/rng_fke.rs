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
//! These generators are fully deterministic, so [`serialize_state`] snapshots the
//! current state for exact resume and [`skip`] advances the stream forward. What is
//! *not* possible is recovering the original seed (erased on the first refill) or
//! seeking *backward* to an earlier position (the keys that produced it are gone).
//!
//! [`serialize_state`]: ChaCha20RngFke::serialize_state
//! [`skip`]: ChaCha20RngFke::skip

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

/// Number of output words buffered per refill (after the reserved key words).
const OUTPUT_WORDS: usize = BUFFER_SIZE - KEY_WORDS;

/// Serialized state of a fast-key-erasure RNG.
///
/// Layout (all little-endian): `current_key (32 bytes) ‖ cursor (1 byte) ‖ buffered
/// output (`OUTPUT_WORDS` × 4 = 224 bytes)`. It holds the current, already-ratcheted
/// key and the not-yet-emitted buffered output — never the original seed nor any
/// already-returned output. The format is identical across round variants and carries
/// no variant tag, so it is the caller's responsibility to deserialize into the same
/// `ChaCha{8,12,20}RngFke` type it was produced by.
pub type SerializedFkeState = [u8; 32 + 1 + OUTPUT_WORDS * 4];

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

            /// Advance the output stream forward by `words` 32-bit words, discarding
            /// (and erasing) them.
            ///
            /// Seeking is **forward-only**: the key ratchet is one-directional, so there
            /// is no way to seek backward. The cost is inherently proportional to
            /// `words / 56` refills (each refill is 4 ChaCha blocks) — every 56-word
            /// epoch must be ratcheted through in sequence — so skipping far ahead is
            /// not a cheap jump.
            #[allow(
                clippy::cast_possible_truncation,
                reason = "`take` is bounded by `BUFFER_SIZE - pos`, so it fits in usize"
            )]
            pub fn skip(&mut self, words: u64) {
                let mut remaining = words;
                while remaining > 0 {
                    if self.pos >= BUFFER_SIZE {
                        self.refill();
                    }
                    let avail = (BUFFER_SIZE - self.pos) as u64;
                    let take = core::cmp::min(remaining, avail) as usize;
                    for slot in &mut self.buffer[self.pos..self.pos + take] {
                        erase_word(slot);
                    }
                    self.pos += take;
                    remaining -= take as u64;
                }
            }

            /// Serialize the current RNG state for exact resumption via
            /// [`deserialize_state`](Self::deserialize_state).
            ///
            /// The blob captures the current (already-ratcheted) key and the
            /// not-yet-emitted buffered output. It does **not** contain the original
            /// seed or any already-returned output.
            ///
            /// # Warning
            /// The serialized state is secret key material. Leaking it lets an attacker
            /// compute all *future* output of this RNG — forward secrecy holds only up to
            /// the moment of serialization — although already-consumed output stays
            /// protected.
            #[must_use]
            #[allow(
                clippy::cast_possible_truncation,
                reason = "`pos` is in `KEY_WORDS..=BUFFER_SIZE`, which fits in u8"
            )]
            pub fn serialize_state(&self) -> SerializedFkeState {
                let mut out = [0u8; 32 + 1 + OUTPUT_WORDS * 4];
                for (word, chunk) in
                    self.core.state[4..12].iter().zip(out[..32].chunks_exact_mut(4))
                {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
                out[32] = self.pos as u8;
                for (word, chunk) in
                    self.buffer[KEY_WORDS..].iter().zip(out[33..].chunks_exact_mut(4))
                {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
                out
            }

            /// Reconstruct an RNG from state produced by
            /// [`serialize_state`](Self::serialize_state).
            ///
            /// Subsequent output matches the serialized RNG exactly. The blob is
            /// assumed to be authentic; deserializing a malformed blob is always
            /// memory-safe and never panics, but the resulting output is otherwise
            /// unspecified (the blob is secret key material — protect its integrity).
            #[must_use]
            pub fn deserialize_state(state: &SerializedFkeState) -> Self {
                let mut key = [0u8; 32];
                key.copy_from_slice(&state[..32]);
                // Clamp the cursor into its valid range. A corrupted `pos` byte must
                // never let the RNG emit predictable output: `pos < KEY_WORDS` would
                // otherwise serve the zeroed key region, and `pos > BUFFER_SIZE` would
                // read out of the served range. Clamping resumes from the block start
                // or forces an immediate refill instead.
                let pos = usize::from(state[32]).clamp(KEY_WORDS, BUFFER_SIZE);

                let core = ChaChaCore::new_internal(&key, &[0u8; 8]);
                #[cfg(feature = "zeroize")]
                key.zeroize();
                let mut this = Self {
                    core,
                    buffer: [0u32; BUFFER_SIZE],
                    pos,
                };
                for (word, chunk) in
                    this.buffer[KEY_WORDS..].iter_mut().zip(state[33..].chunks_exact(4))
                {
                    *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                this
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

    /// Serialize/deserialize must resume the exact same output at any cursor position.
    #[test]
    fn serialize_roundtrip_resumes_exactly() {
        // `advance` = words consumed before the snapshot; exercise just-refilled (0),
        // mid-block (30), across a full epoch (56 -> just exhausted), and past it (100).
        for advance in [0usize, 30, 56, 100] {
            let mut rng = ChaCha20RngFke::from_seed([5u8; 32]);
            for _ in 0..advance {
                let _ = rng.next_u32();
            }
            let state = rng.serialize_state();
            let mut restored = ChaCha20RngFke::deserialize_state(&state);

            for i in 0..200 {
                assert_eq!(
                    rng.next_u32(),
                    restored.next_u32(),
                    "mismatch at word {i} after advancing {advance}"
                );
            }
        }
    }

    /// A snapshot's buffered-output region must not contain already-returned output;
    /// consumed slots are erased, so their serialized bytes are zero.
    #[test]
    fn serialized_state_hides_consumed_output() {
        let mut rng = ChaCha20RngFke::from_seed([11u8; 32]);
        for _ in 0..20 {
            let _ = rng.next_u32();
        }
        let state = rng.serialize_state();
        // pos is KEY_WORDS + 20; consumed output words occupy the first 20 buffered
        // slots, i.e. bytes 33..33 + 20*4 of the blob, and must be zero.
        let consumed = &state[33..33 + 20 * 4];
        assert!(consumed.iter().all(|&b| b == 0), "consumed output leaked into the blob");
    }

    /// `skip(k)` must land on the same stream position as drawing and discarding `k`
    /// words, including across refill boundaries.
    #[test]
    fn skip_matches_manual_draw() {
        for k in [0u64, 5, 56, 57, 130] {
            let mut skipped = ChaCha20RngFke::from_seed([13u8; 32]);
            let mut drawn = ChaCha20RngFke::from_seed([13u8; 32]);
            skipped.skip(k);
            for _ in 0..k {
                let _ = drawn.next_u32();
            }
            for _ in 0..64 {
                assert_eq!(skipped.next_u32(), drawn.next_u32(), "diverged after skip({k})");
            }
        }
    }

    /// Serialization after a skip still round-trips.
    #[test]
    fn serialize_roundtrip_after_skip() {
        let mut rng = ChaCha20RngFke::from_seed([17u8; 32]);
        rng.skip(123);
        let state = rng.serialize_state();
        let mut restored = ChaCha20RngFke::deserialize_state(&state);
        for _ in 0..100 {
            assert_eq!(rng.next_u32(), restored.next_u32());
        }
    }

    /// Pin the construction against the independently-tested (RFC known-answer,
    /// cross-backend) `ChaCha20Rng` keystream. The first fast-key-erasure epoch must
    /// equal keystream words `KEY_WORDS..BUFFER_SIZE` under the seed, and the second
    /// epoch must equal the same range under a key taken from the first block's words
    /// `0..KEY_WORDS`. This would catch a ratchet-ordering, counter-reset, or
    /// word-index regression that instance-vs-instance tests cannot.
    #[test]
    fn matches_chacha20rng_reference() {
        use crate::ChaCha20Rng;

        let seed = [0x24u8; 32];

        // Block-set produced from the seed at counter 0 / nonce 0 — the same core the
        // FKE RNG uses. `ChaCha20Rng::next_u32` yields the keystream words in order.
        let mut reference = ChaCha20Rng::from_seed(seed);
        let mut ks0 = [0u32; BUFFER_SIZE];
        for w in &mut ks0 {
            *w = reference.next_u32();
        }

        let mut fke = ChaCha20RngFke::from_seed(seed);
        for &expected in &ks0[KEY_WORDS..] {
            assert_eq!(fke.next_u32(), expected, "first epoch must be keystream[8..64]");
        }

        // Second epoch: key = first block's words 0..KEY_WORDS, little-endian.
        let mut key = [0u8; 32];
        for (chunk, word) in key.chunks_exact_mut(4).zip(&ks0[..KEY_WORDS]) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        let mut reference2 = ChaCha20Rng::from_seed(key);
        let mut ks1 = [0u32; BUFFER_SIZE];
        for w in &mut ks1 {
            *w = reference2.next_u32();
        }
        for &expected in &ks1[KEY_WORDS..] {
            assert_eq!(fke.next_u32(), expected, "second epoch must re-key from words[0..8]");
        }
    }

    /// The reduced-round variants must be deterministic and round-trip through
    /// serialize/skip too, not just `ChaCha20RngFke`.
    #[test]
    fn reduced_round_variants_roundtrip() {
        macro_rules! check {
            ($T:ident) => {{
                let mut a = $T::from_seed([21u8; 32]);
                let mut b = $T::from_seed([21u8; 32]);
                for _ in 0..200 {
                    assert_eq!(a.next_u32(), b.next_u32());
                }
                a.skip(77);
                let state = a.serialize_state();
                let mut c = $T::deserialize_state(&state);
                for _ in 0..100 {
                    assert_eq!(a.next_u32(), c.next_u32());
                }
            }};
        }
        check!(ChaCha8RngFke);
        check!(ChaCha12RngFke);
    }

    /// `fill_bytes` with a non-multiple-of-4 length consumes and erases a whole final
    /// word, discarding its tail bytes (word-granular erasure).
    #[test]
    fn fill_bytes_partial_word_discards_word_tail() {
        let mut a = ChaCha20RngFke::from_seed([31u8; 32]);
        let mut b = ChaCha20RngFke::from_seed([31u8; 32]);

        let mut three = [0u8; 3];
        a.fill_bytes(&mut three);
        // `b` draws the same first word; its low 3 bytes must match.
        let w = b.next_u32().to_le_bytes();
        assert_eq!(three, w[..3]);
        // The 4th byte was discarded, so both are now aligned on the next word.
        assert_eq!(a.next_u32(), b.next_u32());
    }

    /// A corrupted cursor byte must stay memory-safe (no panic/OOB) for every one of
    /// the 256 possible values, and — for a fresh snapshot — the clamp must keep the
    /// RNG off the zeroed key region so it resumes with real keystream.
    #[test]
    fn deserialize_out_of_range_cursor_is_safe() {
        // Fresh snapshot: nothing consumed, so buffer[KEY_WORDS..] is all live keystream.
        let rng = ChaCha20RngFke::from_seed([44u8; 32]);
        let mut state = rng.serialize_state();

        // Every cursor byte value must be safe to deserialize and draw from.
        for bogus in 0u8..=u8::MAX {
            state[32] = bogus;
            let mut restored = ChaCha20RngFke::deserialize_state(&state);
            for _ in 0..80 {
                let _ = restored.next_u32();
            }
        }

        // For the reviewer's demonstrated case (cursor forced to 0 on a fresh
        // snapshot), the clamp resumes on live keystream rather than the zeroed key
        // region, so the first words are not all zero.
        state[32] = 0;
        let mut restored = ChaCha20RngFke::deserialize_state(&state);
        let words: [u32; KEY_WORDS] = core::array::from_fn(|_| restored.next_u32());
        assert!(words.iter().any(|&w| w != 0), "clamp should skip the zeroed key region");
    }
}
