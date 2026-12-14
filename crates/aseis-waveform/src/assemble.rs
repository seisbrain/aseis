//! Materializes trimmed data of any numpy dtype as bytes.

use crate::trim::Piece;

/// Writes the samples of `pieces` into `out` (``itemsize`` bytes each):
/// input runs are copied from `src`, gaps repeat the `gap` pattern. When
/// `out_mask` is given it receives the input mask (``src_mask``, false
/// where absent) and `gap_masked` for gap samples.
///
/// # Panics
/// If `out` or `out_mask` is not as long as the pieces, a piece is out of
/// `src`, or `gap` is not one item (internal invariants of the callers).
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    src: &[u8],
    src_mask: Option<&[bool]>,
    itemsize: usize,
    pieces: &[Piece],
    gap: &[u8],
    gap_masked: bool,
    out: &mut [u8],
    mut out_mask: Option<&mut [bool]>,
) {
    assert_eq!(gap.len(), itemsize, "gap pattern is one item");
    let mut pos = 0;
    for p in pieces {
        match p {
            Piece::Src(r) => {
                let n = r.len();
                out[pos * itemsize..(pos + n) * itemsize]
                    .copy_from_slice(&src[r.start * itemsize..r.end * itemsize]);
                if let Some(m) = out_mask.as_deref_mut() {
                    match src_mask {
                        Some(sm) => m[pos..pos + n].copy_from_slice(&sm[r.clone()]),
                        None => m[pos..pos + n].fill(false),
                    }
                }
                pos += n;
            }
            Piece::Gap(n) => {
                for item in out[pos * itemsize..(pos + n) * itemsize].chunks_exact_mut(itemsize) {
                    item.copy_from_slice(gap);
                }
                if let Some(m) = out_mask.as_deref_mut() {
                    m[pos..pos + n].fill(gap_masked);
                }
                pos += n;
            }
        }
    }
    assert_eq!(
        pos * itemsize,
        out.len(),
        "output length matches the pieces"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_and_masks() {
        let src = [1u8, 2, 3, 4];
        let mut out = [0u8; 6];
        let mut mask = [true; 3];
        let pieces = [Piece::Gap(1), Piece::Src(1..2), Piece::Gap(1)];
        assemble(
            &src,
            None,
            2,
            &pieces,
            &[9, 9],
            true,
            &mut out,
            Some(&mut mask),
        );
        assert_eq!(out, [9, 9, 3, 4, 9, 9]);
        assert_eq!(mask, [true, false, true]);
        let mut out = [0u8; 2];
        let mut mask = [false; 2];
        assemble(
            &src,
            Some(&[false, true, false, false]),
            1,
            &[Piece::Src(1..3)],
            &[0],
            true,
            &mut out,
            Some(&mut mask),
        );
        assert_eq!((out, mask), ([2, 3], [true, false]));
        let mut out = [0u8; 1];
        assemble(
            &src,
            None,
            1,
            &[Piece::Src(0..1)],
            &[0],
            true,
            &mut out,
            None,
        );
        assert_eq!(out, [1]);
    }
}
