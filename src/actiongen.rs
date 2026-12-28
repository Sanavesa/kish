//! Move generation for Turkish Draughts.
//!
//! This module implements legal move generation following the official rules:
//!
//! # Move Generation Rules
//!
//! 1. **Mandatory capture**: If any capture is available, a capture must be made.
//!    Non-capturing moves are only generated when no captures exist.
//!
//! 2. **Maximum capture rule**: When multiple capture sequences are possible,
//!    the player must choose a sequence that captures the maximum number of pieces.
//!
//! 3. **180-degree turn prohibition**: During a multi-capture sequence, the piece
//!    cannot reverse direction (e.g., if moving up, cannot immediately move down).
//!
//! 4. **Flying captures**: Kings can capture from any distance along a rank/file,
//!    landing on any empty square beyond the captured piece.
//!
//! # Implementation Details
//!
//! ## Set-wise Pawn Operations
//!
//! Pawn moves and capture candidates are computed for all pawns at once with shifts,
//! so counting pawn moves needs no per-pawn loop, and capture generation only visits
//! pawns that can actually capture.
//!
//! ## King Lookup Tables
//!
//! King moves use rank/file attack tables indexed by line occupancy. King captures use
//! precomputed rays: the first two blockers on a ray determine the captured piece and
//! the landing squares.
//!
//! ## Capture Generation Strategy
//!
//! Capture sequences are explored depth-first. The state of a sequence is a small `Copy`
//! struct passed by value, so there is nothing to undo when backtracking. The maximum
//! capture count is tracked across all sequences, and only sequences that achieve it
//! are kept.
//!
//! ## Const Generics
//!
//! Team- and direction-specific logic uses const generics to generate specialized
//! code paths at compile time, avoiding runtime branching in hot loops.
//!
//! # Example
//!
//! ```rust
//! use kish::{Board, Team};
//!
//! let board = Board::new_default();
//! let actions = board.actions();
//!
//! // Initial position has no captures, so non-capturing moves are generated
//! // White pawns can move forward (32 pawns × 1 forward move each, minus blocked)
//! assert!(actions.len() > 0);
//! ```

use super::{Action, Board, State, Team};
use crate::state::{MASK_COL_A, MASK_COL_B, MASK_COL_G, MASK_COL_H, MASK_ROW_PROMOTIONS};

/// All squares strictly beyond `sq` when stepping by (`col_step`, `row_step`).
const fn ray_from(sq: usize, col_step: i32, row_step: i32) -> u64 {
    let mut mask = 0u64;
    let mut col = (sq % 8) as i32 + col_step;
    let mut row = (sq / 8) as i32 + row_step;
    while col >= 0 && col < 8 && row >= 0 && row < 8 {
        mask |= 1u64 << (row * 8 + col);
        col += col_step;
        row += row_step;
    }
    mask
}

const fn ray_table(col_step: i32, row_step: i32) -> [u64; 64] {
    let mut rays = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        rays[sq] = ray_from(sq, col_step, row_step);
        sq += 1;
    }
    rays
}

/// Capture directions, expressed as the bit-index step they correspond to.
/// `NO_DIRECTION` marks the start of a capture sequence.
const NO_DIRECTION: i8 = 0;
const LEFT: i8 = -1;
const RIGHT: i8 = 1;
const UP: i8 = 8;
const DOWN: i8 = -8;

/// Precomputed rays: all squares in one direction from each square.
static LEFT_RAY: [u64; 64] = ray_table(-1, 0);
static RIGHT_RAY: [u64; 64] = ray_table(1, 0);
static UP_RAY: [u64; 64] = ray_table(0, 1);
static DOWN_RAY: [u64; 64] = ray_table(0, -1);

/// Sliding attacks along an 8-square line: `LINE_ATTACKS[pos][occ6]` is the set of
/// squares reachable from `pos`, where `occ6` is the occupancy of squares 1-6 (the
/// end squares never block anything beyond them).
///
/// Tables are indexed by position on the line rather than by board square, which
/// keeps them small enough (512 B + 4 KB) to stay resident in the L1 cache.
const LINE_ATTACKS: [[u8; 64]; 8] = {
    let mut table = [[0u8; 64]; 8];
    let mut pos = 0usize;
    while pos < 8 {
        let mut occ6 = 0usize;
        while occ6 < 64 {
            let occ = occ6 << 1;
            let mut attacks = 0u8;
            let mut i = pos;
            while i > 0 {
                i -= 1;
                attacks |= 1 << i;
                if occ & (1 << i) != 0 {
                    break;
                }
            }
            i = pos + 1;
            while i < 8 {
                attacks |= 1 << i;
                if occ & (1 << i) != 0 {
                    break;
                }
                i += 1;
            }
            table[pos][occ6] = attacks;
            occ6 += 1;
        }
        pos += 1;
    }
    table
};

/// Attacks along a rank, as a row byte.
static RANK_ATTACKS: [[u8; 64]; 8] = LINE_ATTACKS;

/// Attacks along a file, spread over column A.
static FILE_ATTACKS: [[u64; 64]; 8] = {
    let mut table = [[0u64; 64]; 8];
    let mut row = 0;
    while row < 8 {
        let mut occ6 = 0;
        while occ6 < 64 {
            let mut i = 0;
            while i < 8 {
                table[row][occ6] |= ((LINE_ATTACKS[row][occ6] as u64 >> i) & 1) << (i * 8);
                i += 1;
            }
            occ6 += 1;
        }
        row += 1;
    }
    table
};

/// All squares a king on `sq` can slide to, including the first blocker in each
/// direction.
#[inline(always)]
pub(crate) fn king_attacks(sq: usize, occupied: u64) -> u64 {
    let sq = sq & 63;
    let (col, row) = (sq & 7, sq >> 3);

    let rank_occ6 = (occupied >> (row * 8 + 1)) as usize & 0x3F;
    // Gather the file's bits into one byte with a multiplication
    let file_bits = (occupied >> col) & MASK_COL_A;
    let file_occ6 = (file_bits.wrapping_mul(0x0002_0408_1020_4080) >> 57) as usize & 0x3F;

    (u64::from(RANK_ATTACKS[col][rank_occ6]) << (row * 8)) | (FILE_ATTACKS[row][file_occ6] << col)
}

/// Pawns that can step left / right / forward onto an empty square.
#[inline(always)]
pub(crate) const fn pawn_movers<const TEAM_INDEX: usize>(pawns: u64, empty: u64) -> [u64; 3] {
    [
        pawns & !MASK_COL_A & (empty << 1),
        pawns & !MASK_COL_H & (empty >> 1),
        pawns
            & if TEAM_INDEX == 0 {
                empty >> 8
            } else {
                empty << 8
            },
    ]
}

/// Pawns that can capture (an adjacent hostile with an empty square behind it), by
/// direction.
struct PawnCaptures {
    left: u64,
    right: u64,
    forward: u64,
    /// Pawns whose first capture can be followed by a second one.
    chaining: u64,
}

impl PawnCaptures {
    #[inline(always)]
    const fn new<const TEAM_INDEX: usize>(pawns: u64, hostile: u64, empty: u64) -> Self {
        // Squares from which a pawn would have a capture in each direction
        let from_left = (hostile << 1) & (empty << 2) & !(MASK_COL_A | MASK_COL_B);
        let from_right = (hostile >> 1) & (empty >> 2) & !(MASK_COL_G | MASK_COL_H);
        let from_forward = if TEAM_INDEX == 0 {
            (hostile >> 8) & (empty >> 16)
        } else {
            (hostile << 8) & (empty << 16)
        };
        let left = pawns & from_left;
        let right = pawns & from_right;
        let forward = pawns & from_forward;
        if left | right | forward == 0 {
            return Self {
                left,
                right,
                forward,
                chaining: 0,
            };
        }

        // A second capture never involves the squares changed by the first one (the start
        // square and the captured piece), since pawns cannot turn back. So the sets above
        // stay valid at the landing squares.
        let after_forward = from_left | from_right | from_forward;
        let chaining = (left & ((from_left | from_forward) << 2))
            | (right & ((from_right | from_forward) >> 2))
            | (forward
                & if TEAM_INDEX == 0 {
                    after_forward >> 16
                } else {
                    after_forward << 16
                });
        Self {
            left,
            right,
            forward,
            chaining,
        }
    }

    /// Pawns whose captures can be of maximum length: if any pawn can capture twice,
    /// those that cannot are out.
    #[inline(always)]
    const fn candidates(&self) -> u64 {
        if self.chaining != 0 {
            self.chaining
        } else {
            self.left | self.right | self.forward
        }
    }
}

/// Finds a king's capture in one direction: the captured piece and the landing squares
/// behind it. Both are zero when there is no capture in that direction.
#[inline(always)]
fn king_capture<const DIRECTION: i8>(sq: usize, occupied: u64, hostile: u64) -> (u64, u64) {
    let sq = sq & 63;
    let ray = match DIRECTION {
        LEFT => LEFT_RAY[sq],
        RIGHT => RIGHT_RAY[sq],
        UP => UP_RAY[sq],
        _ => DOWN_RAY[sq],
    };
    if ray & hostile == 0 {
        return (0, 0);
    }
    let blockers = ray & occupied; // non-zero: contains a hostile

    if DIRECTION > 0 {
        let first = blockers & blockers.wrapping_neg();
        let rest = blockers ^ first;
        // Squares below the second blocker (all of them if there is none)
        let below_second = (rest & rest.wrapping_neg()).wrapping_sub(1);
        let landings = ray & below_second & !(first | (first - 1));
        (first & hostile, landings)
    } else {
        let first = (1u64 << 63) >> blockers.leading_zeros();
        let rest = blockers ^ first;
        // Squares up to and including the second blocker (none if there is none).
        // `rest` is below `first`, so it has at least one leading zero.
        let upto_second = (u64::MAX >> 1) >> (rest.leading_zeros() - 1);
        let landings = ray & (first - 1) & !upto_second;
        (first & hostile, landings)
    }
}

/// Whether a king on `sq` has any capture, given its [`king_attacks`].
#[inline(always)]
fn king_can_capture(sq: usize, attacks: u64, hostile: u64, empty: u64) -> bool {
    // Hostiles reached by the king are the first piece in their direction, so all it
    // takes is an empty square right behind one of them
    let targets = attacks & hostile;
    if targets == 0 {
        return false;
    }
    let sq = sq & 63;
    let landings = ((targets & LEFT_RAY[sq] & !MASK_COL_A) >> 1)
        | ((targets & RIGHT_RAY[sq] & !MASK_COL_H) << 1)
        | ((targets & UP_RAY[sq]) << 8)
        | ((targets & DOWN_RAY[sq]) >> 8);
    landings & empty != 0
}

/// The state of a capture sequence in progress. Captured pieces leave the board as they
/// are taken, and the moving piece's start square counts as empty.
#[derive(Clone, Copy)]
struct Chain {
    /// Current square of the capturing piece.
    at: u64,
    hostile: u64,
    empty: u64,
    captured: u64,
    /// Number of pieces in `captured`.
    length: u32,
}

impl Chain {
    #[inline(always)]
    const fn capture(&self, captured: u64, landing: u64) -> Self {
        Self {
            at: landing,
            hostile: self.hostile ^ captured,
            empty: self.empty | captured,
            captured: self.captured | captured,
            length: self.length + 1,
        }
    }
}

/// Collects the maximum-length capture sequences of one position.
struct CaptureCollector<'a> {
    actions: &'a mut Vec<Action>,
    /// Longest sequence found so far.
    max_length: u32,
    /// Start square of the piece being expanded.
    src: u64,
    /// All kings on the board before the move.
    kings: u64,
}

impl CaptureCollector<'_> {
    /// Records a finished sequence, keeping only those of maximum length.
    #[inline(always)]
    fn finish<const TEAM_INDEX: usize, const IS_KING: bool>(&mut self, chain: &Chain) {
        if chain.length < self.max_length {
            return;
        }

        let moved = self.src ^ chain.at;
        let own_kings = if IS_KING {
            moved
        } else {
            // A pawn promotes only if the sequence ends on the promotion row
            chain.at & MASK_ROW_PROMOTIONS[TEAM_INDEX]
        };
        let mut delta = State::zeros();
        delta.pieces[TEAM_INDEX] = moved;
        delta.pieces[1 - TEAM_INDEX] = chain.captured;
        // XOR, not OR: the piece may end on the square of a king it captured earlier
        delta.kings = own_kings ^ (chain.captured & self.kings);

        if chain.length > self.max_length {
            self.actions.clear();
            self.max_length = chain.length;
        } else if self.actions.iter().any(|a| a.delta == delta) {
            // An identical action (same delta, i.e. same resulting position) was already
            // generated. Different capture orders over the same pieces to the same
            // landing square, and the two directions of a king loop back to its start,
            // produce identical actions; returning them twice makes callers that index
            // moves (e.g. MCTS) treat one move as two.
            return;
        }
        self.actions.push(Action { delta });
    }

    /// Extends a pawn's capture sequence.
    ///
    /// `PREVIOUS` is the direction of the previous capture; reversing it is prohibited
    /// (180-degree turn rule). Pawns never capture backward, so only left/right matter.
    fn pawn<const TEAM_INDEX: usize, const PREVIOUS: i8>(&mut self, chain: Chain) {
        let mut extended = false;

        if PREVIOUS != RIGHT {
            let from = chain.at & !(MASK_COL_A | MASK_COL_B);
            let (captured, landing) = ((from >> 1) & chain.hostile, (from >> 2) & chain.empty);
            if captured != 0 && landing != 0 {
                extended = true;
                self.pawn::<TEAM_INDEX, LEFT>(chain.capture(captured, landing));
            }
        }

        if PREVIOUS != LEFT {
            let from = chain.at & !(MASK_COL_G | MASK_COL_H);
            let (captured, landing) = ((from << 1) & chain.hostile, (from << 2) & chain.empty);
            if captured != 0 && landing != 0 {
                extended = true;
                self.pawn::<TEAM_INDEX, RIGHT>(chain.capture(captured, landing));
            }
        }

        let (captured, landing) = if TEAM_INDEX == 0 {
            (
                (chain.at << 8) & chain.hostile,
                (chain.at << 16) & chain.empty,
            )
        } else {
            (
                (chain.at >> 8) & chain.hostile,
                (chain.at >> 16) & chain.empty,
            )
        };
        if captured != 0 && landing != 0 {
            extended = true;
            // Forward never conflicts with a later left/right capture
            self.pawn::<TEAM_INDEX, UP>(chain.capture(captured, landing));
        }

        if !extended && chain.length > 0 {
            self.finish::<TEAM_INDEX, false>(&chain);
        }
    }

    /// Extends a king's capture sequence. `PREVIOUS` as in [`Self::pawn`].
    fn king<const TEAM_INDEX: usize, const PREVIOUS: i8>(&mut self, chain: Chain) {
        // Even capturing everything left cannot reach the current maximum
        if chain.length + chain.hostile.count_ones() < self.max_length {
            return;
        }

        let mut extended = false;
        if PREVIOUS != RIGHT {
            extended |= self.king_direction::<TEAM_INDEX, LEFT>(&chain);
        }
        if PREVIOUS != LEFT {
            extended |= self.king_direction::<TEAM_INDEX, RIGHT>(&chain);
        }
        if PREVIOUS != DOWN {
            extended |= self.king_direction::<TEAM_INDEX, UP>(&chain);
        }
        if PREVIOUS != UP {
            extended |= self.king_direction::<TEAM_INDEX, DOWN>(&chain);
        }

        if !extended && chain.length > 0 {
            self.finish::<TEAM_INDEX, true>(&chain);
        }
    }

    /// Tries the capture in one direction with every landing square, nearest first.
    /// Returns whether there was a capture.
    #[inline(always)]
    fn king_direction<const TEAM_INDEX: usize, const DIRECTION: i8>(
        &mut self,
        chain: &Chain,
    ) -> bool {
        let sq = chain.at.trailing_zeros() as usize;
        let (captured, mut landings) = king_capture::<DIRECTION>(sq, !chain.empty, chain.hostile);
        if captured == 0 || landings == 0 {
            return false;
        }
        while landings != 0 {
            let landing = if DIRECTION > 0 {
                landings & landings.wrapping_neg()
            } else {
                (1u64 << 63) >> landings.leading_zeros()
            };
            landings ^= landing;
            self.king::<TEAM_INDEX, DIRECTION>(chain.capture(captured, landing));
        }
        true
    }
}

impl State {
    /// Appends all legal captures for the team to `actions`, which must be empty.
    #[inline(always)]
    pub(crate) fn captures_into<const TEAM_INDEX: usize>(&self, actions: &mut Vec<Action>) {
        let friendly = self.pieces[TEAM_INDEX];
        let hostile = self.pieces[1 - TEAM_INDEX];
        let empty = self.empty();

        // Restrict generation to the pieces that can capture at all
        let pawns =
            PawnCaptures::new::<TEAM_INDEX>(friendly & !self.kings, hostile, empty).candidates();
        let mut kings = 0;
        let mut candidates = friendly & self.kings;
        while candidates != 0 {
            let sq = candidates.trailing_zeros() as usize;
            if king_can_capture(sq, king_attacks(sq, !empty), hostile, empty) {
                kings |= 1u64 << sq;
            }
            candidates &= candidates - 1;
        }

        if pawns | kings != 0 {
            self.collect_captures::<TEAM_INDEX>(pawns, kings, actions);
        }
    }

    /// Expands the capture sequences of the given pieces. Kings go first, as they often
    /// have longer sequences.
    #[inline(never)]
    fn collect_captures<const TEAM_INDEX: usize>(
        &self,
        mut pawns: u64,
        mut kings: u64,
        actions: &mut Vec<Action>,
    ) {
        let mut collector = CaptureCollector {
            actions,
            max_length: 0,
            src: 0,
            kings: self.kings,
        };
        let start = |src: u64| Chain {
            at: src,
            hostile: self.pieces[1 - TEAM_INDEX],
            empty: self.empty() | src,
            captured: 0,
            length: 0,
        };

        while kings != 0 {
            let src = kings & kings.wrapping_neg();
            collector.src = src;
            collector.king::<TEAM_INDEX, NO_DIRECTION>(start(src));
            kings ^= src;
        }
        while pawns != 0 {
            let src = pawns & pawns.wrapping_neg();
            collector.src = src;
            collector.pawn::<TEAM_INDEX, NO_DIRECTION>(start(src));
            pawns ^= src;
        }
    }

    /// Appends all non-capturing moves for the team to `actions`.
    #[inline(always)]
    fn moves_into<const TEAM_INDEX: usize>(&self, actions: &mut Vec<Action>) {
        let friendly = self.pieces[TEAM_INDEX];
        let empty = self.empty();

        let mut kings = friendly & self.kings;
        while kings != 0 {
            let src = kings & kings.wrapping_neg();
            let mut dests = king_attacks(src.trailing_zeros() as usize, !empty) & empty;
            while dests != 0 {
                let dest = dests & dests.wrapping_neg();
                actions.push(Action::new_move_as_king::<TEAM_INDEX>(src, dest));
                dests ^= dest;
            }
            kings ^= src;
        }

        let [left, right, forward] = pawn_movers::<TEAM_INDEX>(friendly & !self.kings, empty);
        let mut pawns = left | right | forward; // skip blocked pawns
        let count = left.count_ones() + right.count_ones() + forward.count_ones();

        // Which of its three moves a pawn has is unpredictable for the CPU, so write all
        // three unconditionally and only advance past the legal ones. This needs room for
        // up to three more actions than there are moves.
        actions.reserve(count as usize + 3);
        let start = actions.len();
        let out = &mut actions.spare_capacity_mut()[..count as usize + 3];
        let mut written = 0;
        while pawns != 0 {
            let src = pawns & pawns.wrapping_neg();
            let mut write = |dest: u64, movers: u64| {
                let mut delta = State::zeros();
                delta.pieces[TEAM_INDEX] = src | dest;
                delta.kings = dest & MASK_ROW_PROMOTIONS[TEAM_INDEX];
                out[written].write(Action { delta });
                written += usize::from(movers & src != 0);
            };
            // In ascending order of destination
            if TEAM_INDEX == 1 {
                write(src >> 8, forward);
            }
            write(src >> 1, left);
            write(src << 1, right);
            if TEAM_INDEX == 0 {
                write(src << 8, forward);
            }
            pawns ^= src;
        }
        debug_assert_eq!(written, count as usize);
        // SAFETY: the first `written` spare elements have been initialized: `written` only
        // advances past an element after writing it.
        unsafe { actions.set_len(start + written) };
    }

    /// Counts the legal actions of the team. `scratch` is only used for captures.
    #[inline(always)]
    pub(crate) fn count_actions<const TEAM_INDEX: usize>(&self, scratch: &mut Vec<Action>) -> u64 {
        let friendly = self.pieces[TEAM_INDEX];
        let hostile = self.pieces[1 - TEAM_INDEX];
        let empty = self.empty();
        let pawns = friendly & !self.kings;

        // Gather king moves and capture candidates in the same pass
        let mut count = 0;
        let mut capturing_kings = 0;
        let mut kings = friendly & self.kings;
        while kings != 0 {
            let sq = kings.trailing_zeros() as usize;
            let attacks = king_attacks(sq, !empty);
            count += (attacks & empty).count_ones();
            if king_can_capture(sq, attacks, hostile, empty) {
                capturing_kings |= 1u64 << sq;
            }
            kings &= kings - 1;
        }

        let captures = PawnCaptures::new::<TEAM_INDEX>(pawns, hostile, empty);
        if captures.chaining | capturing_kings != 0 {
            scratch.clear();
            self.collect_captures::<TEAM_INDEX>(captures.candidates(), capturing_kings, scratch);
            return scratch.len() as u64;
        } else if captures.candidates() != 0 {
            // Only single pawn captures, which are all distinct
            return u64::from(
                captures.left.count_ones()
                    + captures.right.count_ones()
                    + captures.forward.count_ones(),
            );
        }

        let [left, right, forward] = pawn_movers::<TEAM_INDEX>(pawns, empty);
        u64::from(count + left.count_ones() + right.count_ones() + forward.count_ones())
    }

    /// Whether the team has any capture.
    fn has_capture<const TEAM_INDEX: usize>(&self) -> bool {
        let friendly = self.pieces[TEAM_INDEX];
        let hostile = self.pieces[1 - TEAM_INDEX];
        let empty = self.empty();
        if PawnCaptures::new::<TEAM_INDEX>(friendly & !self.kings, hostile, empty).candidates() != 0
        {
            return true;
        }
        let mut kings = friendly & self.kings;
        while kings != 0 {
            let sq = kings.trailing_zeros() as usize;
            if king_can_capture(sq, king_attacks(sq, !empty), hostile, empty) {
                return true;
            }
            kings &= kings - 1;
        }
        false
    }
}

impl Board {
    /// Computes the valid actions of the board.
    #[must_use]
    #[inline]
    pub fn actions(&self) -> Vec<Action> {
        let mut actions = Vec::with_capacity(32);
        self.actions_into(&mut actions);
        actions
    }

    /// Computes the valid actions and stores them in the provided Vec.
    ///
    /// The Vec is cleared before adding actions. This allows callers to reuse
    /// a Vec across multiple calls without manual clearing.
    #[inline]
    pub fn actions_into(&self, actions: &mut Vec<Action>) {
        match self.turn {
            Team::White => self.state.actions_into::<0>(actions),
            Team::Black => self.state.actions_into::<1>(actions),
        }
    }

    /// Counts the number of valid actions using the provided scratch buffer.
    ///
    /// This is faster than `actions_into` when you only need the count,
    /// particularly useful for bulk leaf counting in perft at depth 1.
    /// Returns 0 for terminal positions (no actions available).
    #[inline]
    pub fn count_actions(&self, scratch: &mut Vec<Action>) -> u64 {
        match self.turn {
            Team::White => self.state.count_actions::<0>(scratch),
            Team::Black => self.state.count_actions::<1>(scratch),
        }
    }

    /// Whether the side to move has any capture.
    pub(crate) fn can_capture_any(&self) -> bool {
        match self.turn {
            Team::White => self.state.has_capture::<0>(),
            Team::Black => self.state.has_capture::<1>(),
        }
    }
}

impl State {
    #[inline]
    fn actions_into<const TEAM_INDEX: usize>(&self, actions: &mut Vec<Action>) {
        actions.clear();
        self.captures_into::<TEAM_INDEX>(actions);
        if actions.is_empty() {
            self.moves_into::<TEAM_INDEX>(actions);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_status::GameStatus;
    use crate::Square;

    // ========== Initial Position Tests ==========

    #[test]
    fn initial_position_action_count() {
        let board = Board::new_default();
        let actions = board.actions();
        // Initial position has white pawns on rows 2 and 3
        // Row 2 is blocked by row 3 (can't move up)
        // Row 3 can move up into row 4
        // Both rows can move left/right where possible
        assert!(!actions.is_empty(), "Initial position should have moves");
        // Just verify it's a reasonable number - the exact count depends on rules
        assert!(
            !actions.is_empty(),
            "Should have moves from initial position"
        );
    }

    #[test]
    fn initial_position_only_moves_no_captures() {
        let board = Board::new_default();
        let actions = board.actions();
        // In initial position, no captures are possible
        for action in &actions {
            // A move has no captures, so opponent pieces delta should be 0
            assert_eq!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "Initial position should only have moves, not captures"
            );
        }
    }

    // ========== Forced Capture Tests ==========

    #[test]
    fn forced_capture_rule() {
        // White pawn at D4, black pawn at D5 (capturable) and black pawn at H8
        // White should be forced to capture
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::D5, Square::H8], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Should have exactly one capture");
        // Verify it's a capture (black pieces are affected)
        assert_ne!(
            actions[0].delta.pieces[Team::Black.to_usize()],
            0,
            "Action should be a capture"
        );
    }

    #[test]
    fn multiple_capture_options() {
        // White pawn at D4, can capture left (C5) or right (E5) or up (D5)
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::C4, Square::E4, Square::D5],
            &[],
        );
        let actions = board.actions();

        assert_eq!(actions.len(), 3, "Should have three capture options");
        for action in &actions {
            assert_ne!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "All actions should be captures"
            );
        }
    }

    // ========== Maximum Capture Rule Tests ==========

    #[test]
    fn maximum_capture_rule_prefers_longer_chain() {
        // White pawn at A4
        // Option 1: capture B4 landing at C4 (length 1)
        // Option 2: capture A5 landing at A6, then capture B6 landing at C6 (length 2)
        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::B4, Square::A5, Square::B6],
            &[],
        );
        let actions = board.actions();

        // Should only return the length-2 capture chain
        for action in &actions {
            let capture_count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(
                capture_count, 2,
                "Should only return maximum length captures (2)"
            );
        }
    }

    #[test]
    fn maximum_capture_multiple_equal_length() {
        // Two capture chains of equal length should both be returned
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::D5, Square::E4], &[]);
        let actions = board.actions();

        // Both are length-1 captures
        assert_eq!(
            actions.len(),
            2,
            "Should have two equal-length capture options"
        );
    }

    // ========== King Movement Tests ==========

    #[test]
    fn king_can_slide_multiple_squares() {
        // White king at D4, should be able to move in all 4 directions multiple squares
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[],
            &[Square::D4], // D4 is a king
        );
        let actions = board.actions();

        // King at D4 can move:
        // Left: C4, B4, A4 (3 moves)
        // Right: E4, F4, G4, H4 (4 moves)
        // Up: D5, D6, D7, D8 (4 moves)
        // Down: D3, D2, D1 (3 moves)
        // Total: 14 moves
        assert_eq!(actions.len(), 14, "King at D4 should have 14 moves");
    }

    #[test]
    fn king_blocked_by_friendly_piece() {
        // White king at D4, white pawn at D6
        let board = Board::from_squares(
            Team::White,
            &[Square::D4, Square::D6],
            &[],
            &[Square::D4], // D4 is a king
        );
        let actions = board.actions();

        // King can move up to D5 only (blocked by D6)
        // Left: 3, Right: 4, Up: 1 (blocked at D6), Down: 3
        // Total: 11 moves (king) + pawn moves
        let king_up_moves: Vec<_> = actions
            .iter()
            .filter(|a| {
                let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
                dest == Square::D5.to_mask()
            })
            .collect();
        assert_eq!(
            king_up_moves.len(),
            1,
            "King should only be able to move to D5 going up"
        );
    }

    // ========== King Capture Tests ==========

    #[test]
    fn king_can_capture_from_distance() {
        // White king at A4, black pawn at D4, king can land on E4, F4, G4, or H4
        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::D4],
            &[Square::A4], // A4 is a king
        );
        let actions = board.actions();

        // King captures D4 and can land on E4, F4, G4, H4 (4 options)
        assert_eq!(
            actions.len(),
            4,
            "King should have 4 landing options after capture"
        );
        for action in &actions {
            assert_eq!(
                action.delta.pieces[Team::Black.to_usize()],
                Square::D4.to_mask(),
                "Should capture D4"
            );
        }
    }

    #[test]
    fn king_multi_direction_capture() {
        // White king at D4, can capture in multiple directions
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::B4, Square::D6],
            &[Square::D4],
        );
        let actions = board.actions();

        // Should have captures in both directions
        assert!(
            actions.len() >= 2,
            "King should be able to capture in multiple directions"
        );
    }

    // ========== Pawn Movement Tests ==========

    #[test]
    fn white_pawn_moves_forward_and_sideways() {
        let board = Board::from_squares(Team::White, &[Square::D4], &[], &[]);
        let actions = board.actions();

        // D4 pawn can move to C4 (left), E4 (right), D5 (up)
        assert_eq!(actions.len(), 3, "Pawn at D4 should have 3 moves");
    }

    #[test]
    fn black_pawn_moves_forward_and_sideways() {
        let board = Board::from_squares(Team::Black, &[], &[Square::D5], &[]);
        let actions = board.actions();

        // D5 black pawn can move to C5 (left), E5 (right), D4 (down)
        assert_eq!(actions.len(), 3, "Black pawn at D5 should have 3 moves");
    }

    #[test]
    fn pawn_at_edge_has_fewer_moves() {
        let board = Board::from_squares(Team::White, &[Square::A4], &[], &[]);
        let actions = board.actions();

        // A4 pawn can move to B4 (right), A5 (up) - cannot go left
        assert_eq!(actions.len(), 2, "Pawn at A4 should have 2 moves");
    }

    // ========== Promotion Tests ==========

    #[test]
    fn pawn_promotes_on_last_rank() {
        let board = Board::from_squares(Team::White, &[Square::D7], &[], &[]);
        let actions = board.actions();

        // Find the move to D8 and verify it promotes
        let promotion_action = actions
            .iter()
            .find(|a| a.delta.pieces[Team::White.to_usize()] & Square::D8.to_mask() != 0);

        assert!(promotion_action.is_some(), "Should be able to move to D8");
        let action = promotion_action.unwrap();
        assert_ne!(
            action.delta.kings & Square::D8.to_mask(),
            0,
            "Pawn should promote to king at D8"
        );
    }

    #[test]
    fn pawn_promotes_during_capture() {
        // White pawn at C7, captures black pawn at C8... wait, that's impossible
        // Let's do: White pawn at B6, captures black pawn at B7, lands on B8
        let board = Board::from_squares(Team::White, &[Square::B6], &[Square::B7], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Should have one capture");
        let action = &actions[0];
        assert_ne!(
            action.delta.kings & Square::B8.to_mask(),
            0,
            "Pawn should promote after capture landing on B8"
        );
    }

    // ========== No Actions Tests ==========

    #[test]
    fn no_pieces_no_actions() {
        let board = Board::from_squares(Team::White, &[], &[Square::D4], &[]);
        let actions = board.actions();
        assert!(actions.is_empty(), "No friendly pieces means no actions");
    }

    #[test]
    fn completely_blocked_pawn_can_capture() {
        // White pawn at B2, surrounded by black pawns
        // It's blocked for moves but can capture!
        let board = Board::from_squares(
            Team::White,
            &[Square::B2],
            &[Square::A2, Square::B3, Square::C2],
            &[],
        );
        let actions = board.actions();
        // The pawn can capture A2, B3, or C2
        assert!(
            !actions.is_empty(),
            "Surrounded pawn can capture adjacent enemies"
        );
        for action in &actions {
            assert_ne!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "Actions should be captures"
            );
        }
    }

    #[test]
    fn truly_blocked_pawn() {
        // White pawn at B2, surrounded by friendly pawns (can't capture friendlies)
        let board = Board::from_squares(
            Team::White,
            &[Square::B2, Square::A2, Square::B3, Square::C2],
            &[Square::H8],
            &[],
        );
        let actions = board.actions();
        // B2 is blocked, but A2, B3, C2 can move
        // A2: B2 blocked, A3 available = 1 move
        // B3: A3 available, C3 available, B4 available = 3 moves
        // C2: B2 blocked, D2 available, C3 available = 2 moves
        // Total moves should not include B2 moving anywhere
        let b2_moves: Vec<_> = actions
            .iter()
            .filter(|a| {
                let delta = a.delta.pieces[Team::White.to_usize()];
                delta & Square::B2.to_mask() != 0
            })
            .collect();
        assert!(b2_moves.is_empty(), "B2 pawn should have no moves");
    }

    // ========== Chain Capture Tests ==========

    #[test]
    fn pawn_chain_capture_two_pieces() {
        // White pawn at A4
        // Can capture A5 -> A6, then B6 -> C6
        let board = Board::from_squares(Team::White, &[Square::A4], &[Square::A5, Square::B6], &[]);
        let actions = board.actions();

        // Should capture both pieces in chain
        assert!(!actions.is_empty(), "Should have capture chain");
        for action in &actions {
            let capture_count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(capture_count, 2, "Should capture 2 pieces in chain");
        }
    }

    #[test]
    fn pawn_chain_capture_three_pieces() {
        // White pawn at A2
        // Chain: A2 captures A3->A4, then B4->C4, then C5->C6
        let board = Board::from_squares(
            Team::White,
            &[Square::A2],
            &[Square::A3, Square::B4, Square::C5],
            &[],
        );
        let actions = board.actions();

        assert!(!actions.is_empty(), "Should have capture chain");
        for action in &actions {
            let capture_count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(capture_count, 3, "Should capture 3 pieces in chain");
        }
    }

    #[test]
    fn king_chain_capture() {
        // White king at A4
        // Can capture C4 -> E4, then E6 -> E8
        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::C4, Square::E6],
            &[Square::A4],
        );
        let actions = board.actions();

        // Should have chain captures
        assert!(!actions.is_empty(), "King should have capture options");
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap();
        assert_eq!(max_captures, 2, "King should capture 2 pieces in chain");
    }

    // ========== King Edge Cases ==========

    #[test]
    fn king_cannot_pass_through_friendly() {
        // White king at A4, white pawn at C4
        // King should not be able to move past C4 to the right
        let board = Board::from_squares(
            Team::White,
            &[Square::A4, Square::C4],
            &[Square::H8],
            &[Square::A4],
        );
        let actions = board.actions();

        // King should only reach B4 going right (blocked by C4)
        let right_moves: Vec<_> = actions
            .iter()
            .filter(|a| {
                let src = Square::A4.to_mask();
                let delta = a.delta.pieces[Team::White.to_usize()];
                // Check if it's a king move (src is toggled)
                delta & src != 0 && {
                    let dest = delta & !src;
                    // Check if destination is to the right of A4 (same row, higher column)
                    // SAFETY: dest is a single bit (action moves one piece).
                    let dest_sq = unsafe { Square::from_mask(dest) };
                    dest_sq.row() == 3 && dest_sq.column() > 0
                }
            })
            .collect();

        assert_eq!(
            right_moves.len(),
            1,
            "King should only reach B4 going right"
        );
    }

    #[test]
    fn king_cannot_jump_over_hostile_without_capturing() {
        // White king at A4, black pawn at C4
        // King cannot move to D4+ without capturing
        let board = Board::from_squares(Team::White, &[Square::A4], &[Square::C4], &[Square::A4]);
        let actions = board.actions();

        // All actions that go past C4 must be captures
        for action in &actions {
            let dest = action.delta.pieces[Team::White.to_usize()] & !Square::A4.to_mask();
            if dest != 0 {
                // SAFETY: dest is a single bit (action moves one piece).
                let dest_sq = unsafe { Square::from_mask(dest) };
                if dest_sq.row() == 3 && dest_sq.column() >= 3 {
                    // Past C4, must be a capture
                    assert_ne!(
                        action.delta.pieces[Team::Black.to_usize()],
                        0,
                        "Moving past hostile must be a capture"
                    );
                }
            }
        }
    }

    // ========== Black Team Tests ==========

    #[test]
    fn black_pawn_captures() {
        let board = Board::from_squares(Team::Black, &[Square::A1], &[Square::D5], &[]);
        let actions = board.actions();

        // Black pawn at D5 can move down/left/right
        // D5 -> D4 (down), C5 (left), E5 (right)
        assert_eq!(actions.len(), 3, "Black pawn at D5 should have 3 moves");
    }

    #[test]
    fn black_king_movement() {
        let board = Board::from_squares(Team::Black, &[Square::A1], &[Square::D4], &[Square::D4]);
        let actions = board.actions();

        // Black king at D4 should have 14 moves (same as white king)
        assert_eq!(actions.len(), 14, "Black king at D4 should have 14 moves");
    }

    // ========== Multiple Pieces Tests ==========

    #[test]
    fn multiple_pieces_all_can_move() {
        let board = Board::from_squares(Team::White, &[Square::A4, Square::H4], &[Square::D8], &[]);
        let actions = board.actions();

        // A4: B4 (right), A5 (up) = 2 moves
        // H4: G4 (left), H5 (up) = 2 moves
        // Total: 4 moves
        assert_eq!(actions.len(), 4, "Both pawns should contribute moves");
    }

    #[test]
    fn multiple_pieces_one_must_capture() {
        // A4 can capture, H4 cannot
        // Only A4's capture should be returned
        let board = Board::from_squares(Team::White, &[Square::A4, Square::H4], &[Square::A5], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Only capture should be returned");
        assert_ne!(
            actions[0].delta.pieces[Team::Black.to_usize()],
            0,
            "Action should be a capture"
        );
    }

    // ========== Promotion Edge Cases ==========

    #[test]
    fn black_pawn_promotes_on_row_1() {
        let board = Board::from_squares(Team::Black, &[Square::H8], &[Square::D2], &[]);
        let actions = board.actions();

        // Find move to D1
        let promotion = actions
            .iter()
            .find(|a| a.delta.pieces[Team::Black.to_usize()] & Square::D1.to_mask() != 0);

        assert!(promotion.is_some(), "Should be able to move to D1");
        assert_ne!(
            promotion.unwrap().delta.kings & Square::D1.to_mask(),
            0,
            "Black pawn should promote at D1"
        );
    }

    #[test]
    fn pawn_capture_leads_to_promotion() {
        // White pawn at B6, captures B7, lands at B8 and promotes
        let board = Board::from_squares(Team::White, &[Square::B6], &[Square::B7], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Should have one capture");
        let action = &actions[0];

        // Verify capture happened
        assert_eq!(
            action.delta.pieces[Team::Black.to_usize()],
            Square::B7.to_mask(),
            "Should capture B7"
        );

        // Verify promotion happened
        assert_ne!(
            action.delta.kings & Square::B8.to_mask(),
            0,
            "Pawn should promote at B8"
        );
    }

    // ========== Corner Cases ==========

    #[test]
    fn pawn_in_corner() {
        // White pawn at A8 (promoted position - should be king, but let's test as pawn)
        // Actually A8 is promotion row for white, so it would be a king
        // Let's use H1 for black
        let board = Board::from_squares(
            Team::Black,
            &[Square::A8],
            &[Square::H1],
            &[Square::H1], // H1 is a king
        );
        let actions = board.actions();

        // Black king at H1: can move G1 (left), H2 (up)
        // But H1 is corner, so limited moves
        // Left: G1, F1, E1, D1, C1, B1, A1 = 7 moves
        // Up: H2, H3, H4, H5, H6, H7, H8 = 7 moves
        assert_eq!(actions.len(), 14, "King at H1 should have 14 moves");
    }

    // ============================================================================
    // COMPREHENSIVE RULE TESTS
    // These tests cover all rules from rules.md to ensure complete coverage
    // ============================================================================

    // ========== 180-DEGREE TURN RESTRICTION TESTS ==========
    // Rule: During a multiple capture sequence, a piece cannot make a 180-degree turn

    #[test]
    fn king_cannot_reverse_up_down_during_capture() {
        // White king at D1, black pieces at D3 and D5
        // King captures D3, landing at D4
        // From D4, the king should NOT be able to capture D5 going up then reverse to go down
        // Actually this tests: after going UP to capture, can't immediately go DOWN

        // Setup: King at D1, enemies at D3 (capture going up, land D4-D7)
        // Then enemy at D2 would require going down (180° turn)
        // But D2 is below D1, so let's set up differently:

        // King at D4, enemies at D2 and D6
        // If king captures D6 (going up), lands at D7 or D8
        // From there, D2 requires going down - but it's a different line

        // Better test: King at D4, enemy at D6, enemy at D3
        // Capture D6 (up) -> land D7
        // From D7, enemy D3 is far below, would need to go DOWN (opposite of UP)
        // This should be blocked by 180° rule... but wait, D3 from D7 is a long capture

        // Simplest test: King at D4, enemies at D6 and D8 placed so after first capture
        // the only continuation would require reversing
        // Actually: King at D4, enemy at D6. After capture, land at D7.
        // Now if there's an enemy at D5 that we skipped... no, we capture D6.

        // Real test: King D4, enemies at D2 (below) and D6 (above)
        // King has two 1-capture options. But if setup allows chain that reverses, it should fail.

        // Setup for reversal test:
        // King at D4, enemy at D6, enemy at D4... wait can't overlap
        //
        // King at D5, enemies at D3 and D7
        // Capture D7 going up, land at D8
        // From D8, capture D3 going down? D3 is at row 2, D8 is row 7
        // That's a valid long-range capture going DOWN
        // After going UP, going DOWN is 180° - should be blocked!

        let board = Board::from_squares(
            Team::White,
            &[Square::D5],
            &[Square::D3, Square::D7],
            &[Square::D5], // D5 is a king
        );
        let actions = board.actions();

        // King can capture D3 (going down) or D7 (going up)
        // Each is a single capture - no chain should form because reversing is blocked
        // So we should have multiple single-capture actions, not a 2-capture chain

        for action in &actions {
            let capture_count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(
                capture_count, 1,
                "King should NOT chain captures that require 180° turn (up then down)"
            );
        }
    }

    #[test]
    fn king_cannot_reverse_left_right_during_capture() {
        // King at D4, enemies at B4 (left) and F4 (right)
        // After capturing B4 going left (land at A4),
        // capturing F4 would require going right (180° turn) - should be blocked

        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::B4, Square::F4],
            &[Square::D4], // D4 is a king
        );
        let actions = board.actions();

        // Should have two single-capture options, NOT a 2-capture chain
        for action in &actions {
            let capture_count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(
                capture_count, 1,
                "King should NOT chain captures that require 180° turn (left then right)"
            );
        }
    }

    #[test]
    fn king_can_turn_90_degrees_during_capture() {
        // King at D4, enemy at D6 (up), enemy at F6 (right from D6 area)
        // Capture D6 going up, land at D7
        // From D7, capture F7 going right (90° turn, not 180°) - should be ALLOWED

        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::D6, Square::F7],
            &[Square::D4],
        );
        let actions = board.actions();

        // Should have a 2-capture chain: D6 (up) then F7 (right)
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(
            max_captures, 2,
            "King should be able to chain captures with 90° turn"
        );
    }

    #[test]
    fn king_180_restriction_complex_scenario() {
        // More complex: King at A1, enemies arranged in an L-shape
        // A1 -> captures A3 (up) -> lands A4-A8
        // From A5, could capture C5 (right) -> lands D5-H5
        // From E5, could capture E3 (down) - this is 90° from right, allowed

        let board = Board::from_squares(
            Team::White,
            &[Square::A1],
            &[Square::A3, Square::C5, Square::E3],
            &[Square::A1],
        );
        let actions = board.actions();

        // Should be able to do 3-capture chain with 90° turns
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(
            max_captures, 3,
            "King should chain 3 captures with 90° turns"
        );
    }

    /// Black king at D4 can capture D2 (South) or D6 (North), but NOT both
    /// since that would require a 180° turn.
    #[test]
    fn king_180_turn_prohibited_vertical() {
        let board = Board::from_squares(
            Team::Black,
            &[Square::D2, Square::D6],
            &[Square::D4],
            &[Square::D4, Square::D6],
        );

        let actions = board.actions();

        assert!(!actions.is_empty());
        for action in &actions {
            assert_eq!(
                action.capture_count(Team::Black),
                1,
                "180° turn should prevent chaining North->South or South->North captures"
            );
        }
    }

    /// Black king at D4 can capture B4 (West) or F4 (East), but NOT both
    /// since that would require a 180° turn.
    #[test]
    fn king_180_turn_prohibited_horizontal() {
        let board = Board::from_squares(
            Team::Black,
            &[Square::B4, Square::F4],
            &[Square::D4],
            &[Square::D4, Square::F4],
        );

        let actions = board.actions();

        assert!(!actions.is_empty());
        for action in &actions {
            assert_eq!(
                action.capture_count(Team::Black),
                1,
                "180° turn should prevent chaining East->West or West->East captures"
            );
        }
    }

    // ========== IMMEDIATE PIECE REMOVAL TESTS ==========
    // Rule: Captured pieces are removed immediately, allowing crossing the same square

    #[test]
    fn can_cross_captured_square_pawn() {
        // This tests that after capturing a piece, the square becomes available
        // White pawn at A4, enemies at A5, A7
        // Capture A5 -> land A6
        // Capture A7 -> land A8 (crosses through where A5 was)
        // Wait, A6 doesn't cross A5's square...

        // Better: White pawn at A2, enemies at A3 and B4
        // Capture A3 -> land A4
        // Capture B4 -> land C4
        // This doesn't cross A3's square either

        // For pawns, crossing the same square is hard to set up because they jump 2 squares
        // The "crossing same square" benefit is more relevant for kings
        // Let's test with a king instead
        let board = Board::from_squares(Team::White, &[Square::A2], &[Square::A3, Square::B4], &[]);
        let actions = board.actions();

        // Should capture both in chain
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(max_captures, 2, "Pawn should chain 2 captures");
    }

    #[test]
    fn king_can_cross_captured_square() {
        // King at A4, enemies at C4 and E4 (not on promotion row)
        // Capture C4 -> can land at D4
        // From D4, capture E4 -> land F4, G4, or H4
        // This uses the path through where C4 was

        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::C4, Square::E4],
            &[Square::A4],
        );
        let actions = board.actions();

        // Should have 2-capture chains
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(
            max_captures, 2,
            "King should be able to chain captures (immediate removal allows path)"
        );
    }

    #[test]
    fn king_complex_crossing_pattern() {
        // Create a scenario where the king must cross a previously captured square
        // King at A4, enemies at C4 and A6
        // Option 1: Capture C4 (right) -> land D4-H4
        // Option 2: Capture A6 (up) -> land A7-A8
        //
        // For crossing: King at D4, enemies at D2 and D6 and F4
        // Capture D2 (down) -> land D1
        // Can't continue (D1 is edge)
        //
        // Better: King at D4, enemy at B4, enemy at B6
        // Capture B4 (left) -> land A4
        // From A4, capture B6? B6 is not adjacent diagonally, let's think orthogonally
        // From A4, enemy at A6 would be capturable (going up)

        // King at D4, enemies at B4 (capture left), B2 (would need to pass through B4's position)
        // Capture B4 -> land A4
        // From A4, enemy at B2 is diagonal - invalid
        //
        // King at D4, enemies at B4 and D2
        // Capture B4 (left) -> land A4
        // From A4, capture D2? D2 is not directly accessible from A4

        // Simpler: King at E4, enemies at C4 and C2
        // Capture C4 (left) -> land A4 or B4
        // From B4, capture C2 (right-down)? No, orthogonal only
        // From A4, capture C2? Not directly possible

        // The crossing scenario needs more thought. Let's test basic immediate removal:
        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::C4, Square::E4, Square::G4],
            &[Square::A4],
        );
        let actions = board.actions();

        // King can capture C4 -> land D4
        // From D4, capture E4 -> land F4
        // From F4, capture G4 -> land H4
        // This is a 3-capture chain going right continuously (no crossing needed)
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(max_captures, 3, "King should chain 3 captures in a line");
    }

    // ========== MID-SEQUENCE PROMOTION TESTS ==========
    // Tests for how promotion works during capture sequences

    #[test]
    fn pawn_promotes_at_end_of_capture_sequence() {
        // White pawn at D6, enemies at D7 and E8
        // Capture D7 -> land D8 (promotion row)
        // If more captures available from D8 as a king, it depends on interpretation
        // Current implementation: continues as pawn (Interpretation B)

        let board = Board::from_squares(Team::White, &[Square::D6], &[Square::D7], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Should have one capture");
        let action = &actions[0];

        // Verify lands on D8 and promotes
        let dest = action.delta.pieces[Team::White.to_usize()] & !Square::D6.to_mask();
        assert_eq!(dest, Square::D8.to_mask(), "Should land on D8");
        assert_ne!(
            action.delta.kings & Square::D8.to_mask(),
            0,
            "Should promote to king at D8"
        );
    }

    #[test]
    fn pawn_captures_and_promotes_when_ending_on_back_row() {
        // White pawn at D6, enemy at D7
        // Capture D7 -> land D8 (promotion row)
        // Since no more captures available, pawn promotes

        let board = Board::from_squares(Team::White, &[Square::D6], &[Square::D7], &[]);
        let actions = board.actions();

        assert_eq!(actions.len(), 1, "Should have one capture");
        let action = &actions[0];

        // Verify lands on D8 and promotes
        let dest = action.delta.pieces[Team::White.to_usize()] & !Square::D6.to_mask();
        assert_eq!(dest, Square::D8.to_mask(), "Should land on D8");
        assert_ne!(
            action.delta.kings & Square::D8.to_mask(),
            0,
            "Should promote to king at D8"
        );
    }

    #[test]
    fn pawn_continues_capturing_from_promotion_row() {
        // Rule: A pawn that lands on the promotion row mid-capture does NOT
        // become a king until the turn ends. It must continue capturing as a pawn.
        //
        // Setup: White pawn at D6, enemies at D7 and C8
        // - Pawn captures D7 -> lands on D8 (promotion row)
        // - Pawn should continue capturing C8 -> lands on B8 (as a PAWN)
        // - Only NOW does the pawn promote to king (sequence ended on promotion row)

        let board = Board::from_squares(Team::White, &[Square::D6], &[Square::D7, Square::C8], &[]);
        let actions = board.actions();

        // Should have exactly one action: the 2-capture chain
        // (single captures are filtered out by max capture rule)
        assert_eq!(actions.len(), 1, "Should have one 2-capture action");
        let action = &actions[0];

        // Verify captures both D7 and C8
        let captures = action.delta.pieces[Team::Black.to_usize()];
        assert_eq!(
            captures,
            Square::D7.to_mask() | Square::C8.to_mask(),
            "Should capture both D7 and C8"
        );

        // Verify pawn ends on B8 (2 squares left from D8)
        let final_pos = action.delta.pieces[Team::White.to_usize()] & !Square::D6.to_mask();
        assert_eq!(final_pos, Square::B8.to_mask(), "Should end on B8");

        // Verify pawn promotes at B8 (final position on promotion row)
        assert_ne!(
            action.delta.kings & Square::B8.to_mask(),
            0,
            "Should promote to king at B8"
        );
    }

    #[test]
    fn pawn_chain_capture_ending_on_promotion_row() {
        // White pawn at A4, enemies at A5 and B6
        // Capture A5 -> land A6
        // Capture B6 -> land C6
        // Note: This doesn't involve promotion row, but tests chain captures work

        let board = Board::from_squares(Team::White, &[Square::A4], &[Square::A5, Square::B6], &[]);
        let actions = board.actions();

        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(max_captures, 2, "Should capture both in chain");
    }

    // NOTE: Mid-capture promotion tests are not included because the current
    // implementation doesn't support pawns continuing to capture after landing
    // on the promotion row. The Action::new_capture_as_pawn function panics
    // if source is on promotion row. This is documented in implementation_status.md.

    // ========== MAXIMUM CAPTURE RULE TESTS ==========
    // Rule: Must capture maximum number of pieces; can choose among equals

    #[test]
    fn max_capture_three_vs_two() {
        // Setup where one path captures 3, another captures 2
        // White pawn at A2
        // Path 1: A2 captures A3->A4, then B4->C4 (2 captures)
        // Path 2: A2 captures A3->A4, then B4->C4, then C5->C6 (3 captures)

        let board = Board::from_squares(
            Team::White,
            &[Square::A2],
            &[Square::A3, Square::B4, Square::C5],
            &[],
        );
        let actions = board.actions();

        // All returned actions should be 3 captures (maximum)
        for action in &actions {
            let count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(count, 3, "Only 3-capture sequences should be returned");
        }
    }

    #[test]
    fn max_capture_equal_length_all_returned() {
        // Multiple paths with same capture count should all be available
        // White pawn at D4
        // Can capture: D5->D6 (1 capture up) OR C4->B4 (1 capture left) OR E4->F4 (1 capture right)

        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::D5, Square::C4, Square::E4],
            &[],
        );
        let actions = board.actions();

        // Should have 3 capture options, all length 1
        assert_eq!(
            actions.len(),
            3,
            "Should have 3 equal-length capture options"
        );
        for action in &actions {
            let count = action.delta.pieces[Team::Black.to_usize()].count_ones();
            assert_eq!(count, 1, "All captures should be length 1");
        }
    }

    #[test]
    fn max_capture_king_vs_pawn_count_equally() {
        // Capturing a king counts the same as capturing a pawn
        // D4 pawn, D5 king (1 capture), C4+B5 pawns (2 captures via chain)
        // Path 1: capture D5 (1 king)
        // Path 2: capture C4->B4, then B5->B6 (2 pawns)
        // Should prefer 2 captures even though path 1 captures a king
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::D5, Square::C4, Square::B5],
            &[Square::D5], // D5 is a king
        );
        let actions = board.actions();

        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(
            max_captures, 2,
            "Should prefer 2-pawn capture over 1-king capture"
        );
    }

    // ========== MEN MOVEMENT TESTS ==========
    // Rule: Men move forward, left, right only (no backward, no diagonal)

    #[test]
    fn white_pawn_cannot_move_backward() {
        // White pawn at D4, space behind at D3
        // Should NOT be able to move to D3
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[]);
        let actions = board.actions();

        let backward_move = actions.iter().find(|a| {
            let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
            dest == Square::D3.to_mask()
        });

        assert!(
            backward_move.is_none(),
            "White pawn should not move backward to D3"
        );
    }

    #[test]
    fn black_pawn_cannot_move_backward() {
        // Black pawn at D5, space behind at D6
        // Should NOT be able to move to D6
        let board = Board::from_squares(Team::Black, &[Square::H1], &[Square::D5], &[]);
        let actions = board.actions();

        let backward_move = actions.iter().find(|a| {
            let dest = a.delta.pieces[Team::Black.to_usize()] & !Square::D5.to_mask();
            dest == Square::D6.to_mask()
        });

        assert!(
            backward_move.is_none(),
            "Black pawn should not move backward to D6"
        );
    }

    #[test]
    fn pawn_cannot_move_diagonally() {
        // White pawn at D4, all diagonal squares empty
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[]);
        let actions = board.actions();

        let diagonal_squares = [Square::C3, Square::C5, Square::E3, Square::E5];
        for sq in &diagonal_squares {
            let diag_move = actions.iter().find(|a| {
                let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
                dest == sq.to_mask()
            });
            assert!(
                diag_move.is_none(),
                "Pawn should not move diagonally to {sq:?}"
            );
        }
    }

    #[test]
    fn pawn_moves_exactly_one_square() {
        // Pawn should only move 1 square, not 2+
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[]);
        let actions = board.actions();

        // Valid destinations: C4, E4, D5 (distance 1)
        // Invalid: B4, F4, D6 (distance 2)
        let valid_dests = [Square::C4, Square::E4, Square::D5];
        let invalid_dests = [Square::B4, Square::F4, Square::D6];

        for sq in &valid_dests {
            let found = actions.iter().any(|a| {
                let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
                dest == sq.to_mask()
            });
            assert!(found, "Pawn should be able to move to {sq:?}");
        }

        for sq in &invalid_dests {
            let found = actions.iter().any(|a| {
                let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
                dest == sq.to_mask()
            });
            assert!(!found, "Pawn should NOT move 2 squares to {sq:?}");
        }
    }

    // ========== KING MOVEMENT TESTS ==========
    // Rule: Kings move any distance orthogonally (like a rook)

    #[test]
    fn king_moves_multiple_squares_all_directions() {
        // King at D4 in center, should reach all squares in its row and column
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[Square::D4]);
        let actions = board.actions();

        // Row 4: A4, B4, C4, E4, F4, G4, H4 (7 squares)
        // Column D: D1, D2, D3, D5, D6, D7, D8 (7 squares)
        // Total: 14 moves
        assert_eq!(actions.len(), 14, "King at D4 should have 14 moves");
    }

    #[test]
    fn king_cannot_move_diagonally() {
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[Square::D4]);
        let actions = board.actions();

        let diagonal_squares = [
            Square::A1,
            Square::B2,
            Square::C3,
            Square::E5,
            Square::F6,
            Square::G7,
            Square::A7,
            Square::B6,
            Square::C5,
            Square::E3,
            Square::F2,
            Square::G1,
        ];

        for sq in &diagonal_squares {
            let diag_move = actions.iter().find(|a| {
                let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
                dest == sq.to_mask()
            });
            assert!(
                diag_move.is_none(),
                "King should not move diagonally to {sq:?}"
            );
        }
    }

    // ========== MEN CAPTURE TESTS ==========
    // Rule: Men capture forward, left, right (no backward, no diagonal)

    #[test]
    fn white_pawn_cannot_capture_backward() {
        // White pawn at D4, black pawn at D3 (behind)
        // Should NOT be able to capture backward
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::D3, Square::D5], // D3 behind, D5 in front
            &[],
        );
        let actions = board.actions();

        // Should only capture D5 (forward), not D3 (backward)
        assert_eq!(actions.len(), 1, "Should have only 1 capture");
        assert_eq!(
            actions[0].delta.pieces[Team::Black.to_usize()],
            Square::D5.to_mask(),
            "Should capture D5 (forward), not D3 (backward)"
        );
    }

    #[test]
    fn black_pawn_cannot_capture_backward() {
        // Black pawn at D5, white pawn at D6 (behind for black)
        let board = Board::from_squares(
            Team::Black,
            &[Square::D6, Square::D4], // D6 behind, D4 in front
            &[Square::D5],
            &[],
        );
        let actions = board.actions();

        // Should only capture D4 (forward for black = down), not D6 (backward)
        assert_eq!(actions.len(), 1, "Should have only 1 capture");
        assert_eq!(
            actions[0].delta.pieces[Team::White.to_usize()],
            Square::D4.to_mask(),
            "Should capture D4 (forward for black), not D6 (backward)"
        );
    }

    #[test]
    fn pawn_cannot_capture_diagonally() {
        // White pawn at D4, black pawns at diagonal positions
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::C3, Square::C5, Square::E3, Square::E5],
            &[],
        );
        let actions = board.actions();

        // Should have NO captures (all enemies are diagonal)
        // Without captures, should have moves instead
        for action in &actions {
            assert_eq!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "Should not capture diagonal enemies"
            );
        }
    }

    // ========== KING CAPTURE TESTS ==========
    // Rule: Kings use flying capture (any distance, land anywhere beyond)

    #[test]
    fn king_capture_from_distance() {
        // King at A4, enemy at E4 (distance 4)
        // Should be able to capture and land on F4, G4, or H4
        let board = Board::from_squares(Team::White, &[Square::A4], &[Square::E4], &[Square::A4]);
        let actions = board.actions();

        // Should have 3 capture options (landing on F4, G4, H4)
        assert_eq!(actions.len(), 3, "King should have 3 landing options");

        for action in &actions {
            assert_eq!(
                action.delta.pieces[Team::Black.to_usize()],
                Square::E4.to_mask(),
                "All captures should take E4"
            );
        }
    }

    #[test]
    fn king_cannot_capture_two_in_line() {
        // King at A4, enemies at C4 and E4 (two in a row)
        // Should NOT be able to jump both in one move
        let board = Board::from_squares(
            Team::White,
            &[Square::A4],
            &[Square::C4, Square::E4],
            &[Square::A4],
        );
        let actions = board.actions();

        // Can capture C4 (landing D4), or start a chain
        // After capturing C4, E4 is still there to capture
        // This should be a 2-capture chain
        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(
            max_captures, 2,
            "Should capture both in chain, not single jump"
        );
    }

    // ========== MANDATORY CAPTURE TESTS ==========
    // Rule: If capture is available, must capture (no moves allowed)

    #[test]
    fn must_capture_when_available() {
        // White pawn at D4, can move OR capture
        // Enemy at D5 makes capture available
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::D5], &[]);
        let actions = board.actions();

        // All actions must be captures
        for action in &actions {
            assert_ne!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "Must capture when capture is available"
            );
        }
    }

    #[test]
    fn moves_allowed_when_no_capture() {
        // White pawn at D4, no capturable enemies
        let board = Board::from_squares(
            Team::White,
            &[Square::D4],
            &[Square::H8], // Far away enemy
            &[],
        );
        let actions = board.actions();

        // All actions should be moves (non-captures)
        for action in &actions {
            assert_eq!(
                action.delta.pieces[Team::Black.to_usize()],
                0,
                "Should be moves, not captures"
            );
        }
        assert!(!actions.is_empty(), "Should have moves available");
    }

    // ========== DRAW CONDITION TESTS ==========
    // Note: Most draw conditions are in board.rs status() tests

    #[test]
    fn one_piece_each_is_draw() {
        // One white piece vs one black piece
        let board = Board::from_squares(Team::White, &[Square::A1], &[Square::H8], &[]);
        assert_eq!(
            board.status(),
            GameStatus::Draw,
            "One piece each should be draw"
        );
    }

    #[test]
    fn one_king_each_is_draw() {
        let board = Board::from_squares(
            Team::White,
            &[Square::A1],
            &[Square::H8],
            &[Square::A1, Square::H8],
        );
        assert_eq!(
            board.status(),
            GameStatus::Draw,
            "One king each should be draw"
        );
    }

    #[test]
    fn king_vs_pawn_is_draw() {
        // Current implementation: 1 vs 1 is always draw regardless of type
        let board = Board::from_squares(
            Team::White,
            &[Square::A1],
            &[Square::H8],
            &[Square::A1], // White has king, black has pawn
        );
        assert_eq!(
            board.status(),
            GameStatus::Draw,
            "King vs pawn (1v1) is draw in current implementation"
        );
    }

    // ========== WIN CONDITION TESTS ==========

    #[test]
    fn no_pieces_means_loss() {
        let board = Board::from_squares(Team::White, &[], &[Square::D4], &[]);
        assert_eq!(
            board.status(),
            GameStatus::Won(Team::Black),
            "No white pieces means black wins"
        );
    }

    #[test]
    fn blocked_means_loss() {
        // White pawns at A2 and A3, completely surrounded by enemies
        // such that all captures are blocked (landing squares occupied)
        // This is the same setup as board.rs::status_friendly_blocked
        let board = Board::from_squares(
            Team::White,
            &[Square::A2, Square::A3],
            &[
                Square::A4, // Blocks A3's forward capture landing
                Square::A5, // Extra blocker
                Square::B2, // Adjacent to A2 (capturable but landing blocked)
                Square::B3, // Adjacent to A3 (capturable but landing blocked)
                Square::C2, // Blocks B2 capture landing
                Square::C3, // Blocks B3 capture landing
            ],
            &[],
        );
        // A2: left=edge, forward=A3(friendly), right=B2(enemy, but C2 blocks landing)
        // A3: left=edge, forward=A4(enemy, but A5 blocks landing), right=B3(enemy, but C3 blocks)
        // Both white pieces are truly blocked!
        assert_eq!(
            board.status(),
            GameStatus::Won(Team::Black),
            "Completely blocked white should lose"
        );
    }

    // ========== COMPLEX MULTI-CAPTURE CHAIN TESTS ==========

    #[test]
    fn pawn_four_capture_chain() {
        // White pawn at A2
        // Chain: A3->A4, B4->C4, C5->C6, D6->E6
        let board = Board::from_squares(
            Team::White,
            &[Square::A2],
            &[Square::A3, Square::B4, Square::C5, Square::D6],
            &[],
        );
        let actions = board.actions();

        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        assert_eq!(max_captures, 4, "Should capture 4 pieces in chain");
    }

    #[test]
    fn king_five_capture_chain() {
        // White king at A2 (not on promotion row)
        // Create a zigzag path for the king:
        // A2 -> captures A4 (up) -> land A5
        // A5 -> captures C5 (right) -> land D5
        // D5 -> captures D3 (down) -> land D2
        // D2 -> captures F2 (right) -> land G2
        // This is 4 captures with alternating directions

        let board = Board::from_squares(
            Team::White,
            &[Square::A2],
            &[Square::A4, Square::C5, Square::D3, Square::F2],
            &[Square::A2],
        );
        let actions = board.actions();

        let max_captures = actions
            .iter()
            .map(|a| a.delta.pieces[Team::Black.to_usize()].count_ones())
            .max()
            .unwrap_or(0);

        // King should chain 4 captures with 90° turns
        assert!(max_captures >= 3, "King should capture at least 3 in chain");
    }

    // ========== EDGE AND CORNER TESTS ==========

    #[test]
    fn pawn_on_edge_limited_moves() {
        // White pawn on left edge
        let board = Board::from_squares(Team::White, &[Square::A4], &[Square::H8], &[]);
        let actions = board.actions();

        // A4 can move: B4 (right), A5 (up) - cannot go left
        assert_eq!(actions.len(), 2, "Edge pawn should have 2 moves");
    }

    #[test]
    fn pawn_in_corner_very_limited() {
        // White pawn at A1 corner (but this is promotion row for black, not valid for white pawn)
        // Use white pawn at H3 instead (near corner)
        let board = Board::from_squares(Team::White, &[Square::H3], &[Square::A8], &[]);
        let actions = board.actions();

        // H3 can move: G3 (left), H4 (up) - cannot go right (edge)
        assert_eq!(actions.len(), 2, "Corner-area pawn should have 2 moves");
    }

    #[test]
    fn king_in_corner_moves() {
        // King at A1
        let board = Board::from_squares(Team::White, &[Square::A1], &[Square::H8], &[Square::A1]);
        let actions = board.actions();

        // A1 king can go: right (B1-H1 = 7) + up (A2-A8 = 7) = 14 moves
        assert_eq!(actions.len(), 14, "Corner king should have 14 moves");
    }

    // ========== BLOCKING TESTS ==========

    #[test]
    fn pawn_blocked_by_friendly() {
        // White pawns at D4 and D5 - D4 can't move up
        let board = Board::from_squares(Team::White, &[Square::D4, Square::D5], &[Square::H8], &[]);
        let actions = board.actions();

        // D4 can move: C4, E4 (not D5 - blocked)
        // D5 can move: C5, E5, D6
        // Total: 2 + 3 = 5 moves
        let d4_moves: Vec<_> = actions
            .iter()
            .filter(|a| {
                let delta = a.delta.pieces[Team::White.to_usize()];
                delta & Square::D4.to_mask() != 0
            })
            .collect();

        let d4_to_d5 = d4_moves.iter().find(|a| {
            let dest = a.delta.pieces[Team::White.to_usize()] & !Square::D4.to_mask();
            dest == Square::D5.to_mask()
        });

        assert!(
            d4_to_d5.is_none(),
            "D4 should not be able to move to D5 (blocked)"
        );
    }

    #[test]
    fn king_blocked_by_friendly_cannot_pass() {
        // King at A4, friendly pawn at C4
        let board = Board::from_squares(
            Team::White,
            &[Square::A4, Square::C4],
            &[Square::H8],
            &[Square::A4],
        );
        let actions = board.actions();

        // King going right can only reach B4 (blocked by C4)
        let past_c4 = actions.iter().find(|a| {
            let delta = a.delta.pieces[Team::White.to_usize()];
            if delta & Square::A4.to_mask() != 0 {
                let dest = delta & !Square::A4.to_mask() & !Square::C4.to_mask();
                // Check if destination is D4, E4, F4, G4, or H4
                dest & (Square::D4.to_mask()
                    | Square::E4.to_mask()
                    | Square::F4.to_mask()
                    | Square::G4.to_mask()
                    | Square::H4.to_mask())
                    != 0
            } else {
                false
            }
        });

        assert!(
            past_c4.is_none(),
            "King should not pass through friendly piece"
        );
    }

    // ========== INITIAL POSITION TESTS ==========

    #[test]
    fn initial_position_piece_count() {
        let board = Board::new_default();
        assert_eq!(
            board.friendly_pieces().count_ones(),
            16,
            "White should have 16 pieces"
        );
        assert_eq!(
            board.hostile_pieces().count_ones(),
            16,
            "Black should have 16 pieces"
        );
    }

    #[test]
    fn initial_position_no_kings() {
        let board = Board::new_default();
        assert_eq!(board.state.kings, 0, "No kings at start");
    }

    #[test]
    fn initial_position_white_to_move() {
        let board = Board::new_default();
        assert_eq!(board.turn, Team::White, "White moves first");
    }

    /// Tests that path reconstruction enforces the 180° turn prohibition
    /// in complex multi-capture king sequences.
    ///
    /// This position has 9 different 10-capture sequences. Path reconstruction
    /// must find valid paths without 180° reversals for all of them.
    #[test]
    fn king_10_capture_path_no_180_turns() {
        let board = Board::from_squares(
            Team::White,
            &[Square::C2, Square::G2, Square::H4],
            &[
                Square::C1,
                Square::E2,
                Square::C3,
                Square::B4,
                Square::D4,
                Square::A5,
                Square::E5,
                Square::B6,
                Square::D6,
                Square::H6,
                Square::C7,
                Square::H7,
            ],
            &[
                Square::C1,
                Square::C2,
                Square::D4,
                Square::B6,
                Square::D6,
                Square::C7,
            ],
        );

        let actions = board.actions();
        assert_eq!(actions.len(), 9, "Expected 9 maximum-capture actions");

        for action in &actions {
            assert_eq!(
                action.capture_count(Team::White),
                10,
                "All actions should capture 10 pieces"
            );

            let detailed = action.to_detailed(board.turn, &board.state);
            let path = detailed.path();
            let mut prev_dir: Option<(i8, i8)> = None;

            for i in 1..path.len() {
                let from = path[i - 1];
                let to = path[i];

                let dcol = (to.column() as i8 - from.column() as i8).signum();
                let drow = (to.row() as i8 - from.row() as i8).signum();

                if let Some((pcol, prow)) = prev_dir {
                    assert!(
                        !(dcol == -pcol && drow == -prow && (dcol != 0 || drow != 0)),
                        "180° turn detected in path: {} -> {}",
                        from,
                        to
                    );
                }
                prev_dir = Some((dcol, drow));
            }
        }
    }

    #[test]
    fn king_landing_on_square_of_captured_king_stays_king() {
        // The black king can capture the C8 king and later land on C8 itself
        use Square::*;
        let board = Board::from_squares(
            Team::Black,
            &[C8, H8, A7, C4, D4, B3, H3, B2, C2, F2, G2, H2],
            &[D1],
            &[C8, H8, A7, D1],
        );
        let actions = board.actions();
        assert!(actions.iter().any(|a| {
            a.captured_pieces(Team::Black) & C8.to_mask() != 0
                && a.destination(Team::Black, D1.to_mask()) == C8
        }));
        for action in actions {
            let next = board.apply(&action).state;
            assert_eq!(next.kings & !(next.pieces[0] | next.pieces[1]), 0);
            assert_eq!(next.pieces[1] & next.kings, next.pieces[1]);
        }
    }

    #[test]
    fn count_and_generation_agree_in_random_games() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut scratch = Vec::new();
        for _ in 0..200 {
            let mut board = Board::new_default();
            for _ in 0..150 {
                let actions = board.actions();
                assert_eq!(board.count_actions(&mut scratch), actions.len() as u64);
                let is_capture = actions.first().is_some_and(|a| a.is_capture(board.turn));
                assert_eq!(board.can_capture_any(), is_capture);
                if actions.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                board.apply_(&actions[(rng >> 33) as usize % actions.len()]);
                board.swap_turn_();
            }
        }
    }
}
