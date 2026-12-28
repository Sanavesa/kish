//! Game tree search utilities for Turkish Draughts.
//!
//! This module provides perft functions for move generation testing:
//! - [`Board::perft`] - Sequential perft (fast for shallow depths)
//! - [`Board::perft_tt`] - Sequential perft with transposition table (for medium depths)
//! - [`Board::perft_parallel`] - Parallel perft with transposition table (for deep searches)
//!
//! # Perft (Performance Test)
//!
//! The `perft` function counts leaf nodes at a given depth, which is the standard
//! method for verifying move generation correctness:
//!
//! ```rust
//! use kish::Board;
//!
//! let board = Board::new_default();
//!
//! // Depth 1: Count immediate legal moves
//! let nodes = board.perft(1);
//! println!("Legal moves from start: {}", nodes);
//!
//! // Depth 2: All responses to all first moves
//! let nodes = board.perft(2);
//! println!("Positions after 2 plies: {}", nodes);
//! ```
//!
//! # Performance
//!
//! The sequential implementation uses:
//! - Recursion specialized per team, visiting non-capturing moves without storing them
//! - Capture buffer reuse to eliminate Vec allocations in the hot path
//! - Bulk leaf counting at depth 1 to avoid unnecessary recursion
//!
//! The parallel implementation adds:
//! - Rayon for parallel traversal of a few hundred subtrees
//! - A shared lock-free transposition table for position caching

use super::{Action, Board, State, Team};
use crate::actiongen::{king_attacks, pawn_movers};
use crate::state::MASK_ROW_PROMOTIONS;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

impl Board {
    /// Perft (performance test) - counts leaf nodes at a given depth.
    ///
    /// This is the standard metric for verifying move generation correctness.
    /// It counts move sequences, not unique positions: a position reached by two
    /// move orders is counted twice. A position with no legal moves before the
    /// target depth counts as one leaf.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kish::Board;
    ///
    /// let board = Board::new_default();
    /// let nodes = board.perft(3);
    /// println!("Positions at depth 3: {}", nodes);
    /// ```
    #[must_use]
    pub fn perft(&self, depth: u64) -> u64 {
        if depth == 0 {
            return 1;
        }
        Search::new(depth, None).run(self, depth)
    }

    /// Sequential perft with transposition table.
    ///
    /// Uses a transposition table to cache and reuse results for positions
    /// that occur via transposition (different move orders reaching same position).
    /// This is faster than plain `perft` for depths >= 7.
    ///
    /// # Arguments
    /// * `depth` - The search depth
    /// * `tt_size_mb` - Approximate size of transposition table in megabytes (0 to disable)
    ///
    /// # Example
    ///
    /// ```rust
    /// use kish::Board;
    ///
    /// let board = Board::new_default();
    /// // Use 64MB transposition table
    /// let nodes = board.perft_tt(8, 64);
    /// println!("Perft(8) = {}", nodes);
    /// ```
    #[must_use]
    pub fn perft_tt(&self, depth: u64, tt_size_mb: usize) -> u64 {
        if depth <= 2 || tt_size_mb == 0 {
            return self.perft(depth);
        }
        let tt = TranspositionTable::new(tt_size_mb);
        Search::new(depth, Some(&tt)).run(self, depth)
    }

    /// Parallel perft with transposition table for deep searches.
    ///
    /// Uses rayon to parallelize at the top level and a lock-free transposition
    /// table to cache and reuse results for positions that occur via transposition.
    ///
    /// # Arguments
    /// * `depth` - The search depth
    /// * `tt_size_mb` - Approximate size of transposition table in megabytes (0 to disable)
    ///
    /// # Example
    ///
    /// ```rust
    /// use kish::Board;
    ///
    /// let board = Board::new_default();
    /// // Use 256MB transposition table
    /// let nodes = board.perft_parallel(9, 256);
    /// println!("Perft(9) = {}", nodes);
    /// ```
    #[must_use]
    pub fn perft_parallel(&self, depth: u64, tt_size_mb: usize) -> u64 {
        if depth <= 2 {
            return self.perft(depth);
        }
        let tt = (tt_size_mb > 0).then(|| TranspositionTable::new(tt_size_mb));

        // Expand the top of the tree into enough subtrees to keep every thread busy
        // despite their uneven sizes. Positions reached by several move orders are kept
        // as separate entries (the transposition table takes care of them).
        let target = rayon::current_num_threads() * TASKS_PER_THREAD;
        let mut frontier = vec![*self];
        let mut remaining = depth;
        let mut terminal = 0u64;
        let mut actions = Vec::with_capacity(48);
        while remaining > MIN_TASK_DEPTH && !frontier.is_empty() && frontier.len() < target {
            let mut next = Vec::with_capacity(frontier.len() * 12);
            for board in &frontier {
                board.actions_into(&mut actions);
                terminal += u64::from(actions.is_empty());
                next.extend(actions.iter().map(|action| board.apply(action).swap_turn()));
            }
            frontier = next;
            remaining -= 1;
        }

        let nodes: u64 = frontier
            .par_iter()
            .with_max_len(1)
            .map_init(
                || Search::new(remaining, tt.as_ref()),
                |search, board| search.run(board, remaining),
            )
            .sum();
        nodes + terminal
    }
}

/// Parallel perft splits the tree until there are this many subtrees per thread.
const TASKS_PER_THREAD: usize = 16;

/// Parallel perft never splits subtrees of this depth or less.
const MIN_TASK_DEPTH: u64 = 3;

/// Minimum depth at which the transposition table is used. Below this, recounting is
/// cheaper than the likely cache miss.
const MIN_TT_DEPTH: u64 = 3;

/// A sequential perft search with its reusable buffers.
struct Search<'a> {
    /// One capture buffer per remaining depth, so parents are not overwritten.
    captures: Vec<Vec<Action>>,
    tt: Option<&'a TranspositionTable>,
}

impl<'a> Search<'a> {
    fn new(depth: u64, tt: Option<&'a TranspositionTable>) -> Self {
        Self {
            captures: (0..=depth).map(|_| Vec::with_capacity(16)).collect(),
            tt,
        }
    }

    fn run(&mut self, board: &Board, depth: u64) -> u64 {
        match board.turn {
            Team::White => self.count::<0>(&board.state, depth),
            Team::Black => self.count::<1>(&board.state, depth),
        }
    }

    /// Bulk leaf optimization: at depth 1, count actions without generating them.
    /// A terminal position counts as one leaf.
    #[inline(always)]
    fn leaves<const TEAM_INDEX: usize>(&mut self, state: &State) -> u64 {
        state
            .count_actions::<TEAM_INDEX>(&mut self.captures[1])
            .max(1)
    }

    /// Counts the leaves below the position after the team has moved.
    #[inline(always)]
    fn child<const TEAM_INDEX: usize>(&mut self, state: &State, depth: u64) -> u64 {
        // Handling leaf parents here saves a function call for each of them
        match (TEAM_INDEX, depth) {
            (0, 1) => self.leaves::<1>(state),
            (0, _) => self.count::<1>(state, depth),
            (_, 1) => self.leaves::<0>(state),
            (_, _) => self.count::<0>(state, depth),
        }
    }

    /// Counts the leaves `depth` (>= 1) plies below a position with the team to move.
    fn count<const TEAM_INDEX: usize>(&mut self, state: &State, depth: u64) -> u64 {
        if depth == 1 {
            return self.leaves::<TEAM_INDEX>(state);
        }

        let slot = match self.tt {
            Some(tt) if depth >= MIN_TT_DEPTH => {
                let (entry, key) = tt.locate(state, TEAM_INDEX, depth);
                if let Some(nodes) = entry.get(key) {
                    return nodes;
                }
                Some((entry, key))
            }
            _ => None,
        };

        let nodes = self.expand::<TEAM_INDEX>(state, depth);

        if let Some((entry, key)) = slot {
            entry.set(key, nodes);
        }
        nodes
    }

    /// Sums the children of a position. Non-capturing moves are visited directly,
    /// without storing them first.
    #[inline(always)]
    fn expand<const TEAM_INDEX: usize>(&mut self, state: &State, depth: u64) -> u64 {
        let mut captures = std::mem::take(&mut self.captures[depth as usize]);
        captures.clear();
        state.captures_into::<TEAM_INDEX>(&mut captures);
        let mut nodes = 0;
        for action in &captures {
            nodes += self.child::<TEAM_INDEX>(&state.apply(&action.delta), depth - 1);
        }
        let has_captures = !captures.is_empty();
        self.captures[depth as usize] = captures;
        if has_captures {
            return nodes;
        }

        let friendly = state.pieces[TEAM_INDEX];
        let empty = state.empty();

        let mut kings = friendly & state.kings;
        while kings != 0 {
            let src = kings & kings.wrapping_neg();
            let mut dests = king_attacks(src.trailing_zeros() as usize, !empty) & empty;
            while dests != 0 {
                let dest = dests & dests.wrapping_neg();
                let mut next = *state;
                next.pieces[TEAM_INDEX] ^= src | dest;
                next.kings ^= src | dest;
                nodes += self.child::<TEAM_INDEX>(&next, depth - 1);
                dests ^= dest;
            }
            kings ^= src;
        }

        let movers = pawn_movers::<TEAM_INDEX>(friendly & !state.kings, empty);
        for (direction, mut pawns) in movers.into_iter().enumerate() {
            while pawns != 0 {
                let src = pawns & pawns.wrapping_neg();
                let dest = match direction {
                    0 => src >> 1,
                    1 => src << 1,
                    _ if TEAM_INDEX == 0 => src << 8,
                    _ => src >> 8,
                };
                let mut next = *state;
                next.pieces[TEAM_INDEX] ^= src | dest;
                next.kings |= dest & MASK_ROW_PROMOTIONS[TEAM_INDEX];
                nodes += self.child::<TEAM_INDEX>(&next, depth - 1);
                pawns ^= src;
            }
        }

        // Every child has at least one leaf, so zero means there were no moves
        nodes.max(1)
    }
}

/// Lock-free transposition table: a direct-mapped hash table that always replaces.
///
/// Positions are identified by a 64-bit hash, so a wrong count from a hash collision is
/// possible but vanishingly unlikely.
struct TranspositionTable {
    entries: Vec<AtomicEntry>,
}

/// Atomic entry for lock-free access. An all-zero entry is empty: node counts are never 0.
struct AtomicEntry {
    /// Position key XOR node count, which exposes torn reads where the two words come
    /// from different writes.
    key: AtomicU64,
    /// Node count
    value: AtomicU64,
}

impl AtomicEntry {
    #[inline]
    fn get(&self, key: u64) -> Option<u64> {
        let value = self.value.load(Ordering::Relaxed);
        let stored = self.key.load(Ordering::Relaxed) ^ value;
        (value != 0 && stored == key).then_some(value)
    }

    #[inline]
    fn set(&self, key: u64, nodes: u64) {
        self.key.store(key ^ nodes, Ordering::Relaxed);
        self.value.store(nodes, Ordering::Relaxed);
    }
}

impl TranspositionTable {
    /// Creates a table of about `size_mb` (>= 1) megabytes.
    fn new(size_mb: usize) -> Self {
        // Kept at one entry per 64 bytes of budget
        let capacity = (size_mb * 1024 * 1024 / 64).next_power_of_two();
        // The compiler turns this into a zeroed allocation, whose pages come lazily from
        // the OS, so parts of the table a short search never touches cost nothing.
        let entries = (0..capacity)
            .map(|_| AtomicEntry {
                key: AtomicU64::new(0),
                value: AtomicU64::new(0),
            })
            .collect();
        Self { entries }
    }

    /// Returns the entry a position maps to and the key identifying it there.
    #[inline]
    fn locate(&self, state: &State, team_index: usize, depth: u64) -> (&AtomicEntry, u64) {
        // Node counts are invariant under left-right mirroring, so a position and its
        // mirror image share an entry.
        let mirrored = State::new(
            state.pieces.map(mirror_columns),
            mirror_columns(state.kings),
        );
        let state = &mirrored.min(*state);
        let key = hash_position(state, team_index as u64 | (depth << 1));
        (&self.entries[key as usize & (self.entries.len() - 1)], key)
    }
}

/// Mirrors a bitboard left-right by reversing the bits of every row.
#[inline]
const fn mirror_columns(mask: u64) -> u64 {
    mask.reverse_bits().swap_bytes()
}

/// Hashes a position with 64x64 -> 128 bit folded multiplications.
#[inline]
fn hash_position(state: &State, extra: u64) -> u64 {
    const fn fold(a: u64, b: u64) -> u64 {
        let product = (a as u128) * (b as u128);
        (product as u64) ^ ((product >> 64) as u64)
    }
    let a = fold(
        state.pieces[0] ^ 0x9E37_79B9_7F4A_7C15,
        state.pieces[1] ^ 0xD1B5_4A32_D192_ED03,
    );
    let b = fold(
        state.kings ^ 0xA076_1D64_78BD_642F,
        extra ^ 0xE703_7ED1_A0B4_28DB,
    );
    fold(a ^ 0x8EBC_6AF0_9C88_C6E3, b ^ 0x5899_65CC_7537_4CC3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Square, Team};

    // ========== Perft Regression Tests ==========
    // These verify move generation correctness by comparing against known values

    #[test]
    fn perft_depth_0() {
        let board = Board::new_default();
        assert_eq!(board.perft(0), 1);
    }

    #[test]
    fn perft_depth_1() {
        let board = Board::new_default();
        assert_eq!(board.perft(1), 8);
    }

    #[test]
    fn perft_depth_2() {
        let board = Board::new_default();
        assert_eq!(board.perft(2), 64);
    }

    #[test]
    fn perft_depth_3() {
        let board = Board::new_default();
        assert_eq!(board.perft(3), 708);
    }

    #[test]
    fn perft_depth_4() {
        let board = Board::new_default();
        assert_eq!(board.perft(4), 7538);
    }

    #[test]
    fn perft_depth_5() {
        let board = Board::new_default();
        assert_eq!(board.perft(5), 85090);
    }

    #[test]
    fn perft_depth_6() {
        let board = Board::new_default();
        assert_eq!(board.perft(6), 931_312);
    }

    #[test]
    fn perft_depth_7() {
        let board = Board::new_default();
        // Duplicate capture actions (same resulting position) are generated once, so
        // these counts are 74 / 4658 lower than before deduplication (10_782_382 /
        // 123_290_300); depths <= 6 contain no duplicates.
        assert_eq!(board.perft(7), 10_782_308);
    }

    #[test]
    fn perft_depth_8() {
        let board = Board::new_default();
        assert_eq!(board.perft(8), 123_285_642);
    }

    #[test]
    fn perft_parallel_matches_sequential() {
        let board = Board::new_default();
        // Test at depth 7 where we know the answer
        let seq = board.perft(7);
        let par = board.perft_parallel(7, 64); // 64MB TT
        assert_eq!(seq, par);
    }

    #[test]
    fn perft_tt_matches_sequential() {
        let board = Board::new_default();
        // Test at depth 7 where we know the answer
        let seq = board.perft(7);
        let tt = board.perft_tt(7, 64); // 64MB TT
        assert_eq!(seq, tt);
    }

    // ========== Simple Position Perft Tests ==========

    #[test]
    fn perft_single_pawn() {
        // Single white pawn at D4
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[]);
        let perft1 = board.perft(1);
        // D4 pawn can move to C4, E4, D5 = 3 moves
        assert_eq!(perft1, 3, "Single pawn at D4 should have 3 moves");
    }

    #[test]
    fn perft_single_king() {
        // Single white king at D4
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::H8], &[Square::D4]);
        let perft1 = board.perft(1);
        // King at D4: left(3) + right(4) + up(4) + down(3) = 14 moves
        assert_eq!(perft1, 14, "King at D4 should have 14 moves");
    }

    #[test]
    fn perft_forced_capture() {
        // White pawn at D4, black pawn at D5 (capturable)
        let board = Board::from_squares(Team::White, &[Square::D4], &[Square::D5], &[]);
        let perft1 = board.perft(1);
        // Only capture available
        assert_eq!(perft1, 1, "Should have exactly 1 capture");
    }

    #[test]
    fn perft_terminal_position() {
        // White has no pieces - game over
        let board = Board::from_squares(Team::White, &[], &[Square::D4], &[]);
        let perft1 = board.perft(1);
        assert_eq!(perft1, 1, "Terminal position should count as 1");
    }

    #[test]
    fn perft_variants_match_on_asymmetric_position() {
        // The transposition table merges mirrored positions, so use one without symmetry
        for turn in [Team::White, Team::Black] {
            let board = Board::from_squares(
                turn,
                &[Square::A2, Square::B4, Square::D3, Square::F5, Square::G2],
                &[Square::B7, Square::C6, Square::E7, Square::H4],
                &[Square::D3, Square::H4],
            );
            let nodes = board.perft(5);
            assert_eq!(board.perft_tt(5, 1), nodes);
            assert_eq!(board.perft_parallel(5, 1), nodes);
            assert_eq!(board.perft_parallel(5, 0), nodes);
        }
    }

    #[test]
    fn mirror_columns_reverses_each_row() {
        assert_eq!(
            mirror_columns(Square::A1.to_mask() | Square::C5.to_mask()),
            Square::H1.to_mask() | Square::F5.to_mask()
        );
    }
}
