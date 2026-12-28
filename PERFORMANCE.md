# Performance History

Optimization journey for the kish Turkish Draughts engine — from 1.7M to ~900M nodes/sec (over 500x speedup).

**Benchmark**: Perft depth 7 from initial position (10,782,382 leaf nodes at the time; 10,782,308 since v1.1.8 generates duplicate capture actions only once)

## v1.2.0 — 913M nodes/sec (11.8 ms)
- Set-wise pawn moves and captures; single pawn captures counted by popcount
- Capture sequences passed by value instead of apply/undo; ray-based king captures
- Smaller king attack tables (4.5 KB instead of 64 KB), branch-free pawn move output
- Perft visits quiet moves without storing them; mirrored positions share TT entries; parallel perft splits into many more subtrees
- `Game` detects repetition from the move history instead of a hash map

Perft from the initial position only covers openings, so complete games were measured as well.
Same machine, before (v1.1.12) and after, best of repeated runs:

| Workload | Before | After | Speedup |
|----------|-------:|------:|--------:|
| 500 random games (`Game`: status, actions, make_move) | 3.28 ms | 1.80 ms | 1.8x |
| 100 self-play games with 1-ply lookahead | 27.1 ms | 17.3 ms | 1.6x |
| Generate moves, >22 pieces | 4.96 ms | 2.29 ms | 2.2x |
| Generate moves, 11-22 pieces | 1.12 ms | 0.67 ms | 1.7x |
| Generate moves, <=10 pieces | 0.42 ms | 0.34 ms | 1.2x |
| `perft(7)` | 34.1 ms | 12.2 ms | 2.8x |
| `perft_tt(8, 64)` | 70.4 ms | 14.4 ms | 4.9x |
| `perft_parallel(10, 256)`, 24 threads | 385 ms | 79 ms | 4.9x |

## v1.0.0 — 365M nodes/sec (32.3 ms)
- Perft optimizations: scratch buffers, bulk counting, ray masks, `count_actions()`
- Production-ready release

## v0.9.0 — 116M nodes/sec (101.9 ms)
- Full architecture rewrite

## v0.8.0 — 94M nodes/sec (126.0 ms)
- Remove redundant occupied checks
- `Option` → sentinel for `capture_index`
- `#[inline(always)]` on `gen_inner_fast`
- Enable LTO + `codegen-units=1`

## v0.7.0 — 90M nodes/sec (130.8 ms)
- Algorithmic optimizations: bulk capture detection
- Inline max length tracking
- Remove `status()` check in perft

## v0.6.0 — 70M nodes/sec (169.5 ms)
- Replace `Option<Action>` with sentinel value
- Pre-allocate `Vec`
- `#[inline(always)]` on hot paths

## v0.5.0 — 45M nodes/sec (262.4 ms)
- Const generics for `generate_king_captures_at::gen_inner`
- Precompute pawn move positions
- Const generics throughout action generation

## v0.4.0 — 39M nodes/sec (300.0 ms)
- Add turn to `Board`, team to `Action`
- Use transmute for `Square` to `u8` conversion
- Bug fix: king chained capture

## v0.3.0 — 33M nodes/sec (358.9 ms)
- `#[repr(u8)]` on `GameStatus`
- Remove needless variables

## v0.2.0 — 30M nodes/sec (389.4 ms)
- Bitboard implementation (14x speedup from v0.1)

## v0.1.0 — 2.1M nodes/sec (5.7 s)
- `#[repr(u8)]` on `Square`/`Team` enums
- `debug_assert!` instead of `assert!`
- While loop instead of range iteration

## v0.0.1 — 1.7M nodes/sec (6.9 s)
- Original implementation
