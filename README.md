# Kish: a Turkish draughts (Dama) engine for Rust and Python

[![Crates.io](https://img.shields.io/crates/v/kish.svg)](https://crates.io/crates/kish)
[![PyPI](https://img.shields.io/pypi/v/kish.svg)](https://pypi.org/project/kish/)
[![Documentation](https://docs.rs/kish/badge.svg)](https://docs.rs/kish)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A fast engine for Turkish draughts, also called Dama or Turkish checkers. It generates legal moves and knows when a game is won or drawn. Written in Rust, with Python bindings. One core searches about 900 million positions per second.

You can [play against an AI built on it](https://kish.malali.me/) in your browser.

```bash
cargo add kish      # Rust
pip install kish    # Python
```

```python
import kish

game = kish.Game()
for action in game.actions():
    print(action.notation())  # a3-a4, b3-b4, ...
game.make_move(game.actions()[0])
```

Rust example [below](#quick-start). More Python in the [Python guide](kish-py/PYPI_README.md).

## The game

Unlike most checkers variants, pieces move straight instead of diagonally. Captures are mandatory, and you have to take the most pieces you can. The full rules and their sources are in [RULES.md](RULES.md).

```
   A B C D E F G H
8  . . . . . . . .  8   <- Black promotes here
7  b b b b b b b b  7
6  b b b b b b b b  6
5  . . . . . . . .  5
4  . . . . . . . .  4
3  w w w w w w w w  3
2  w w w w w w w w  2
1  . . . . . . . .  1   <- White promotes here
   A B C D E F G H
```

## Quick Start

```rust
use kish::{Game, GameStatus};

fn main() {
    let mut game = Game::new();

    // Game loop
    while !game.status().is_over() {
        let actions = game.actions();

        // Pick a move (here: first legal move)
        if let Some(action) = actions.first() {
            game.make_move(action);
        }
    }

    match game.status() {
        GameStatus::Won(team) => println!("{} wins!", team),
        GameStatus::Draw => println!("Draw!"),
        _ => {}
    }
}
```

## Examples

In [`examples/`](examples/):

- `basic_game.rs` - Play a game
- `custom_position.rs` - Set up a position
- `game_with_history.rs` - Undo and move history
- `perft.rs` - Run perft

Run an example with:

```bash
cargo run --example basic_game
```

## API Reference

### Core Types

| Type | Description |
|------|-------------|
| [`Board`](https://docs.rs/kish/latest/kish/struct.Board.html) | Position and side to move, for search |
| [`Game`](https://docs.rs/kish/latest/kish/struct.Game.html) | Board plus history, undo and draw rules |
| [`Action`](https://docs.rs/kish/latest/kish/struct.Action.html) | Compact move (XOR delta representation) |
| [`ActionPath`](https://docs.rs/kish/latest/kish/struct.ActionPath.html) | Move with full path for notation |
| [`Square`](https://docs.rs/kish/latest/kish/enum.Square.html) | Board square (A1-H8) |
| [`Team`](https://docs.rs/kish/latest/kish/enum.Team.html) | White or Black |
| [`GameStatus`](https://docs.rs/kish/latest/kish/enum.GameStatus.html) | InProgress, Draw, or Won |

### Board vs Game

| Use Case | Type |
|----------|------|
| AI search (alpha-beta, MCTS) | `Board` |
| Perft testing | `Board` |
| High-speed simulations | `Board` |
| Full games with draw detection | `Game` |
| Undo | `Game` |

### Move Notation

```rust
use kish::{ActionPath, Square};

// Simple move: e3-e4
let mv = ActionPath::new_move(Square::E3, Square::E4, false);

// Capture: d4xd6
let cap = ActionPath::new_capture(Square::D4, &[Square::D6], false);

// Multi-capture: b3xd3xd5
let multi = ActionPath::new_capture(Square::B3, &[Square::D3, Square::D5], false);

// Promotion: c7-c8=K
let promo = ActionPath::new_move(Square::C7, Square::C8, true);

println!("{}", promo.to_notation()); // "c7-c8=K"
```

## Performance

Measured on a Ryzen 9 3900X with `RUSTFLAGS="-C target-cpu=native"`. [PERFORMANCE.md](PERFORMANCE.md) has the history.

### Perft (Move Generation)

| Depth | Nodes | Time | Nodes/sec |
|-------|------:|-----:|----------:|
| 5 | 85,090 | 82 µs | 1,040M |
| 6 | 931,312 | 1.0 ms | 923M |
| 7 | 10,782,308 | 11.8 ms | 913M |

### Scenario Benchmarks

| Position | Depth | Time |
|----------|------:|-----:|
| Initial (pawns) | 6 | 1.0 ms |
| King endgame (4v4) | 6 | 7.2 ms |
| Mixed midgame | 6 | 1.5 ms |
| Capture-heavy | 6 | 46 µs |
| King chains | 8 | 8.0 ms |

### Micro-operations

| Operation | Time |
|-----------|-----:|
| Generate moves (initial) | 37 ns |
| Generate moves (midgame) | 34 ns |
| Apply action | 2.0 ns |
| Board rotation | 1.7 ns |
| Check status | 1.1 ns |

To run them:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench
```

## Rules Summary

### Movement
- **Men**: Forward and sideways (not backward), one square
- **Kings**: All four orthogonal directions, any distance (flying kings)

### Capturing
- Captures are **mandatory** when available
- Must choose the path that captures the **maximum pieces**
- No 180° turns during multi-capture sequences
- Captured pieces are removed **immediately**

### Promotion
- Men promote to kings on the opponent's back row
- During multi-capture: continues as man, promotes at end

### Draw Conditions
- One piece each, unless the last piece can be captured immediately
- Threefold repetition (same position 3 times)
- 100 plies (50 moves) without capture (insufficient progress)

## Python

The [Python guide](kish-py/PYPI_README.md) covers the bindings, including bitboard access for machine learning.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and release instructions.

## License

Apache 2.0 - see [LICENSE](LICENSE) for details.
