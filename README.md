# energy-converses-noisy-analog-cascades

Companion code for the letter **"Energy Converses for Depth in Noisy Analog Computation"** (Emir Husain).

The letter proves a lower bound on the total energy needed to carry one bit through `L` noisy analog stages with a given error probability, the exact optimum for affine relays, and a design rule for spacing hard decisions. This repository holds the scripts that check those statements numerically and regenerate the figure. The checks are consistency tests, not proofs.

## Setup

Python 3.9 or newer.

```
pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11. All random draws use fixed seeds. Noise level is `sigma = 1`, so energies are in units of `sigma^2`.

## Scripts

| Script | What it checks | Runtime |
|---|---|---|
| `verify_all.py` | Lemma 1 (400 random discrete pairs, extremal pair); Theorem 1 (random and optimized relay chains, 2000 decode-and-forward chains, positive-part fix); Proposition 1 (ratio `1/theta`); Theorem 2 on 1333 random linear chains and the geometric schedule; Table I values; Proposition 2 (hybrid design, Table II) | about 30 s |
| `verify_extra.py` | Remark 1 (shared-randomness duty cycling, three-level relay with private randomness); the Section V design rule against the continuous minimizer; Theorem 2 on 1287 affine chains with biases and off-center first stages | about 20 s |
| `verify_nonsquare.py` | Theorem 2(a) and (b) on 3000 random non-square affine chains (2 to 5 stages, widths 1 to 4, off-center first stage allowed) | under 1 s |
| `make_fig_scaling_spl.py` | Regenerates Fig. 2 (`fig_scaling_spl.pdf` and `.png`) in the current directory | a few seconds |

Run each from this folder, for example:

```
python3 verify_all.py
python3 verify_extra.py
python3 verify_nonsquare.py
python3 make_fig_scaling_spl.py
```

## Expected output (key lines)

```
[L1] random pairs: 400 tests, violations=0, max(TV-bound)=5.15e-13
[L1] extremal pair: TV=0.673096  bound=0.673096
  random-relay sweep: 300 chains, violations of iterated-F bound = 0
  1333 chains, violations of new bound=0, max bound/energy = 1.000000 (<=1 required)
  affine chains tested: 1287; violations of (a): 0; of (b): 0; max bound/energy = 0.999994
3000 chains, violations 0 max bound/energy 1.0000000000000004
```

The last value exceeds 1 only by floating-point rounding (4e-16) on trivial chains.

Scaling table (`verify_all.py`, `epsilon = 0.01`, units of `sigma^2`):

| L | converse | decode-and-forward | affine (exact) | affine / decode-and-forward |
|---|---|---|---|---|
| 10 | 93.4 | 95.3 | 584.8 | 6.1 |
| 100 | 1353.6 | 1381.2 | 58927.7 | 42.7 |
| 1000 | 17806.7 | 18170.1 | 5897271.6 | 324.6 |
| 10000 | 221241.6 | 225756.7 | 589772156.6 | 2612.4 |

## Notes

- The three-level relay numbers in Remark 1 come from a numerical search over `(c, tau, q)`. They are upper-bound certificates on the optimum, not proved optima.
- The convexity step that would extend Theorem 1 to shared randomness is checked only numerically and is not claimed in the letter.
