# What inherited harness edits are worth after a setting change

A synthetic toy that sweeps how strongly an edit's source and target effects are related, and shows when a kept source harness helps or hurts on the target, and how far measured source gains overstate true source effects under evaluation noise.

Inspired by Yu et al., Self-Improvement Memory Enables Continual Recursive Self-Improvement (arXiv:2611.18856). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/inherited-edit-transfer-toy-8856/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Target effect at rho 0, low noise (points) | -3.458 |
| Target effect at rho 0.5, low noise (points) | 3.618 |
| Target effect at rho 1, low noise (points) | 10.69 |
| Target effect at rho 0, high noise (points) | -3.773 |
| Target effect at rho 1, high noise (points) | 3.367 |
| True source effect of kept edits, low noise (points) | 10.69 |
| Measured source gain, low noise (points) | 14.121 |
| True source effect of kept edits, high noise (points) | 3.367 |
| Measured source gain, high noise (points) | 31.566 |
| Share of kept edits hurting target, rho 0, low noise | 0.578 |
| Break-even correlation, low noise (simulated) | 0.244 |
| Break-even correlation, high noise (simulated) | 0.533 |

- In this toy run, noisy source measurements overstated what the kept edits really did. With low source noise (sd 0.5), the kept edits had a true source effect of 10.690 score points but a measured gain of 14.121. With high source noise (sd 2.0), the true source effect was 3.367 but the measured gain was 31.566.
- When source and target effects were unrelated (rho 0), the kept harness hurt the target: -3.458 points at low noise and -3.773 at high noise. At low noise, a share of 0.578 of the kept edits hurt the target.
- The simulated break-even correlation, where the kept harness stopped hurting the target, was 0.244 at low noise and 0.533 at high noise.
- At rho 0.5, the kept harness was worth 3.618 points on the target at low noise but -0.232 at high noise.
- The simulated points stayed close to the closed-form curves, with the largest gap at 0.075 points.

## Limits

- This is a toy illustration on synthetic data the code generates. It uses no real harness, benchmark or data from the paper.
- The setup is very simple: each edit is measured once, edits do not interact, effects are normally distributed, and there are only two noise levels from one set of random draws.
- It is not a test of the paper's method and makes no claim about any published result.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
