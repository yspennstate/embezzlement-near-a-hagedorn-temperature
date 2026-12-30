# Embezzlement of entanglement near a Hagedorn temperature

Paper: [main.pdf](main.pdf)

main.tex, main.pdf: the paper. hag.py: the error for every spectrum used (model spectra, primon gases, lattices, Yang-Mills).

    python selftest.py      # checks against closed values
    python figures.py       # all 32 figures into figs/

Needs numpy, scipy, matplotlib. figures.py takes a few minutes.

`check_bound.py` tests the general bound of Theorem 3 on random catalysts, the Cantor gas and prints the limits quoted
in Section 5; its output is `check_bound.out`.
