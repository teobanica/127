# Collapse remnants in an attractive strontium gas

The ten programs reproduce the numerical illustrations and test the formulas on simulated or prescribed laws. They use no external datasets. The manuscript includes its own figures and can be compiled separately.

## Running the checks

From the extracted code directory, use Python 3 and the following commands. The tested versions are Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0.

```sh
python3 -m pip install numpy scipy mpmath
python3 run_all.py
python3 -B figures.py > coordinates.txt
```

The runner checks exit status and figure labels. Each program can also be run separately. Random tests use fixed seeds. Last digits may vary slightly across platforms.

| Program | Calculation |
| --- | --- |
| stationary.py | Two models giving the same stationary histogram |
| convex.py | Least stationary law at fixed mean for random step speeds |
| bounds.py | Skewness bounds, convex order and minimal spread |
| thresholds.py | Random thresholds, the variance identity and power laws |
| prescribed.py | Prescribed-time counts and harmonic damping |
| inversion.py | Recovery from mean residual time and the affine mean count |
| samemeans.py | Two cycle laws with equal mean count traces |
| stability.py | Continuous and grid error bounds |
| extensions.py | Speed contrast, interval criterion, residual moments, clock, analytic counterexample and sharpness |
| figures.py | Ten scaled TikZ coordinate lists |

The labels BM, BZ and BP denote the minimal spread for speeds n⁻¹, 1 and n. SA and SB give the standard deviations, MA and MB the means, for unit mean cycle lengths with relative standard deviations 0.1 and 0.25. For uniform lengths, the renewal sum is finite at each delay. The program evaluates the shifted Irwin–Hall formulas at 65 decimal digits before plotting. The values at delay 8 and the limiting means are printed separately on standard error.

DA and DB show the two pieces of the signed density perturbation in samemeans.py. GD gives the mean residual difference on the midpoint grid. The example uses a uniform component and two atoms. The smooth-density example in extensions.py separately checks the analytic construction. The Gaussian minimum can underflow in machine arithmetic, so the positivity argument for that example is given in the paper.
