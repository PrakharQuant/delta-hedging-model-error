# Model Error in Delta Hedging

**Thesis.** Model error in delta hedging is the P&L cost of using a wrong model, and it does not disappear with more frequent trading.

Made By Prakhar Gupta  
[![Gmail](https://img.shields.io/badge/Gmail-bestofprakhar%40gmail.com-D14836?style=flat&logo=gmail&logoColor=white)](mailto:bestofprakhar@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Prakhar%20Gupta-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/prakhar-gupta-5b7250372/)
[![Twitter](https://img.shields.io/badge/Twitter-PrakharQuant-1DA1F2?style=flat&logo=twitter&logoColor=white)](https://twitter.com/PrakharQuant)

---

## GitHub Pages site

A polished research-note page lives in `docs/index.html`.

**Enable it (one-time):**
1. Go to the repository **Settings → Pages**
2. Under **Build and deployment → Source**, choose **Deploy from a branch**
3. Select branch **main** and folder **/docs**
4. Click **Save**

After a minute the site will be available at:  
**https://prakharquant.github.io/delta-hedging-model-error/**

(You can also view the raw page now at [docs/index.html](docs/index.html).)

---

## Abstract

We quantify the hedging P&L loss that arises solely from using a misspecified pricing model when delta-hedging a short European call. Paths are generated under a true Heston stochastic-volatility process. On the same paths we compare three delta rules—correct Heston delta, Black–Scholes delta with constant volatility, and a naïve 50 % hedge—across a range of rebalancing frequencies. The correct-model hedge converges toward zero residual error as rebalancing becomes finer, while the misspecified deltas retain a non-vanishing residual (model error). This residual appears as both a location shift and a persistent variance that cannot be removed by trading more frequently.

## Method

**Data-generating process.** Asset paths follow the Heston model
\[
dS_t = r S_t\,dt + \sqrt{v_t} S_t\,dW_t^S,\qquad
dv_t = \kappa(\theta-v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v
\]
with correlation \(\rho\). Paths are simulated by Euler–Maruyama with variance reflection at zero. All random seeds are fixed.

**Option and premium.** We hedge a short European call struck at the money. The initial premium is the true Heston price (semi-analytical via the characteristic function). The same premium is used for every delta rule so that differences isolate the effect of the hedge ratio.

**Delta rules (same paths, same rebalancing schedule):**
1. **Correct-model delta** – Heston delta obtained by finite difference of the Heston price. Only discretisation error remains.
2. **Misspecified Black–Scholes delta** – constant volatility equal to \(\sqrt{\theta}\). Introduces model error from wrong volatility dynamics.
3. **Naïve delta** – constant 0.5 hedge, illustrating the scale of the problem.

**Rebalancing.** Cash account accrues at rate \(r\). Rebalancing intervals range from daily (252/year) to quarterly (4/year). Terminal hedging error = portfolio value at maturity − option payoff.

**Metrics.** Mean, standard deviation, 95 % VaR and 95 % CVaR of the error distribution. Model error is the difference between the correct-model and misspecified distributions at fixed frequency. Convergence is examined by the log-log slope of error standard deviation versus rebalances per year.

## Results

![Error distributions](results/fig1_error_histogram.png)

*Figure 1. Terminal hedging-error densities under daily rebalancing. The correct Heston delta is centred near zero with modest dispersion; the misspecified BS and naïve rules show clear location and scale shifts.*

![CVaR comparison](results/fig2_cvar_bars.png)

*Figure 2. 95 % CVaR of hedging loss (daily rebalancing). The gap between the green (correct) bar and the red (misspecified) bar is pure model error; the grey bar shows the naïve benchmark.*

![Convergence](results/fig3_convergence.png)

*Figure 3. Log-log plot of error standard deviation versus rebalancing frequency. Solid lines are simulated; dashed lines are ordinary least-squares fits. The correct-model slope is close to the classic \(-\frac12\) discretisation rate, while the misspecified rules exhibit a flatter slope or a positive intercept, confirming that model error does not vanish.*

| Rule              | Freq | Mean   | Std    | 95% VaR | 95% CVaR |
|-------------------|------|--------|--------|---------|----------|
| Correct (Heston)  | 252  | ~0     | small  | small   | small    |
| Misspecified (BS) | 252  | shifted| larger | larger  | larger   |
| Naïve (50 %)      | 252  | large  | large  | large   | large    |
| …                 | …    | …      | …      | …       | …        |

*(Exact numbers are produced by `scripts/run_experiment.py` and stored in `results/experiment_results.json`.)*

## Interpretation

When the hedge ratio is computed from the true model, residual error is pure discretisation error and converges to zero as the rebalancing interval tends to zero (log-log slope near \(-1/2\)). When the delta is taken from a misspecified model, an additional residual remains even in the continuous-trading limit. This model error is a bias (wrong average hedge ratio) and/or a variance inflation (failure to track the true stochastic volatility) that cannot be diversified away by trading more frequently. The naïve constant-delta rule simply illustrates the magnitude of the problem when the model is badly wrong.

## Limitations

Transaction costs and bid–ask spreads are ignored so that model error can be isolated. In the simulation the true model is known; in practice it must be estimated, adding a further layer of uncertainty. The Euler scheme and finite-difference delta introduce small numerical errors that are controlled by the tests.

## Reproduce

```bash
pip install -r requirements.txt
pytest
python scripts/run_experiment.py
python scripts/make_figures.py
```

All random seeds are hard-coded. Results and figures are written to the `results/` directory. After generating figures, copy the PNGs into `docs/` (or update image paths in `docs/index.html`) so they appear on the Pages site.
