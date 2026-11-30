# Research landscape: what each APEX component uses, what the field uses, and where to look next

Written 30 November 2026 as a literature lookup only. Nothing here has been
implemented or tested. Each section covers what APEX does now, what research
and industry use, the gaps in APEX that this suggests, and candidate research
directions. The directions are hypotheses to test with
`scripts/compare_features.py`-style walk-forward comparisons, not findings.

The sources were found by web search. Most were read only as abstracts and
search snippets, so check each paper before you rely on it. Several arXiv IDs
are from 2026 and are marked *(unverified)*.

---

## 1. Race finish-order model (`apex.models.plackett_luce`, `race_order`)

**APEX now:** a blend of linear Plackett-Luce and gradient-boosted trees, both
trained on an exploded-logit loss (weights 1 / 0.5 / 0.25 for P1-P3). Races
are weighted with a 60-race half-life. The model is refitted before every
race. Form features use 3-race and 10-race exponential decay.

**Field:**
- Plackett-Luce, also called rank-ordered logit, is the standard model for F1
  finishing orders. Henderson & Kirrane (2018) compare truncated and
  time-weighted PL variants on 2010-13 F1 forecasting. This is very close to
  what APEX already does.
- **Reverse / Extended Plackett-Luce** models the order from last place up.
  One paper reports a better fit than standard PL on 2018-19 F1 finishing
  orders.
- **Bayesian multilevel ROL** (van Kesteren & Bergkamp, JQAS 2023) splits
  ability into long-run driver skill, seasonal driver form, long-run
  constructor advantage and seasonal constructor form. Driver and constructor
  effects together explain about 88% of the variance in results.
- **Dynamic / state-space PL:** in Glickman & Hennessy (2015), strengths
  follow a Gaussian random walk. Holý & Zouhar use a score-driven (GAS) PL
  with mean-reverting strengths. There is also a 2026 Bayesian state-space F1
  model with separate driver and constructor random walks *(unverified,
  arXiv 2608.04629)*.
- **Learning to rank:** PL-loss gradient boosting (PLRank) has the same cost
  as LambdaMART. LambdaMART optimises nDCG heuristically rather than a
  likelihood. I found no head-to-head comparison of the two on sports data.

**Gaps in APEX:**
- The 60-race half-life and the 3- and 10-race form windows are fixed, hand-set
  decay rates. A state-space model would learn how fast strength drifts, and
  could let that rate change at regulation resets such as 2022 and 2026.
- Driver and car are not separated explicitly. Team-mate gaps are only one
  feature. This matters most when a driver changes team or a new car arrives.
- There is no parameter uncertainty. Point-estimate strengths combined with a
  temperature are not the same as a posterior predictive. Posterior
  uncertainty matters most for early-season and new-team cases.
- The exploded-logit weights (1 / 0.5 / 0.25) are hand-set.

**Candidate research:**
1. A dynamic Bayesian PL or ROL model with driver and constructor random-walk
   states, and higher state variance at regulation changes. Compare log loss
   against the current blend.
2. Reverse or extended PL. The midfield and back of the grid may follow a
   different process, such as retirements and lapped cars.
3. Learn the stage weights or the half-life, or tune them by walk-forward
   comparison rather than fixing them.

## 2. Probability calibration (`apex.models.calibration`)

**APEX now:** a single temperature, fitted on earlier out-of-sample races and
shrunk towards 1, plus a separate temperature for places behind the winner.

**Field:** Dirichlet calibration (Kull et al., NeurIPS 2019) generalises
temperature scaling to a full linear map, so it can correct class-specific
biases. Temperature scaling is a special case of it.

**Gap:** `RACE_MODEL_REPORT.md` shows podium probabilities are less well
calibrated. Drivers given 15-50% reached the podium more often than
predicted. In the 35-50% win band, the observed rate was 55% against 42.5%
predicted. One scalar cannot fix bias that differs by band or position.

**Candidate research:** temperatures that depend on position or rank, or a
low-parameter Dirichlet-style map on PL log-strengths. With about 130 races
the data is small, so heavy regularisation would be needed.

## 3. Benchmarks and evaluation (`apex.evaluation`, `scripts/evaluate_race_model.py`)

**APEX now:** baselines are the pole-sitter and a grid-only PL model.
Walk-forward evaluation with bootstrap intervals.

**Field:** in most sports, betting odds are the hardest benchmark. Bookmaker
odds are mostly unbiased in aggregate, but they show favourite-longshot bias.
Two papers describe how to test against odds: arXiv 2604.17194
*(unverified)* proposes ways to use odds as a benchmark, and UCD WP24/03 finds
normalised-probability regressions more reliable than inverse-odds ones. I
found no published study that tests F1 win markets against a model.

**Gap:** the claim that the model beats the pole-sitter is not statistically
established (95% interval -2.3 to +12.8 points). Beating grid-only is a low
bar compared with the market.

**Candidate research:** collect historical closing win odds for 2021-2026,
de-vig them into probabilities, and compare log loss with a paired bootstrap.
Also test whether blending model and market improves on either alone. This
looks like an open gap in the F1 literature.

## 4. Lap-pace model (`apex.models.pace`, `features.lap_features`)

**APEX now:** a LightGBM model predicts the change from the previous clean lap
and adds split-conformal 90% intervals, calibrated on held-out sessions.

**Field:** split conformal coverage assumes the data are exchangeable, and lap
sequences are not: they are autocorrelated and the track evolves.
- **Weighted conformal (NexCP, Barber et al.)** places more weight on recent
  calibration scores.
- **Adaptive conformal inference (Gibbs & Candès)** adjusts the coverage level
  online as the distribution shifts.
- **KOWCPI** learns data-driven weights. arXiv 2511.13608 is a review of these
  methods.

**Gap:** the intervals are calibrated per session, but within a stint
conditions drift: fuel burns off, rubber builds up, temperature changes.
Coverage may hold on average while failing in the tails or late in a stint.

**Candidate research:** report coverage by stint phase, track and compound
first. If it fails, try ACI or recency-weighted conformal.

## 5. Tyre degradation (`models.degradation`, `features.tyre_degradation`, `strategy.pace_model`)

**APEX now:** a robust linear slope per stint, with one MAD outlier pass and
at least 8 laps. Degradation by compound can be linear or quadratic. The
parametric strategy model uses fixed default rates (SOFT 0.09, MEDIUM 0.055,
HARD 0.032 s/lap).

**Field:**
- **Bayesian state-space degradation** (Cappello & Hoegh, arXiv 2512.00640,
  Nov 2025) uses FastF1 data. Tyre pace is a latent state, pit stops reset it,
  fuel enters as a covariate, and the observation errors follow a skewed-t
  distribution. It beats ARIMA. It found that compound-specific rates were
  not statistically distinct. The authors say no earlier work applied
  state-space models to F1 degradation.
- **Fuel-tyre confounding:** in a causal F1 paper *(unverified, arXiv
  2608.03192)*, tyre age on its own flipped the sign of the degradation
  coefficient because it absorbed the fuel effect, so the authors added lap
  number as a regressor. The Pitwall paper *(unverified, arXiv 2607.06495)*
  says the same: raw slopes mix tyre wear, fuel burn-off and track evolution.
- **Physics:** thermal tyre-wear models coupled with optimal control
  (Tremlett et al., Vehicle System Dynamics 2016, "Optimal tyre usage for a
  Formula One car"). I found no published statistical model of the "cliff",
  only descriptive definitions.

**Gaps in APEX:**
- A linear slope cannot represent warm-up or a cliff.
- Fitting each stint independently does not share information across stints,
  drivers or circuits.
- The fuel and track-evolution terms are confounded with tyre age, because
  fuel load is itself just linear in lap number.
- The strategy model's degradation rates are defaults, not fitted per circuit.

**Candidate research:**
1. A hierarchical state-space or Kalman degradation model, with partial
   pooling over compound, circuit and driver, and with fuel and track
   evolution as separate terms.
2. A piecewise or changepoint model for the cliff.
3. Identify fuel separately from tyre age, using laps after a tyre change at
   the same fuel load, and stints of different lengths.

## 6. Fuel correction (`features.fuel`)

**APEX now:** 0.032 s/kg, linear burn from an assumed starting load.

**Field:** Autosport gives a rule of thumb of 0.3-0.4 s per 10 kg, about
0.03-0.04 s/kg, depending on the circuit. Engineers quoted on forums give a
wider range of 0.033-0.13 s/kg. FastF1 has no fuel data. Published
state-space work assumes the load too: Cappello & Hoegh assume 110 kg falling
linearly to zero.

**Gap:** the value is plausible but the same for every circuit. Burn is not
linear in practice, because of lift-and-coast and safety-car laps. The 2026
energy rules (below) also change fuel use.

**Candidate research:** make the sensitivity depend on the circuit, for
example scaled by lap length or the share of the lap at full throttle. Treat
it as uncertain and propagate it, for example with a prior range of 0.025 to
0.045, rather than a fixed constant.

## 7. Strategy simulator (`apex.strategy.race_simulator`)

**APEX now:** a Monte Carlo simulation for one car, with common random
numbers and a grid of candidate strategies (at most 2 stops). There is no
traffic and no opponent behaviour.

**Field:**
- **TUM race simulation** (Heilmeier et al., Applied Sciences 2020). Lap time
  is a base pace plus sub-models for grid start, pit stops, overtaking, flags
  and safety cars. Safety cars are modelled with a "ghost car".
- **Virtual Strategy Engineer:** neural networks for when to pit and which
  compound, trained on 2014-19 timing data. A reinforcement-learning version
  uses a deep Q-network (open-source `racesim`).
- **Reinforcement learning:** RSRL (Imperial, arXiv 2501.04068). arXiv
  2512.21570 combines a mixed-integer nonlinear program with RL, including
  energy allocation. arXiv 2602.23056 is a multi-agent RL paper. An MCTS
  approach with temporal-difference backups was presented at PRL 2021.
- **Overtaking:** the Pitwall paper *(unverified)* models pass probability as
  a logistic function of the pace gap, tyre age and a circuit offset, with a
  base rate of about 3% per battle-lap. Canopy defines overtaking difficulty
  as the pace gap that gives a 20% chance of a pass per lap.

**Gaps in APEX:**
- With no traffic or overtaking, undercut and overcut cannot be valued, and
  that is most of real strategy.
- There are no opponents, so the simulator plays against itself.
- The search is a grid, not adaptive.

**Candidate research:**
1. Simulate the whole field, with a logistic overtaking model fitted to
   FastF1 position changes and a penalty for the gap to the car ahead.
2. Opponent strategies sampled from historical behaviour, or a
   VSE-style learned policy.
3. Decisions conditional on safety cars: pit or stay out under SC or VSC.

## 8. Safety-car hazard (`apex.models.safety_hazard`)

**APEX now:** an empirical per-lap rate of safety-car starts from prior races,
optionally for one circuit. Samples the first SC lap only.

**Field:**
- **McLaren's practice:** start from each circuit's history, weight causes
  differently (debris and collisions count for more than passing weather),
  and model a VSC turning into a full SC as a separate path.
- **First-lap incidents:** a Dartmouth regression study finds that rain,
  street circuits and race format drive them.
- **Survival framing:** a hazard rate that depends on covariates. I found no
  F1 paper that fits a Cox-type model.

**Gaps:**
- Only the first SC is sampled, and VSC is not separated from SC.
- Per-circuit lap estimates are sparse and noisy, with no pooling.
- No covariates: rain, street circuit, field spread.

**Candidate research:** a discrete-time hazard model with lap-1 and late-race
effects, a circuit random effect and weather covariates, allowing several
events and the VSC→SC transition. This looks open in the published
literature.

## 9. Championship simulation (`apex.models.championship`)

**APEX now:** samples a complete PL finishing order for every remaining race,
applies countback, and adds a form-drift term for long horizons.

**Field:** the same structure as FiveThirtyEight-style season simulations,
which add regression to the mean between seasons. A dynamic model (section 1)
would give the drift term a fitted basis instead of a hand-set one.

**Gap:** the drift is hand-set, and the season is not simulated with
correlation. In reality, a car upgrade shifts a team's strength for several
races at once.

**Candidate research:** simulate future strengths as random-walk paths from
the state-space model in section 1, instead of drawing each race
independently.

## 10. Aero surrogate and CFD design of experiments (`apex.aero`, `models.aero_surrogate`)

**APEX now:** a Latin hypercube over pitch, ride height and yaw. A Gaussian
process surrogate for Cd and Cl, with extrapolation flags. Candidates are
found by random LHS search. No CFD results are in the repository yet.

**Field:**
- **Multi-fidelity GP / co-kriging:** a scaled low-fidelity model plus a GP
  correction, combining vortex-lattice, RANS and wind-tunnel data (for
  example the NASA CRM databases). For a turbomachinery vane, co-kriging with
  Bayesian infill did better than a multi-fidelity neural network.
- **Multi-fidelity Bayesian optimisation:** expected improvement as the
  acquisition function, so expensive CFD runs are chosen where they help most.
- **Geometric deep learning:** DrivAerNet / DrivAerNet++ (MIT, about 4,000
  morphed car shapes with CFD) with RegDGCNN, R² of about 0.9 for drag.
  NVIDIA's PhysicsNeMo has a MeshGraphNet-based AeroGraphNet, and there are
  transformer surrogates. Error fell 75% as training went from 560 to 2,800
  designs. These methods need thousands of runs, not 20.

**Gaps in APEX:**
- The design set is one-shot LHS with no sequential infill, so CFD runs are
  spent evenly instead of where the optimum is uncertain.
- Cd and Cl are fitted as separate outputs, although they are correlated.
- Only one fidelity level.

**Candidate research:**
1. Sequential Bayesian optimisation, for example expected improvement on the
   lap-time change from the vehicle bridge, under a constrained CFD budget.
2. A multi-output GP (coregionalisation) for Cd and Cl together.
3. A multi-fidelity GP: coarse mesh or short runs as low fidelity, converged
   runs as high fidelity.
4. Deep surrogates (DrivAerNet-style) only once full geometry changes are in
   scope. They are overkill for 3 attitude variables.

## 11. Lap-time bridge (`apex.aero.vehicle_bridge`)

**APEX now:** a quasi-steady point-mass model on a made-up circuit made of
segments.

**Field:** the methods form a ladder. A quasi-steady model on a fixed path
with apex finding is the most common. Next is QSS optimal control on a free
path using g-g maps (Veneri & Massaro 2019). The top is transient
optimal control with a full vehicle model (Perantoni & Limebeer 2014; Limebeer
& Perantoni 2015 for 3D tracks). Tucker et al. (2021) compare QSS with
transient models. A minimum-time racing line can be about 4% faster than a
minimum-curvature line (arXiv 2511.13522). The review to start with is Massaro
& Limebeer (2021), "Minimum-lap-time optimisation and simulation", Vehicle
System Dynamics.

**Gap:** the circuit is not real and the lap time does not depend on the line.
The model is fine for ranking designs, but not for absolute claims. The
README already says this.

**Candidate research:** a QSS model with g-g diagrams on a real circuit
centreline, for example from FastF1 position data, before considering
optimal control.

## 12. Cross-cutting: the 2026 regulation era

The 2026 power unit allows only 4 MJ of usable stored energy, but the MGU-K
can harvest up to 350 kW. Recharge was cut from 8 to 7 MJ mid-season, and
deployment is limited to 250 kW outside key zones. Drivers report harvesting
in corners at the cost of lap time. This changes how degradation, fuel and
overtaking can be modelled from pre-2026 data. Energy deployment adds a
strategy dimension that APEX does not model; arXiv 2512.21570 includes energy
allocation. The lap-pace model already flags 2026 as out-of-domain. The race
model's half-life weighting may adapt too slowly at a regulation reset.

---

## Status (30 November 2026)

| Item | Status |
|---|---|
| 1. Betting-market benchmark | Blocked on data. No public archive of 2021-2025 F1 race-winner odds was found; it would have to be collected or bought. |
| 2. Dynamic Bayesian driver/constructor ratings | Built and tested (`apex.features.dynamic_ratings`). No measurable gain; replacing the form features came closest (-0.019 log loss, interval crossing zero). See `RACE_MODEL_REPORT.md`. |
| 5a. Rank-dependent calibration | Tested. A beta map on the places behind the winner improves podium log loss, confirmed on 2026. Not yet wired into the race model. |
| 3, 4, 5b, 6 | Not started. |

## Suggested research order

Ordered by expected gain relative to effort, as a judgement call:

1. **Betting-market benchmark (section 3).** Cheap, and tells you how much
   headroom the race model has.
2. **Dynamic Bayesian driver/constructor PL (sections 1 and 9).** Tackles the
   hand-set decay, driver/car separation, regulation resets and championship
   drift at once.
3. **Hierarchical state-space degradation with fuel and track evolution
   separated (sections 5 and 6).** Feeds the lap-pace model and strategy.
4. **Whole-field simulation with overtaking and SC/VSC hazard (sections 7
   and 8).** Needed before strategy outputs are meaningful.
5. **Rank-dependent calibration (section 2)** and **conformal coverage audit
   (section 4).** Small, contained pieces.
6. **Sequential and multi-output BO for aero (section 10).** Once CFD runs
   exist.

## Sources

- Henderson & Kirrane, Truncated and time-weighted PL for F1 (Bayesian Analysis 2018): https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.full
- Extended Plackett-Luce, Bayesian inference: https://arxiv.org/pdf/2002.05953
- Hankin, hyper2 (JSS): https://www.jstatsoft.org/article/download/v109i08/4581
- van Kesteren & Bergkamp, Bayesian analysis of F1 results: https://arxiv.org/pdf/2203.08489 , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10660124/
- Glickman & Hennessy, multicompetitor state-space: https://www.glicko.net/research/multicompetitor.pdf
- Yamauchi, dynamic PL for F1: https://soichiroy.github.io/files/misc/dynamic_ranking_single.pdf
- Holý, dynamic ranking (ice hockey): https://ar5iv.labs.arxiv.org/html/2409.05714
- Bayesian state-space F1 driver/constructor *(unverified)*: https://arxiv.org/pdf/2608.04629
- PL in gradient boosting / LTR: https://arxiv.org/pdf/1909.06722.pdf , https://arxiv.org/pdf/2105.00855
- Kull et al., Dirichlet calibration: https://arxiv.org/pdf/1910.12656
- Odds as benchmark *(unverified)*: https://arxiv.org/pdf/2604.17194 ; UCD WP24/03: https://www.ucd.ie/economics/t4media/WP24_03.pdf ; bookmaker efficiency: https://core.ac.uk/download/228131007.pdf
- Conformal beyond exchangeability: https://www.stat.cmu.edu/~ryantibs/papers/nexcp.pdf ; review: https://arxiv.org/pdf/2511.13608 ; KOWCPI: https://arxiv.org/html/2405.16828v3
- Cappello & Hoegh, state-space tyre degradation: https://arxiv.org/pdf/2512.00640
- Dirty-air causal analysis *(unverified)*: https://arxiv.org/pdf/2608.03192
- Pitwall Monte Carlo engine *(unverified)*: https://arxiv.org/pdf/2607.06495
- Optimal tyre usage for an F1 car (VSD 2016): https://ui.adsabs.harvard.edu/abs/2016VSD....54.1448T
- Fuel effect rule of thumb: https://www.autosport.com/f1/news/why-refuelling-wouldnt-improve-f1s-racing-5112531/5112531/ , https://www.the-race.com/formula-1/gary-anderson-how-to-decipher-fuel-loads-in-f1-testing.md
- Heilmeier et al., race simulation & safety car: https://www.mdpi.com/2076-3417/10/12/4229/html ; Virtual Strategy Engineer: https://mdpi.com/2076-3417/10/21/7805 ; thesis: https://mediatum.ub.tum.de/doc/1647512/1647512.pdf
- RL strategy: https://arxiv.org/html/2501.04068v1 , https://arxiv.org/pdf/2512.21570 , https://arxiv.org/html/2602.23056 , https://prl-theworkshop.github.io/prl2021/papers/PRL2021_paper_1.pdf
- AutoF1 (York): https://eprints.whiterose.ac.uk/id/eprint/229478/1/PBRX_F1_IEEE_Conference_Version.pdf
- Canopy overtaking fundamentals: https://simulation.michelin.com/canopy/technical-articles/overtaking-fundamentals-action-packed-2022-f1-season
- McLaren on safety-car calls: https://www.mclaren.com/racing/formula-1/2019/canadian-grand-prix/how-make-right-call-safety-car/
- First-lap incidents (Dartmouth): https://sites.dartmouth.edu/sportsanalytics/2024/01/30/lights-out-and-away-we-go-how-race-factors-and-track-conditions-impact-first-lap-incidents-in-formula-1
- Multi-fidelity GP / BO: https://arxiv.org/pdf/2603.17057v1 , https://ar5iv.arxiv.org/html/1911.05036 , https://export.arxiv.org/pdf/2411.03598
- DrivAerNet / ++: https://arxiv.org/html/2403.08055v2 , https://arxiv.org/pdf/2406.09624 ; AeroGraphNet: https://docs.nvidia.com/physicsnemo/25.08/physicsnemo/examples/cfd/external_aerodynamics/aero_graph_net/README.html
- Minimum-lap-time methods: https://research.unipd.it/bitstream/11577/3297111/2/2019%20-%20A%20free-trajectory%20quasi-steady-state%20optimal-control%20method%20for%20minimum%20lap-time%20of%20race%20vehicles%20-%20MM.pdf , https://arxiv.org/html/2511.13522v1
- 2026 regulations: https://www.formula1.com/en/latest/article/refinements-to-2026-f1-regulations-agreed-by-all-stakeholders.1xA0TRau0DvyId6R7oZjFv.1xA0TRau0DvyId6R7oZjFv.1xA0TRau0DvyId6R7oZjFv , https://www.motorsportmagazine.com/archive/article/may-2026/84/why-f1s-2026-rules-are-forcing-drivers-away-from-the-limit-in-qualifying
