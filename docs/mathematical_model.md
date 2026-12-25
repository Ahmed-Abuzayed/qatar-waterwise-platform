# Mathematical model

This document lists the formulas and assumptions behind the project. Every section names the module that contains the code.

Single meters are measured in liters per hour (L/h) and the district in cubic meters per hour (m³/h). Money is in Qatari
riyals (QAR). **All prices, comfort costs and flexibility values are assumptions.** None of them is an official tariff.

- [1. The simulated year](#1-the-simulated-year)
- [2. Expected use of a meter](#2-expected-use-of-a-meter)
- [3. Forecasts](#3-forecasts)
- [4. Leak and anomaly detection](#4-leak-and-anomaly-detection)
- [5. The scheduling problem](#5-the-scheduling-problem)
- [6. Four ways to run the district](#6-four-ways-to-run-the-district)
- [7. Sharing the gain](#7-sharing-the-gain)
- [8. Plans under uncertainty](#8-plans-under-uncertainty)
- [9. Ranking the recommendations](#9-ranking-the-recommendations)
- [10. Reinforcement learning](#10-reinforcement-learning)
- [References](#references)

## 1. The simulated year

Module: `waterwise.data.generator`

The simulator writes hourly readings for ten meters. The true use of a zone in hour $`t`$ is

```math
u_t = \Big(\sum_{e} N_t \, r_e \, \pi_e(h, d) \, w_t + C_t + I_t\Big) J_t + K_t + B_t + A_t
```

| Symbol | Meaning |
|---|---|
| $`N_t`$ | people present |
| $`r_e`$ | liters per person and hour for end use $`e`$ (for example showers or kitchens) |
| $`\pi_e(h, d)`$ | hourly profile with mean 1. It depends on the hour $`h`$ and the day type $`d`$: workday, weekend or Ramadan |
| $`w_t`$ | extra use on hot days: $`1 + 0.006\,(\bar T_{24} - 27)`$ with the 24-hour mean temperature |
| $`C_t`$ | cooling water, which grows with the temperature above 18 or 20 °C to the power of 1.08 and is higher in dry air |
| $`I_t`$, $`K_t`$ | irrigation and cleaning, following their schedules |
| $`J_t`$ | random variation: autocorrelated hourly noise times a random factor per day |
| $`B_t`$ | small constant background flow |
| $`A_t`$ | abnormal flow of the simulated problems (leaks, valves, wrong irrigation) |

The meter rounds $`u_t`$ to 10 liters. Sensor faults and 0.2% random gaps are added afterwards. The mean temperature of each month
follows published normals for Doha. Everything else is synthetic.

The simulator is richer than the models that analyze its output. The two still share the same idea of how a building works, so
results on real meters will be worse.

## 2. Expected use of a meter

Module: `waterwise.explainability.demand_model`

Detection, explanations and what-if questions all use one additive model per meter:

```math
\hat u_t = b_0 + n_t \, a_{h,d} + n_t \, s_{h,d} \, \omega_t \, b_1 + c_t \, (b_2 + b_3 \, \delta_t) + k_t \, b_4 + i_t \, b_5 ,
\qquad \text{all coefficients} \ge 0
```

| Symbol | Meaning |
|---|---|
| $`n_t`$ | people divided by the 95th percentile of occupancy |
| $`a_{h,d}`$ | hourly rate for each hour of the day and day type |
| $`s_{h,d}`$ | shape of the hot-weather effect, proportional to $`a_{h,d}`$ |
| $`\omega_t`$ | $`\max(\bar T_{24} - 15, 0) / 20`$ |
| $`c_t`$ | cooling degrees $`\max(T_t - 20, 0) / 15`$, with separate coefficients for 09:00 to 22:59 and for the other hours |
| $`\delta_t`$ | dryness of the air, $`1 - RH_t / 100`$, during operating hours |
| $`k_t`$, $`i_t`$ | 1 while cleaning or irrigation is scheduled |

**Fit.** Weighted least squares with non-negative coefficients (NNLS). Three details keep it stable:

- Old data counts less. The weight halves every 75 days.
- Outliers count less. An hour with a standardized residual $`r`$ gets the Huber weight $`\min(1, 1.5/|r|)`$, updated in four passes.
- A small penalty keeps neighboring hourly rates similar. The hot-weather effect is capped at 15% extra use.

**Normal scatter.** Busy hours vary more than quiet ones. The scatter is $`\sigma_t = \sigma_0 + \sigma_1 \hat u_t`$, fitted to the
median absolute deviation in ten bins of similar use.

**Where does the water go?** Every term belongs to an end use, so the fitted terms add up to a decomposition. One meter cannot
separate restrooms from kitchens. That split uses assumed shares:

| Zone | Assumed split of the use by people |
|---|---|
| Apartments | 50% indoor, 28% restrooms, 22% kitchens |
| Hotel podium | 62% kitchens, 38% restrooms |
| School | 78% restrooms, 22% kitchens |
| Mall | 60% restrooms, 40% kitchens |

Constant flow counts as "unknown or unmetered". On the cooling-plant meter it counts as cooling.

**Why did use change?** For two periods, the difference of each term is the contribution of that driver. The rest is "unexplained".
The parts always add up to the measured change.

## 3. Forecasts

Modules: `waterwise.forecasting.features`, `models`, `backtest` and `intervals`

The horizons are 1, 24 and 168 hours. A forecast for hour $`t`$ only uses readings up to $`t - H`$.

**Inputs:** lagged use, same-hour averages, recent daily and weekly level, calendar, announced events, planned irrigation and cleaning,
expected occupancy and expected weather. Expected occupancy is the average of the same hour of the week in the last four weeks. Expected
weather is the average of the last three days, not a weather forecast. The building type is not a separate input: the regression has one
model per meter, and the boosting model gets the meter as a category.

| Model | Description |
|---|---|
| Seasonal naive | same hour one week earlier |
| Moving average | mean of the same hour on the last seven available days |
| Linear regression | ridge regression ($`\alpha = 10`$), one model per meter |
| Gradient boosting | one `HistGradientBoostingRegressor` for all meters, with use divided by the mean of the meter |
| Average | mean of linear regression and gradient boosting |

The average is the default. Another model replaces it only if it had at least 5% less error in the last five weeks.

**Backtest.** The origin moves forward week by week. For each test week the training data ends $`H`$ hours before the week starts, so no
target of the training set overlaps with it.

**Intervals.** Split-conformal prediction. The errors of recent backtest weeks are divided by a scale per hour of day. Their empirical
quantile gives the lower and the upper distance for the chosen level. The method needs no normal distribution, but it does assume that
errors stay similar over time.

**Error measures.**

```math
\text{MAE} = \frac{1}{n}\sum_t |u_t - \hat u_t| \qquad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_t (u_t - \hat u_t)^2} \qquad
\text{WAPE} = \frac{\sum_t |u_t - \hat u_t|}{\sum_t u_t}
```

MAPE is the mean of $`|u_t - \hat u_t| / u_t`$ over hours with at least 10% of the average use. The error of the daily peak is
the mean of $`|\max \hat u - \max u| / \max u`$ over all days.

## 4. Leak and anomaly detection

Package: `waterwise.anomaly_detection`

The detector moves forward in time. It learns for 56 days, then refits the demand model every week on earlier hours that were not part of
an alert. With $`x_t = u_t - \hat u_t`$, the excess, it runs three families of methods.

| Family | Check | Signal when |
|---|---|---|
| Rules | Missing data | 3 hours without a reading |
| Rules | Stuck sensor | 6 equal values while real use would change |
| Rules | Irrigation off schedule | flow above 100 L/h and 1% of the design flow for 2 hours |
| Rules | Use in an empty building | occupancy below 30% and $`x_t \gt \max(3\sigma_t,\ 0.35\,\hat u_t + 150)`$ for 4 hours |
| Rules | Continuous night flow | $`x_t \gt \max(120,\ 0.3\,\hat u_t,\ 1.6\,\sigma_t)`$ for 3 hours between 01:00 and 05:00 |
| Statistics | Residual control chart | $`x_t \gt 4\sigma_t`$ and $`x_t \gt \max(250,\ 0.2\,\hat u_t)`$ for 2 hours |
| Statistics | CUSUM chart on night flow | see below |
| Machine learning | Isolation Forest | 7 scale-free features, above the 99.5% quantile of its training scores for 3 hours with support or 8 hours alone |

**CUSUM** (Page, 1954) adds up small deviations over many nights, which finds slow leaks. With the standardized mean excess $`y_j`$ of
night $`j`$:

```math
S_j = \max(0,\ S_{j-1} + y_j - k), \qquad \text{signal if } S_j > 8
```

The allowance $`k`$ is at least 0.5 and at least half of the smallest leak worth finding, which is 120 L/h or 4% of the mean use of the meter.

**From signals to alerts.** Signals of one meter within 36 hours form one alert. The pattern decides the likely cause. High use together
with clearly more people than usual is reported as "unusual but explainable". A leak is only called "confirmed" after a recorded
inspection.

| Property | Rule |
|---|---|
| Severity | critical from 20,000 L/day, high from 6,000, medium from 2,500. Sudden flows use 60,000 and 20,000 |
| Confidence | high: two method families and at least 6 hours. Medium: two families or at least 12 hours. Otherwise low |

**Leak probability.** A Bayesian filter with two states runs on the quiet hours. Without a leak the excess is
$`x \sim \mathcal N(0, \sigma^2)`$. With a leak it is $`L + \mathcal N(0, \sigma^2)`$ with an unknown size $`L`$ from a half-normal
distribution with scale $`\tau = 600`$ L/h. Integrating over $`L`$ gives the log Bayes factor

```math
\ln B(x) = \ln 2 + \frac{1}{2}\ln\frac{\sigma^2}{\sigma^2+\tau^2} + \frac{x^2\,\tau^2}{2\,\sigma^2(\sigma^2+\tau^2)}
+ \ln \Phi\!\left(\frac{x\,\tau}{\sigma\sqrt{\sigma^2+\tau^2}}\right)
```

The prior assumes one leak per meter in 250 days with a length of 14 days. Hourly errors are correlated, so each hour counts only 30% and is
limited to $`\pm 3`$ before weighting. These safeguards are heuristics. The
[evaluation report](evaluation_report.md#can-the-leak-probability-be-taken-literally) shows how well the probabilities match the simulated
truth.

## 5. The scheduling problem

Module: `waterwise.optimization.problem`

One day has 24 hours. Every building $`i`$ owns flexible tasks $`k`$: irrigation, cleaning and tank refills. It decides

- $`x_{k,t}`$: water drawn by task $`k`$ in hour $`t`$ (m³/h),
- $`s_k`$: useful water that the task gives up (m³ per day),
- $`z_i`$: indoor saving (m³ per day).

Each task has to deliver its useful volume $`V_k`$:

```math
\sum_t \eta_{k,t}\, x_{k,t} + s_k = V_k, \qquad 0 \le x_{k,t} \le \bar x_{k,t}, \qquad 0 \le s_k \le \bar s_k
```

The efficiency $`\eta`$ is below 1 for irrigation, because wind and evaporation take part of the water. The load of building $`i`$ is
$`l_{i,t}`$ (fixed use plus tasks minus indoor saving) and $`L_t = \sum_i l_{i,t}`$ is the load of the district.

**Cost of a building**

```math
\begin{aligned}
J_i ={}& \underbrace{\sum_t p_t\, l_{i,t}}_{\text{water and energy}}
+ \underbrace{\theta_i\, \gamma \sum_t L_t^2}_{\text{share of the network cost}} \\
&+ \underbrace{\sum_{k \in i}\Big(\tfrac{\kappa_k}{2}\lVert x_k - x_k^0 \rVert^2 + \sum_t n_{k,t}\,(x_{k,t} - x^0_{k,t})\Big)}_{\text{moving work, night work}}
+ \underbrace{\sum_{k \in i} \Big(c_k s_k + \tfrac{d_k}{2} s_k^2\Big) + c_z z_i + \tfrac{d_i}{2} z_i^2}_{\text{less comfort}}
\end{aligned}
```

**Cost of the operator**

```math
J_0 = \rho \sum_t \max(L_t - \bar L,\ 0)^2 - \omega \cdot \text{water saved}
```

Pumping and pressure losses grow faster than the flow, so the network cost is quadratic. Each building pays the fixed share $`\theta_i`$ of it,
in proportion to its normal use. A building that causes a peak pays only a small part of the cost that it creates. This is why
coordination helps.

$`x^0`$ is the current schedule. The curvature $`\kappa_k`$ is chosen so that moving the whole task to equally many other hours costs the
"moving cost" in the table below for each m³.

**Assumptions**

| Quantity | Value |
|---|---|
| Water price | 6.00 QAR per m³ |
| Energy | 0.15 QAR per kWh, 4.0 kWh per m³, times an hourly factor |
| Hourly energy factor, 00:00 to 05:59 | 0.55 for five hours, then 0.70 |
| Hourly energy factor, 06:00 to 11:59 | 0.90, 1.00, 1.00, 1.05, 1.15, 1.25 |
| Hourly energy factor, 12:00 to 17:59 | 1.35, 1.40, 1.40, 1.40, 1.35, 1.25 |
| Hourly energy factor, 18:00 to 23:59 | 1.20, 1.15, 1.10, 1.00, 0.85, 0.65 |
| Shared limit $`\bar L`$ | 45 m³/h |
| Network cost $`\gamma`$ | 1.0 QAR per m³ divided by the limit |
| Overload penalty $`\rho`$ | 0.5 QAR for one hour at 1 m³/h above the limit |
| Sprinkler losses | 15.4% by day and 8.5% at night, linear in between (Playan et al., 2005, measured in Spain) |
| Indoor saving | up to 5%, comfort cost 8.5 QAR per m³ for the first m³, rising by 6.0 up to the maximum |

| Task | Allowed hours | Moving cost | Night work (22:00 to 05:59) | Water that can be given up | Capacity per hour |
|---|---|---:|---:|---|---|
| Irrigation | all except 09:00 to 16:59 | 0.20 | 0.05 | 20% at 7.4 to 11.4 QAR per m³ | current flow |
| Hotel laundry and washdown | 06:00 to 23:59 | 0.50 | 0.80 | 15% at 8.0 to 12.0 | twice the current maximum |
| Cleaning in the towers | 07:00 to 20:59 | 0.60 | - | 10% at 8.0 to 12.0 | twice the current maximum |
| Cleaning in the school | 14:00 to 20:59 | 0.60 | - | 10% at 8.0 to 12.0 | twice the current maximum |
| Washdown in the mall | 23:00 to 08:59 | 0.40 | 0.80 | 15% at 8.0 to 12.0 | twice the current maximum |
| Tank refill | all day | 0.10 | - | - | three times the average flow |

Moving and night-work costs are in QAR per m³. Hours that are used today always stay allowed. The tanks carry 25% of the indoor use in the
hotel and the mall, 30% in the towers and 35% in the school. Tasks below 0.1 m³ per day are not moved.

**Can a tank follow the plan?** Let $`r_t`$ be the refill, $`q_t`$ the use from the tank and $`V = \sum_t r_t = \sum_t q_t`$ its daily volume.
Between any two hours the level changes by $`\sum r - \sum q`$ over the hours in between. Both sums lie between 0 and $`V`$, so the level
never moves by more than $`V`$. A tank that holds one daily volume can follow every plan that repeats each day.

**Solver** (`waterwise.optimization.solver`). The problem is convex. It is solved with FISTA (Beck and Teboulle, 2009) and adaptive restarts
(O'Donoghue and Candes, 2015). The projection onto the constraints of one task needs only one multiplier, found by Newton steps with
bisection as a safeguard. The solver stops when the Frank-Wolfe gap of every building is at most 0.0001 QAR per day. Because the costs are
convex, this gap bounds how much any decision maker could still save. The central plan is therefore within 0.001 QAR per day of the optimum.

**Expected day.** The fixed load comes from the demand model with typical inputs: the mean weather of the last seven days and the median
occupancy of the last four same weekdays. A scenario changes these inputs.

## 6. Four ways to run the district

Module: `waterwise.game_theory.regimes`

**Independent decisions.** Every building minimizes its own $`J_i`$. This is a game, because each $`J_i`$ depends on the load $`L`$ of all. Divide
$`J_i`$ by the constant $`\theta_i`$ and write $`g_i`$ for the part of the cost that depends only on the decisions of building $`i`$. Then all buildings
minimize the same function

```math
\Phi = \gamma \sum_t L_t^2 + \sum_i \frac{g_i}{\theta_i}
```

with respect to their own decisions. The game is a weighted potential game (Monderer and Shapley, 1996). $`\Phi`$ is strictly convex, so there
is exactly one Nash equilibrium: the minimum of $`\Phi`$. The solver finds it directly and certifies it with the gap from section 5.

**Centralized optimization.** One planner minimizes $`\sum_i J_i + J_0`$.

**Conservation target.** The value $`\omega`$ of saved water is not known. The program looks for the smallest $`\omega`$ between 0 and 40 QAR per m³
at which the central plan reaches the target (5% by default). If the target is out of reach, it takes the value that gives 98% of the possible
saving and says so. The water saving of the central plan is therefore an input, not a finding.

**Cooperative allocation.** The same schedule as the central plan, plus side payments (section 7).

**Incentives.** The operator publishes one hourly charge and a bonus for each saved m³. Every building still decides for itself. The charge follows
the cost that one more m³ causes for others at the central optimum:

```math
\tau_t = 2\gamma\,\Big(1 - \sum_i \theta_i^2\Big)\,L_t + 2\rho\,\max(L_t - \bar L,\ 0)
```

The operator tries 0, 50, 75, 100 and 125% of this charge with 0, 50, 75 and 100% of $`\omega`$ as the bonus and keeps the best of the 20
combinations. The charge is refunded in proportion to normal use, so it changes behavior without raising the average bill.

**Price of anarchy** (Koutsoupias and Papadimitriou, 1999): total cost of independent decisions divided by the total cost of the central plan.

## 7. Sharing the gain

Module: `waterwise.game_theory.cooperative`

The players are the six owners and the operator. The value $`v(S)`$ of a group $`S`$ is what its members gain together, compared with
independent decisions, if they coordinate while everybody else keeps the equilibrium schedule (Petrosjan and Zaccour, 2003). All 128
groups are computed. A single player has $`v = 0`$.

| Rule | Share of player $`i`$ |
|---|---|
| Proportional to use | $`v(N)`$ divided in proportion to normal use. The operator only recovers its costs |
| Nash bargaining (Nash, 1950) | $`v(\{i\}) + \frac{1}{n}\big(v(N) - \sum_j v(\{j\})\big)`$, the solution with money transfers and equal bargaining power |
| Shapley value (Shapley, 1953) | average contribution over all orders of joining |

```math
\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(n - |S| - 1)!}{n!}\,\big(v(S \cup \{i\}) - v(S)\big)
```

**Stability.** A split $`y`$ is stable if no group would do better on its own: $`\sum_{i \in S} y_i \ge v(S)`$ for all $`S`$ (the core), with a tolerance
of 0.05 QAR per day. The app proposes the first stable rule in the order Shapley value, Nash bargaining, proportional.

**Equality.** Jain's index $`(\sum y_i)^2 / (n \sum y_i^2)`$ is 1 if everybody gets the same (Jain et al., 1984). Equal is not always fair: the
Shapley value pays by contribution.

## 8. Plans under uncertainty

Modules: `waterwise.game_theory.regret`, `waterwise.game_theory.analysis`

**Minimax regret** (Savage, 1951). The table compares five plans (the current one and the best plan for each of four days) on four possible days:
as expected, 5 °C hotter, an event with 1,500 visitors in the mall, and 20% fewer people. The regret of a plan is its extra cost compared with the
best plan for that day. The recommended plan has the smallest worst-case regret.

**Risk of the plan.** The plan is tested on 300 days with random errors that the demand model made in the recent past. The confidence is high if
at least 95% of these days stay below the shared limit, medium from 75% and low otherwise.

## 9. Ranking the recommendations

Module: `waterwise.optimization.recommendations`

Findings that waste water now come first. After that, actions are ordered by

```math
\text{score} = \text{cost saving per day} \times f_{\text{confidence}} \times f_{\text{disruption}} - \frac{\text{one-off cost}}{365}
```

with $`f_{\text{confidence}}`$ = 0.9, 0.65, 0.4 (high, medium, low) and $`f_{\text{disruption}}`$ = 1, 0.95, 0.8, 0.6 (none, low, medium, high).
The score is a heuristic. The factors and all one-off costs are assumptions:

| Action | Assumed cost in QAR |
|---|---:|
| Inspect valve | 350 |
| Find and repair leak | 1,500 |
| Fix irrigation controller | 200 |
| Check sprinklers | 400 |
| Restore sensor | 400 |
| Check unexplained use | 150 |
| Change irrigation schedule | 150 |
| Shorten irrigation | 600 |
| Move cleaning hours | 100 |
| Shift use off-peak | 300 |
| Coordinate buildings | 2,000 |
| Replace high-flow fixtures | 150 per fixture, one fixture for two people |

**Fixtures.** 35% of the indoor use is assumed to run through faucets and showers. Going from the US federal limit of 2.2 gallons per minute to the
WaterSense level of 1.5 lowers the flow by 32%.

**How much water does a lawn need?** (`waterwise.optimization.irrigation_need`) The Hargreaves equation (Allen et al., 1998) estimates reference
evapotranspiration from temperatures only:

```math
ET_0 = 0.0023\,(T_{\text{mean}} + 17.8)\,\sqrt{T_{\max} - T_{\min}}\;\frac{R_a}{2.45}
```

$`R_a`$ is the radiation at the top of the atmosphere at 25.3° north. The need is $`ET_0 \times 0.80 \times 1.20 / \text{efficiency}`$: a crop coefficient
for warm-season turf (Brown et al., 2001, report 0.78 to 0.83 in Arizona) and an assumed allowance for uneven coverage. The published
coefficients belong to another reference equation, so this is an approximation. No recommendation cuts irrigation by more than 20%.

## 10. Reinforcement learning

Package: `waterwise.reinforcement_learning`. This part is a simulation only and has no connection to real equipment.

One step is a day and one episode is 60 days. The agent sees 336 rough situations: 14 levels of soil moisture, 3 levels of plant water use, 4 levels
of leak suspicion, and normal or event day. It picks one of 24 actions: 0, 60, 80 or 100% irrigation, one of three schedules (as today, at
01:00, coordinated plan), and whether to send an inspector.

```text
reward = water_saved - peak_demand_penalty - energy_cost - operational_disruption
         - comfort_penalty - missed_anomaly_penalty          (QAR per day, compared with the current schedule)
```

**Learning.** Tabular Q-learning (Watkins and Dayan, 1992) on 256 parallel simulations:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha_{s,a}\,\Big(r + 0.97\,\max_{a'} Q(s',a') - Q(s,a)\Big), \qquad \alpha_{s,a} = \frac{0.3}{\max(m_{s,a},\ 1)^{0.9}}
```

Here $`m_{s,a}`$ is the number of times the agent tried action $`a`$ in situation $`s`$, divided by 256. The share of random actions falls from 100%
to 5% during the first 60% of the training.

| Assumption | Value |
|---|---|
| Soil water that plants can use | 40 mm. Lawns suffer below 50% |
| Cost of a dry lawn per day | $`1{,}500\,d + 2{,}000\,d^2`$ QAR, where $`d`$ is 1 for completely dry soil |
| New leaks | 10 in 250 days for the whole district, median size 0.45 m³/h |
| Inspection | 350 QAR, finds and repairs a leak with 90% probability |
| Leak without an inspection | 100 QAR per day on top of the lost water |
| Event days | 12% of all days, 1,500 extra visitors |

**Policies it is compared with**

| Policy | Rule |
|---|---|
| Fixed schedule | today's program, inspection every 30 days |
| Rule-based conservation | irrigation at 01:00, amount by soil moisture, inspection from 80% leak suspicion |
| Rules with the coordinated plan | the same amounts, coordinated schedule, inspection from 50% suspicion |
| Greedy water reduction | always the action that saves the most water today |
| Centralized optimization | coordinated schedule. Amount and inspection come from value iteration on an estimated model of the 336 situations |

The rules water 100% up to 57.5% soil moisture, 80% up to 75%, 60% up to 90% and nothing above.

## References

The bibliographic details were checked with web searches in December 2026. The papers themselves were not accessible from the
development environment, so quoted values come from abstracts and summaries.

1. Allen, R. G., Pereira, L. S., Raes, D., Smith, M. (1998). *Crop evapotranspiration.* FAO Irrigation and Drainage Paper 56.
   [Chapter 3](https://www.fao.org/4/X0490E/x0490e07.htm)
2. Beck, A., Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging
   Sciences* 2(1), 183-202.
3. Brown, P. W., et al. (2001). Penman Monteith crop coefficients for use with desert turf systems. *Crop Science* 41(4), 1197-1206.
   [doi:10.2135/cropsci2001.4141197x](https://doi.org/10.2135/cropsci2001.4141197x)
4. Jain, R., Chiu, D., Hawe, W. (1984). A quantitative measure of fairness. DEC Research Report TR-301.
   [arXiv:cs/9809099](https://arxiv.org/abs/cs/9809099)
5. Koutsoupias, E., Papadimitriou, C. (1999). Worst-case equilibria. *STACS 99*, LNCS 1563, 404-413.
6. Lei, J., et al. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association* 113(523),
   1094-1111. [arXiv:1604.04173](https://arxiv.org/abs/1604.04173)
7. Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. *ICDM 2008*, 413-422.
8. Monderer, D., Shapley, L. S. (1996). Potential games. *Games and Economic Behavior* 14, 124-143.
9. Nash, J. F. (1950). The bargaining problem. *Econometrica* 18(2), 155-162.
10. O'Donoghue, B., Candes, E. (2015). Adaptive restart for accelerated gradient schemes. *Foundations of Computational Mathematics* 15(3), 715-732.
11. Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41(1-2), 100-115.
12. Petrosjan, L., Zaccour, G. (2003). Time-consistent Shapley value allocation of pollution cost reduction. *Journal of Economic Dynamics and
    Control* 27(3), 381-398.
13. Playan, E., et al. (2005). Day and night wind drift and evaporation losses in sprinkler solid-sets and moving laterals. *Agricultural Water
    Management* 76(3), 139-159. [Record](https://ideas.repec.org/a/eee/agiwat/v76y2005i3p139-159.html)
14. Rosen, J. B. (1965). Existence and uniqueness of equilibrium points for concave n-person games. *Econometrica* 33(3), 520-534.
15. Savage, L. J. (1951). The theory of statistical decision. *Journal of the American Statistical Association* 46, 55-67.
16. Shapley, L. S. (1953). A value for n-person games. *Contributions to the Theory of Games*, Vol. II, 307-317.
    [doi:10.1515/9781400881970-018](https://doi.org/10.1515/9781400881970-018)
17. Watkins, C. J. C. H., Dayan, P. (1992). Q-learning. *Machine Learning* 8, 279-292.
