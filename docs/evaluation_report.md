# Evaluation report

> All data in this report is simulated. The numbers show how the methods behave in this simulation. They are not
> evidence of savings or accuracy in real buildings.

This file is written by `python scripts/run_evaluation.py`. Do not edit it by hand. The run started on 25 December 2026 and took
4 minutes with Python 3.13.18, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1. The tables behind it are in
[evaluation/results](../evaluation/results).

## How the evaluation is set up

Every simulated year has 8,760 hours, ten meters and its own weather, occupancy and problems. The simulator keeps a
record of the true causes. The analysis never reads that record, it is only used for scoring.

| Data | Random seed | Role |
|---|---|---|
| Demonstration year | Seed 42 | Shown in the app. Also used during development, for example to choose the default forecast model. |
| Development years | Seeds 1 to 6 | Used to choose thresholds and the default forecast model. Not used in this report. |
| Held-out years | Seeds 101 to 108 | Never used for any choice. All detection and coordination results come from them. |

## Results at a glance

| Measure | Result | Compared with |
|---|---|---|
| District forecast error, next hour | 3.7% | 7.5% for repeating last week |
| District forecast error, next day | 5.2% | 7.5% for repeating last week |
| District forecast error, next week | 6.9% | 7.5% for repeating last week |
| Problems found (recall) | 97% | 216 simulated problems in 8 years |
| Alerts that were right (precision) | 88% | 238 alerts |
| Typical time until detection | 3 h | 30 h on average |
| Lower district peak with the coordinated plan | 48% | 35% if every building optimizes alone |
| Less water with the coordinated plan | 5.0% | 1.2% if every building optimizes alone |
| Price of anarchy | 1.010 | at most 1.015 on 24 days |
| Simulated reward of the learning agent | 247 QAR per day | 199 for simple rules, 247 for rules with the coordinated plan |

## 1. Forecasting

**Method.** The study replays what the app does. For every test week it compares all models on the five weeks before,
picks one and predicts the week. Nothing from the test week or later is used. There are 31 test weeks, from
26 February 2026 to 30 September 2026. Errors are in liters per hour. WAPE is the total absolute error in percent
of total use. MAPE leaves out hours with almost no use, where percentages mean little.

### All meters

![Bar charts of the forecast error of five models for three horizons](../evaluation/charts/forecast_error.png)

| Horizon | Model | MAE | RMSE | MAPE | WAPE |
|---|---|---:|---:|---:|---:|
| Next hour | Seasonal naive (same hour last week) | 358 | 878 | 16.2% | 14.4% |
| Next hour | Moving average (same hour, 7 days) | 364 | 759 | 17.2% | 14.7% |
| Next hour | Linear regression (ridge) | 192 | 383 | 9.1% | 7.7% |
| Next hour | Gradient boosting | 201 | 399 | 10.0% | 8.1% |
| Next hour | Average of linear and boosting | 184 | 368 | 8.7% | 7.4% |
| Next hour | Automatic choice (used by the app) | 184 | 368 | 8.7% | 7.4% |
| Next day | Seasonal naive (same hour last week) | 358 | 878 | 16.2% | 14.4% |
| Next day | Moving average (same hour, 7 days) | 364 | 759 | 17.2% | 14.7% |
| Next day | Linear regression (ridge) | 262 | 516 | 12.6% | 10.6% |
| Next day | Gradient boosting | 266 | 535 | 12.6% | 10.7% |
| Next day | Average of linear and boosting | 249 | 494 | 11.8% | 10.0% |
| Next day | Automatic choice (used by the app) | 258 | 533 | 12.2% | 10.4% |
| Next week | Seasonal naive (same hour last week) | 358 | 878 | 16.2% | 14.4% |
| Next week | Moving average (same hour, 7 days) | 430 | 936 | 20.3% | 17.3% |
| Next week | Linear regression (ridge) | 350 | 702 | 17.9% | 14.1% |
| Next week | Gradient boosting | 337 | 680 | 17.0% | 13.6% |
| Next week | Average of linear and boosting | 326 | 652 | 16.4% | 13.1% |
| Next week | Automatic choice (used by the app) | 333 | 739 | 16.1% | 13.4% |

### District total and daily peak

| Horizon | Model | WAPE | MAPE | Error of the daily peak | Error of the peak hour |
|---|---|---:|---:|---:|---:|
| Next hour | Seasonal naive (same hour last week) | 7.5% | 9.2% | 4.6% | 2.4 h |
| Next hour | Automatic choice (used by the app) | 3.7% | 4.7% | 2.2% | 1.0 h |
| Next day | Seasonal naive (same hour last week) | 7.5% | 9.2% | 4.6% | 2.4 h |
| Next day | Automatic choice (used by the app) | 5.2% | 6.6% | 3.2% | 1.4 h |
| Next week | Seasonal naive (same hour last week) | 7.5% | 9.2% | 4.6% | 2.4 h |
| Next week | Automatic choice (used by the app) | 6.9% | 9.0% | 3.8% | 1.6 h |

### By building and by meter

Error (WAPE) of the model that the app would have used.

| Building | Share of all use | Next hour | Next day | Next week |
|---|---:|---:|---:|---:|
| Landscape Services | 22% | 3.2% | 3.9% | 6.8% |
| District Hotel | 29% | 6.3% | 8.5% | 10.9% |
| District Mall | 20% | 6.9% | 10.4% | 13.2% |
| Residential Tower A | 15% | 8.4% | 11.3% | 14.0% |
| Residential Tower B | 11% | 8.7% | 12.0% | 14.6% |
| District School | 2% | 11.3% | 26.3% | 34.6% |

| Zone (one meter each) | Next hour | Next day | Next week |
|---|---:|---:|---:|
| Irrigation Zone 2 (central park) | 3.5% | 4.1% | 6.6% |
| Irrigation Zone 3 (school sports field) | 3.7% | 5.1% | 8.6% |
| Irrigation Zone 1 (hotel gardens) | 4.5% | 5.4% | 9.6% |
| Central cooling plant | 6.6% | 9.2% | 13.2% |
| Podium (kitchens, laundry, public areas) | 7.4% | 9.7% | 11.3% |
| Guest rooms | 8.1% | 11.0% | 13.9% |
| Tower A apartments | 8.4% | 11.3% | 14.0% |
| Tower B apartments | 8.7% | 12.0% | 14.6% |
| Retail and food court | 10.3% | 16.0% | 19.0% |
| School block | 11.3% | 26.3% | 34.6% |

### Week by week

![Line chart of the weekly forecast error of the app and of repeating last week](../evaluation/charts/forecast_by_week.png)

![Line chart of forecast and actual use in the last test week](../evaluation/charts/forecast_example.png)

### Other simulated years

The demonstration year helped to choose the default model. The held-out years did not, so they are the cleaner test.

| Data | Horizon | Test weeks | App | Repeating last week | Lower error |
|---|---|---:|---:|---:|---:|
| Demonstration year | Next hour | 31 | 3.7% | 7.5% | 51% |
| Demonstration year | Next day | 31 | 5.2% | 7.5% | 31% |
| Demonstration year | Next week | 31 | 6.9% | 7.5% | 8% |
| Held-out year 101 | Next hour | 25 | 3.1% | 6.0% | 48% |
| Held-out year 101 | Next day | 25 | 4.4% | 6.0% | 27% |
| Held-out year 101 | Next week | 25 | 5.3% | 6.0% | 12% |
| Held-out year 102 | Next hour | 25 | 3.2% | 6.2% | 48% |
| Held-out year 102 | Next day | 25 | 4.3% | 6.2% | 30% |
| Held-out year 102 | Next week | 25 | 5.0% | 6.2% | 19% |
| Held-out year 103 | Next hour | 25 | 3.3% | 6.6% | 50% |
| Held-out year 103 | Next day | 25 | 4.6% | 6.6% | 31% |
| Held-out year 103 | Next week | 25 | 5.7% | 6.6% | 14% |

### Do the intervals keep their promise?

| Scope | Horizon | Promised | Reached | Mean width in % of use |
|---|---|---:|---:|---:|
| Single meters | Next hour | 90% | 88.7% | 29% |
| District | Next hour | 90% | 90.4% | 17% |
| Single meters | Next day | 90% | 87.6% | 41% |
| District | Next day | 90% | 90.4% | 26% |
| Single meters | Next week | 90% | 86.8% | 50% |
| District | Next week | 90% | 89.0% | 34% |

### What works and what does not

- Averaging the linear and the boosting model gives the lowest error for every horizon.
- The automatic choice does not pay off here. For the next day it has 10.4% error, always using the average would have 10.0%. It stays in the app because on other data one of the simpler models may be clearly better.
- Compared with repeating last week, the district error is 51% lower for the next hour, 31% lower for the next day and 8% lower for the next week.
- The advantage shrinks with the horizon. A week ahead, neither the weather nor the number of people is known, so last week's pattern is hard to beat.
- The largest errors are in the weeks from 19 March 2026 and 26 March 2026 (up to 22%). This is when Ramadan ends. Daily routines change within days, and one year of data shows the models this change only once.
- Landscape Services is the easiest building to predict (4% for the next day), District School the hardest (26%). 5 of 6 buildings are harder to predict than the whole district, because errors partly cancel out in the total.
- The intervals of single meters are too narrow: they contain as little as 87% of the hours instead of 90%. The errors of the last five weeks understate what a new season brings.
- The held-out years (3) show a similar picture: the day-ahead error is 4.4% against 6.3% for repeating last week.

## 2. Leak and anomaly detection

**Method.** 8 held-out years with 216 random problems of six kinds and 48 harmless events with
many people. An alert is right if it overlaps a problem on the same meter. A problem is found if at least one alert
overlaps it. The detector works hour by hour and only uses data from the past. The first 56 days of each year are its
learning period and contain no problems.

| Measure | Result |
|---|---:|
| Precision | 88.2% |
| Recall | 97.2% |
| F1 score | 0.925 (single years: 0.86 to 1.00) |
| Median time until detection | 3 h |
| Mean time until detection | 30 h |
| False alerts | 28 (0.35 per meter and year) |
| Right class among found problems | 99.5% |
| Harmless events explained by the number of people | 92% |
| Harmless events reported as a problem | 2% |

### By kind of problem

![Dot plot of the hours until each simulated problem was detected](../evaluation/charts/detection_delay.png)

| Problem | Cases | Found | Median delay | Longest delay | Right class |
|---|---:|---:|---:|---:|---:|
| Slowly growing leak | 48 | 96% | 3.7 days | 14.2 days | 100% |
| Sudden pipe leak | 48 | 94% | 2 h | 8 h | 100% |
| Valve that does not close | 32 | 100% | 2 h | 5 h | 100% |
| Irrigation at the wrong time | 32 | 100% | 2 h | 2 h | 100% |
| Sensor without data | 32 | 100% | 3 h | 3 h | 100% |
| Sensor stuck at one value | 24 | 96% | 5 h | 11 h | 96% |

6 of 216 problems were missed:

| Missed problem | Zone | Began at | Lasted | Liters per hour |
|---|---|---|---:|---:|
| Sensor stuck at one value | School block | 17:00 | 13 h | - |
| Sudden pipe leak | Guest rooms | 06:00 | 4 h | 1,315 |
| Slowly growing leak | Tower A apartments | 02:00 | 13.0 days | 171 |
| Sudden pipe leak | Guest rooms | 09:00 | 4 h | 1,053 |
| Slowly growing leak | Tower A apartments | 10:00 | 16.0 days | 181 |
| Sudden pipe leak | Central cooling plant | 13:00 | 10 h | 2,656 |

### Can an alert be trusted?

False alerts by class: possible leak (28). The app shows a confidence with every
alert. For possible leaks it says a lot:

| Confidence | Leak alerts | Right | Share |
|---|---:|---:|---:|
| high | 121 | 113 | 93% |
| medium | 23 | 10 | 43% |
| low | 7 | 0 | 0% |

The leak probability helps as well. It stayed below 50% for 86% of the false leak alerts and for
7% of the right ones.

### By size of the leak

The last column compares the estimated with the true flow for leaks of constant size.

| True flow in liters per hour | Leaks | Found | Median delay | Estimated flow |
|---|---:|---:|---:|---:|
| up to 250 | 24 | 92% | 6.0 days | 100% |
| 250-500 | 22 | 100% | 32 h | 101% |
| 500-1,000 | 32 | 100% | 10 h | 100% |
| 1,000-2,000 | 22 | 91% | 2 h | 99% |
| over 2,000 | 28 | 96% | 2 h | 100% |

### Is the combination worth it?

The same years with only one family of methods at a time, without the machine-learning part, and with a simple alarm at the
mean plus three standard deviations of the same hour in the last eight weeks. Sensor faults are left out here, because all
versions find them with the same rules.

![Bar charts of F1 score, delay and false alerts for six detection approaches](../evaluation/charts/detection_approaches.png)

| Method | Precision | Recall | Slow leaks found | F1 | Median delay | Mean delay | False alerts per meter and year |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple threshold (mean + 3 SD) | 45% | 82% | 58% | 0.58 | 2 h | 28 h | 2.15 |
| Rules only | 96% | 88% | 77% | 0.91 | 3 h | 40 h | 0.09 |
| Statistical charts only | 85% | 94% | 96% | 0.90 | 2 h | 2.3 days | 0.32 |
| Isolation Forest only | 91% | 76% | 69% | 0.83 | 3 h | 34 h | 0.16 |
| Rules and charts, no forest | 85% | 97% | 96% | 0.91 | 2 h | 46 h | 0.34 |
| All methods combined | 85% | 97% | 96% | 0.90 | 2 h | 39 h | 0.35 |

### Can the leak probability be taken literally?

![Scatter plot of predicted leak probability against the observed share of nights with a leak](../evaluation/charts/leak_probability.png)

### What works and what does not

- The combination does not have the highest F1 score. "Rules only" reaches 0.91 against 0.90. Its strength is recall, above all for slowly growing leaks: it finds 96% of them instead of 77%. A missed leak usually costs more than an unnecessary look at a valve. If false alerts matter more, one family of methods is enough.
- No single method finds more: the combination finds 97% of the water problems.
- The Isolation Forest, the only machine-learning detector, adds little. Recall is 96.9% with it and 96.9% without it, precision 84.7% and 85.2%, and the mean delay 39 h and 46 h.
- Slowly growing leaks take the longest: 3.7 days at the median. At first they are smaller than the normal variation of a night, so an earlier alarm would mean more false alerts.
- The leak probability separates clearly at both ends. Between 40% and 90% it is rarely used (208 of 24,672 nights), and there it says 67% on average while 23% of the nights had a leak. In this range it is too confident.
- The Brier score is 0.0182. Always predicting the average rate would give 0.0425. Lower is better.

## 3. Explanations: where the water goes and what-if questions

**Method.** The demand model is fitted on 4 held-out years. Its estimates for the last 90 days are compared with the
true end uses that the simulator keeps hidden. For the what-if questions the same year is simulated again with other
weather or occupancy and the same random numbers.

### Share of each end use

| Zone | End use | Estimated | True | Largest error (points) |
|---|---|---:|---:|---:|
| Guest rooms | Use by people (indoor, restrooms, kitchens, hotel rooms) | 97.7% | 95.0% | 2.8 |
| Guest rooms | Cleaning | 1.5% | 2.8% | 1.5 |
| Guest rooms | Unknown or unmetered | 0.8% | 2.2% | 1.5 |
| Podium (kitchens, laundry, public areas) | Use by people (indoor, restrooms, kitchens, hotel rooms) | 61.6% | 59.3% | 3.6 |
| Podium (kitchens, laundry, public areas) | Cleaning | 14.3% | 14.9% | 1.6 |
| Podium (kitchens, laundry, public areas) | Cooling-related systems | 23.5% | 23.1% | 1.3 |
| Podium (kitchens, laundry, public areas) | Unknown or unmetered | 0.5% | 2.7% | 2.4 |
| Irrigation Zone 1 (hotel gardens) | Irrigation | 98.6% | 98.6% | 0.1 |
| Irrigation Zone 1 (hotel gardens) | Unknown or unmetered | 1.4% | 1.4% | 0.1 |
| Irrigation Zone 2 (central park) | Irrigation | 99.3% | 99.3% | 0.2 |
| Irrigation Zone 2 (central park) | Unknown or unmetered | 0.7% | 0.7% | 0.2 |
| Irrigation Zone 3 (school sports field) | Irrigation | 97.3% | 97.3% | 0.1 |
| Irrigation Zone 3 (school sports field) | Unknown or unmetered | 2.7% | 2.7% | 0.1 |
| Central cooling plant | Cooling-related systems | 98.5% | 97.5% | 1.7 |
| Central cooling plant | Unknown or unmetered | 1.5% | 2.5% | 1.7 |
| Retail and food court | Use by people (indoor, restrooms, kitchens, hotel rooms) | 92.0% | 91.0% | 1.2 |
| Retail and food court | Cleaning | 6.5% | 6.5% | 0.1 |
| Retail and food court | Unknown or unmetered | 1.5% | 2.5% | 1.4 |
| Tower A apartments | Use by people (indoor, restrooms, kitchens, hotel rooms) | 95.6% | 97.2% | 3.8 |
| Tower A apartments | Cleaning | 0.4% | 0.5% | 0.1 |
| Tower A apartments | Unknown or unmetered | 4.0% | 2.3% | 3.9 |
| Tower B apartments | Use by people (indoor, restrooms, kitchens, hotel rooms) | 98.4% | 97.0% | 1.8 |
| Tower B apartments | Cleaning | 0.4% | 0.5% | 0.1 |
| Tower B apartments | Unknown or unmetered | 1.1% | 2.5% | 1.7 |
| School block | Use by people (indoor, restrooms, kitchens, hotel rooms) | 77.7% | 79.1% | 2.9 |
| School block | Cleaning | 4.6% | 4.6% | 0.2 |
| School block | Unknown or unmetered | 17.8% | 16.3% | 2.9 |

The mean error is 1.0 percentage points, the largest is 3.9. One meter cannot
separate restrooms from kitchens, so the app splits that part with assumed shares and marks it as an assumption. That
split is not scored here.

### What-if questions

![Dot plot of predicted and true changes of water use for four what-if questions](../evaluation/charts/what_if.png)

| Change | True effect on the district | Predicted effect | Mean error (points) |
|---|---:|---:|---:|
| 3 °C hotter | +3.0% | +3.0% | 0.06 |
| 5 °C hotter | +5.0% | +5.1% | 0.10 |
| Hotel with 30% more people | +6.8% | +7.0% | 0.22 |
| 20% fewer people everywhere | -11.6% | -11.8% | 0.15 |

These errors are a best case. The demand model adds up the same kinds of drivers as the simulator. Real buildings have
habits that neither of them contains.

## 4. Coordinated schedules

**Method.** 24 days from 2 held-out years. For each day the models are fitted on the past only and a plan is
made for the coming day. Then the plan is applied to what really happened on that day in the simulation. All costs,
limits and comfort weights are assumptions, listed in the [mathematical model](mathematical_model.md).

![Bar charts of the reduction of peak, water and bills for four approaches](../evaluation/charts/coordination_effects.png)

Mean reduction against the current schedule, with the 95% interval of the mean:

| Approach | Water | Peak | Energy cost | Bills | Total cost | Disruption (QAR per day) | Hours over the limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent decisions | 1.2% (1.1 to 1.3) | 34.8% (28.4 to 39.7) | 15.7% (15.3 to 16.1) | 4.2% (3.9 to 4.6) | 6.1% (4.9 to 7.3) | 30 | 0 |
| Centralized optimization | 5.0% (4.9 to 5.1) | 47.7% (43.0 to 51.4) | 15.0% (14.4 to 15.5) | 8.3% (8.1 to 8.6) | 7.0% (5.9 to 8.1) | 207 | 0 |
| Cooperative allocation | 5.0% (4.9 to 5.1) | 47.7% (43.0 to 51.4) | 15.0% (14.4 to 15.5) | 8.3% (8.1 to 8.6) | 7.0% (5.9 to 8.1) | 207 | 0 |
| Incentive-based coordination | 5.0% (4.9 to 5.1) | 47.5% (42.8 to 51.2) | 15.2% (14.5 to 15.6) | 8.3% (8.1 to 8.6) | 7.0% (5.9 to 8.1) | 207 | 0 |
| Centralized with a perfect forecast | 5.0% (5.0 to 5.1) | 48.8% (45.4 to 51.7) | 15.1% (14.4 to 15.6) | 8.4% (8.1 to 8.6) | 7.0% (5.9 to 8.2) | 208 | 0 |

- With the current schedules the district was over its limit for 66 hours on these 24 days.
- Energy use falls by the same percentage as water, because the model uses one energy intensity for every m3. The energy
  cost falls more, because work moves to hours with a lower assumed price.
- Optimizing alone already brings most of the cost reduction: 6.1% of a possible
  7.0% in the table above, and 83% of the possible improvement in the plan of an
  average day. Coordination lowers the peak by another
  13 percentage points and saves
  3.8 points more water.
- The water saving is close to the conservation target because the operator's value of saved water is set to reach it. It
  is a choice, not a discovery.
- A perfect forecast would lower the peak by 48.8% instead of
  47.7%, so forecast errors cost little here.

![Line chart of the hourly district load for three schedules](../evaluation/charts/example_day.png)

## 5. Game theory

**Independent decisions** are computed as a Nash equilibrium: no building can lower its own cost by changing only its own
schedule. On all 24 days such a change could gain at most 0.00009 QAR per day, so the
computed equilibrium is exact for practical purposes.

- **Price of anarchy.** Independent decisions cost 1.0% more than the best plan on average
  and at most 1.5% more. Most of the total cost is water that is needed anyway, so
  this ratio is small by nature.
- **Gain from cooperation.** 38 QAR per day on average, or
  0.9% of the total cost.
- **Incentives.** One published hourly charge with a saving bonus reaches 99.9% of the possible
  improvement without anybody controlling the buildings. The operator in the simulation knows the costs of all buildings
  when it sets the charge. A real operator does not, so this is an upper limit.
- **Fairness across buildings.** Jain's index measures how equal the gains are, each as a share of the cost of the building. 1 means
  equal. The average is 0.68 for independent decisions, 0.88 for the centralized plan, 0.69 for the
  cooperative allocation and 0.63 with incentives. Equal gains are not enough for an agreement: on the
  demonstration day, Landscape Services would gain 35 QAR under the centralized plan, but 62 QAR alone.

### Sharing the gain

![Dot plot of the gain of every player under three sharing rules](../evaluation/charts/fair_sharing.png)

A rule is stable if no group of players would be better off on its own. Jain's index measures how equal the shares are
(1 means equal). Equal is not the same as fair: the Shapley value pays by contribution.

| Rule | Stable days | Largest gain from leaving (QAR per day) | Jain's index |
|---|---:|---:|---:|
| Proportional to use | 4% | 9.4 | 0.67 |
| Nash bargaining | 0% | 7.9 | 1.00 |
| Shapley value | 100% | 0.0 | 0.63 |

The Shapley value was stable on every day.

### Gain of every player on the demonstration day

Change against the current schedule in QAR per day (1 October 2026). Positive is better.

| Player | Independent decisions | Centralized optimization | Cooperative allocation | Incentive-based coordination |
|---|---:|---:|---:|---:|
| District Hotel | +29 | +32 | +34 | +36 |
| Residential Tower A | +17 | +18 | +19 | +17 |
| Residential Tower B | +12 | +13 | +14 | +13 |
| District School | +7 | +7 | +8 | +9 |
| District Mall | +22 | +26 | +26 | +31 |
| Landscape Services | +62 | +35 | +76 | +100 |
| District operator | +54 | +113 | +68 | +40 |
| **District** | **+203** | **+246** | **+246** | **+246** |

### Do the conclusions depend on the assumptions?

The demonstration day with other assumptions:

| Assumption | Price of anarchy | Cooperative gain (QAR) | Reached alone | Reached with incentives | Peak cut alone | Peak cut together | Shapley stable |
|---|---:|---:|---:|---:|---:|---:|---:|
| As assumed | 1.010 | 43 | 83% | 99.96% | 36% | 48% | yes |
| Network cost halved | 1.009 | 37 | 82% | 99.98% | 33% | 44% | yes |
| Network cost doubled | 1.011 | 48 | 86% | 99.94% | 40% | 48% | yes |
| Network cost five times higher | 1.016 | 85 | 88% | 99.93% | 46% | 49% | yes |
| Moving work costs twice as much | 1.010 | 41 | 82% | 99.98% | 34% | 47% | yes |
| No flexible storage tanks | 1.008 | 35 | 85% | 99.99% | 31% | 32% | yes |
| Shared limit of 30 m3 per hour | 1.015 | 64 | 93% | 99.99% | 36% | 48% | yes |
| Shared limit of 25 m3 per hour | 1.057 | 238 | 83% | 99.99% | 36% | 48% | no |
| No conservation target | 1.002 | 9 | 95% | 99.95% | 36% | 46% | yes |

The price of anarchy stays between 1.002 ("No conservation target") and 1.057 ("Shared limit of 25 m3 per hour"). With "Shared limit of 25 m3 per hour" not even the Shapley value is stable: some group of players would do better on its own, so a voluntary agreement could fail.

## 6. Reinforcement learning (simulation only)

**Method.** An agent chooses once per simulated day when and how much to irrigate and whether to send an inspector. It
learns by trial and error in 6,144,000 simulated days. All policies are then tested on the same 400 unseen
periods of 60 days. The agent is not connected to any real system.

![Bar chart of the average reward of five policies](../evaluation/charts/learning_policies.png)

| Policy | Reward in QAR per day (95% interval) | Water (m3 per day) | Highest peak (m3 per hour) | Days with a dry lawn | Days with a leak | Inspections |
|---|---:|---:|---:|---:|---:|---:|
| Fixed schedule | -102 (-108 to -96) | 612 | 58 | 1.5 | 26.1 | 2.0 |
| Rule-based conservation | 199 (195 to 203) | 592 | 48 | 1.3 | 8.7 | 2.1 |
| Rules with the coordinated plan | 247 (242 to 251) | 590 | 39 | 12.5 | 5.9 | 2.5 |
| Greedy water reduction | -2,242 (-2,252 to -2,232) | 506 | 48 | 58.6 | 5.9 | 2.5 |
| Centralized optimization | 236 (231 to 240) | 590 | 47 | 15.1 | 6.1 | 2.7 |
| Q-learning | 247 (242 to 251) | 591 | 44 | 8.3 | 5.0 | 3.1 |

Reward by component, in QAR per day:

| Policy | Water saved | Peak | Energy | Disruption | Comfort and lawn | Missed leaks |
|---|---:|---:|---:|---:|---:|---:|
| Fixed schedule | -34 | -10 | -3 | -12 | -2 | -41 |
| Rule-based conservation | 84 | 130 | 34 | -36 | -2 | -11 |
| Rules with the coordinated plan | 98 | 162 | 49 | -35 | -22 | -6 |
| Greedy water reduction | 599 | 207 | 62 | -15 | -3,090 | -6 |
| Centralized optimization | 97 | 153 | 45 | -37 | -17 | -6 |
| Q-learning | 93 | 157 | 47 | -39 | -8 | -4 |

![Line chart of the reward during training](../evaluation/charts/learning_curve.png)

- The agent is about as good as the rules with the coordinated plan (247 against 247). The agent found the
  coordinated schedule by itself, but this problem does not need reinforcement learning: a short rule is easier to
  check and to explain.
- The agent is better than centralized optimization (247 against 236). That planner calculates with the
  average result of random actions in each rough situation, so it is a reference and not an upper limit.
- 5 training runs with different random numbers end between 246 and 247 QAR per day. The table shows the first one.
- Saving water at any price is the worst policy (-2,242). It lets the lawn dry out.
- The fixed schedule (-102) inspects only once in 30 days, so leaks run for a long time. Part of the
  advantage of the other policies comes from acting on the leak alarm, not from better irrigation.

## What these numbers do not show

- The detector, the demand model and the simulator were written by the same author with the same picture of a building
  in mind. Results on real meters will be worse.
- The simulated problems have clean shapes. Real leaks, sensor faults and habits are messier.
- Prices, comfort costs, network costs and flexibility are assumptions. The savings in money are only as good as these
  assumptions.
- No leak in this project was confirmed by a real inspection.
