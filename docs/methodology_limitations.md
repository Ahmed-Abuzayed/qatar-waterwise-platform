# Methodology and limitations

This project is a decision-support and simulation prototype. It is not an official system of Qatar, Kahramaa or any other organization, and it
does not control equipment.

- [What kind of number is this?](#what-kind-of-number-is-this)
- [Which methods are exact and which are heuristics?](#which-methods-are-exact-and-which-are-heuristics)
- [What was tested and what was not](#what-was-tested-and-what-was-not)
- [Limitations](#limitations)
- [What the learning experiment taught](#what-the-learning-experiment-taught)
- [Before real use](#before-real-use)

## What kind of number is this?

The dashboard labels its numbers with these words:

| Label | Meaning | Examples |
|---|---|---|
| Measured | A meter reading. **In this demo the simulator wrote it** | Hourly water use, temperature, people |
| Estimated | Derived from readings with a model | Normal use, water use by purpose, liters lost by a leak |
| Predicted | A statement about the future, with an interval | Use tomorrow or next week |
| Simulated | Follows from the model and the assumptions | Schedules, savings, costs, scenarios, learning agent |
| Assumed | Chosen by the author, not measured | Prices, moving costs, tank sizes, split between restrooms and kitchens |
| Confirmed | Found by an inspection | The only confirmed leak of the demo is simulated too |

## Which methods are exact and which are heuristics?

"Exact" refers to the mathematical model with its assumptions, not to the real world.

| Method | Type | Why |
|---|---|---|
| Nash equilibrium of the independent decisions | Exact for the model | Unique minimum of a strictly convex potential. Every building is within 0.0001 QAR per day of its best answer |
| Centralized plan | Exact for the model | Convex problem, within 0.001 QAR per day of the optimum |
| Shapley value and stability check | Exact for the model | All 128 groups of the seven players are calculated |
| Expected use and water use by purpose | Statistical estimate | Regression with physical terms. Checked against the hidden truth |
| Forecasts and intervals | Statistical estimate | Checked on weeks the models had not seen |
| Leak probability | Statistical estimate with safeguards | Bayesian filter. The weight of the evidence is a heuristic |
| Anomaly rules, thresholds, severity, confidence | Heuristic | Sensible limits, tuned on development years |
| Incentives | Heuristic | One charge and the best of 20 combinations. Not a proven optimum |
| Ranking of the recommendations | Heuristic | A score with chosen factors |
| Learning agent | Approximation | 336 rough situations instead of the exact state |

## What was tested and what was not

**Tested in the simulation**, with results in the [evaluation report](evaluation_report.md):

- forecasts for one hour, one day and one week on 31 weeks, and on three other simulated years,
- detection of 216 problems in eight simulated years that were never used for tuning,
- estimated water use by purpose and answers to what-if questions,
- coordinated schedules on 24 days, made with forecasts and scored with the simulated outcome,
- sharing rules and changed assumptions,
- the learning agent on 400 unseen periods.

**Not tested:**

- anything on real meters or in a real building,
- whether people would follow the recommendations or accept the shares,
- the assumed costs, prices and comfort values,
- the split of indoor use into restrooms, kitchens and other rooms,
- the assumed savings from new fixtures,
- the order of the recommendations.

## Limitations

**Synthetic data.** All readings come from a simulator. The simulator, the models and the detector were written with the same picture of a building
in mind, so the scores are better than they would be in reality. Real leaks, sensors and habits are messier.

**No official utility data.** The project uses no data, tariff or procedure of a utility. Prices are assumptions. Benefits in QAR change when the
prices change.

**Sensor quality.** Missing data and stuck sensors are detected. A meter that slowly drifts looks like a slow leak. A meter that reads
too low hides one.

**Model uncertainty.** Single meters are much harder to predict than the whole district. Intervals of single meters are slightly too narrow. Errors are
largest when routines change, for example at the end of Ramadan, because one year of data shows such a change only once. In the middle range the
leak probability is too confident.

**Building-specific behavior.** Every building needs its own history: at least two weeks for alerts and four weeks for forecasts. Thresholds that work
here may not work in a building with other habits. The Ramadan pattern can only be learned after it has been seen.

**A leak needs an inspection.** The software sees water use, not pipes. It can say that a pattern fits a leak. Legitimate use at night, a new
cooling system or an unrecorded event can look the same. That is why no model result is ever called "confirmed".

**Simulated savings are not real savings.** The plan assumes that every building takes part, that schedules can be moved, that tanks exist and that
comfort costs are known. The saving of 5% is a target that the calculation is told to reach. Real savings need a measurement before and after a change,
corrected for weather and occupancy.

**Game theory needs known costs.** The equilibrium and the fair shares use the true cost functions of all players. In reality owners know only their own
costs and may not tell the truth about them. The operator could not calculate the ideal charge exactly.

**One day at a time.** The optimizer plans a typical day. It does not model pressure, pipe sizes, water age or water quality. Before tank refills are
moved, a specialist has to check water quality and fire reserves.

**Automatic control is risky.** Closing a valve or skipping irrigation automatically could damage equipment or plants, interrupt a kitchen or cause
hygiene problems when water stands still. A false alarm would then have real consequences. The project therefore only gives recommendations, and people
decide.

## What the learning experiment taught

The reinforcement-learning part went through failures that are worth knowing:

- **The reward decides everything.** With a purely quadratic penalty for dry lawns, a slightly dry lawn cost almost nothing. The best policy
  was to let the grass suffer. A linear part in the penalty fixed that.
- **The agent only sees what the state shows.** With coarse soil levels it chose clearly worse actions in some situations. Finer levels
  around the critical 50% soil moisture improved it.
- **A weak opponent makes any agent look good.** Against simple rules the agent wins clearly. After adding rules that use the coordinated plan,
  the advantage disappeared: both reach the same reward. For this problem a short rule is the better choice, because it is easier to check
  and to explain.

## Before real use

A real project would need at least these steps:

1. Permission of the owners, and a check of data protection and security.
2. Several months of real meter data, with known leaks and repairs as a test set.
3. New thresholds for every building, tested on data that was not used for tuning.
4. Real prices, real flexible tasks and real limits, agreed with the people who run the buildings.
5. A trial in which recommendations are only watched, then a trial in which people act on them, with a comparison group.
6. A login, access rights, monitoring and a plan for wrong alarms.
7. No automatic control without an independent safety assessment.
