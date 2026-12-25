# Build plan and progress log

The working plan for Qatar WaterWise, updated after every major stage. The result is summarized in the [final status](final_status.md).

## Ground rules

1. All consumption, occupancy and price data is synthetic or assumed, and labeled as such everywhere it appears.
2. No result in the README or in the report is typed by hand. `scripts/run_evaluation.py` writes them, and a test compares the portfolio texts with the
   saved results.
3. The analysis never reads the hidden parameters or the true labels of the simulator. They are used only for scoring.
4. Detector thresholds are chosen on development years and reported on held-out years.
5. A leak is only ever "confirmed" by a recorded inspection, never by a model.

## Key design decisions

| Decision | Reason |
|---|---|
| Twelve months of hourly data (October 2025 to September 2026) | Covers all seasons, Ramadan, school holidays and the summer peak. The brief asks for at least six months |
| Six water users: five buildings and a landscaping company with three irrigation zones | Matches the requested district and gives the game a clear set of players |
| One meter per zone, no sub-meters | Realistic. The split by purpose has to be an honest estimate that can be scored against the simulator |
| One demand model for the split by purpose, the reasons for changes, the detection and the scenarios | One explanation for the whole product instead of four separate models |
| One forecast model per horizon that predicts all hours directly | Every forecast uses only information that existed at least that many hours earlier |
| The average of two models is the default forecast | Another model replaces it only if it was clearly better in the weekly test |
| Weighted potential game with a quadratic network cost | It has exactly one Nash equilibrium, which can be computed and checked |
| The district operator is a player in the cooperative game | The operator pays for overload, so it has to take part when the savings are shared |
| Own small NumPy solver, checked against SciPy in the tests | Solves the problems of 128 groups at once and proves how close each result is to the optimum |
| Tabular Q-learning in a small simulation | Small enough to inspect. It is compared with rules and with an optimizer on the same days |

## Stages

- [x] 1. Inspect the workspace
- [x] 2. Build plan
- [x] 3. Synthetic data generator, data check, preprocessing
- [x] 4. Database
- [x] 5. Minimum working dashboard
- [x] 6. Demand model and forecasting
- [x] 7. Anomaly detection
- [x] 8. Explainable recommendations
- [x] 9. District optimization
- [x] 10. Game-theory analysis
- [x] 11. Reinforcement-learning extension
- [x] 12. API
- [x] 13. Tests
- [x] 14. Full evaluation
- [x] 15. Visual design
- [x] 16. Documentation and portfolio texts
- [x] 17. Final end-to-end test
- [x] 18. Final status report

## Progress log

Work took place on 24 and 25 December 2026.

| Stage | Problems found | Solution |
|---|---|---|
| Data, database, first dashboard | - | - |
| Demand model and forecasting | The model expected too much night use in summer, so the drift chart kept signaling | Better weather terms in the demand model. The night error is now mostly below 50 L/h |
| Detection | Stuck meters and new routines were judged wrongly | Separate handling for both. Thresholds chosen on development years only |
| Optimization and game theory | The first solver needed 14,116 steps for the 128 groups | New solver with a certified error bound: 60 steps |
| Learning agent | The first agent saw soil moisture in steps that were too coarse. The simple rules were an easy opponent | Finer steps, and a second set of rules that uses the coordinated plan. The agent does not beat these rules |
| API and tests | The tests showed that the constant flow of the cooling plant was counted as "unknown" | It now counts as cooling |
| Evaluation | After a change of the irrigation program the forecast followed only half way | Past use is compared only within the same irrigation state. The next-day error of the irrigation zones after a change fell from 11.6% to 5.7% (March) and from 9.5% to 5.1% (May) |
| Dashboard | Cut-off tables, overlapping labels, cards too narrow on tablets and phones | Fixed after looking at every page in light and dark mode and on small screens |
| Containers | Rounding showed 99.96% as 100% | Two more digits near 100% |
| Documentation | A database made from another seed stored the wrong seed. The API sent 14 digits for estimates | The seed is saved with the data. The API rounds to six digits |
| Final test in new clones | Three tests failed only in the complete run, because an earlier test left a changed price behind. The dashboard answered the whole network. Some texts were cut off on small screens | Tests are independent of each other and of local settings. The dashboard only answers on your own computer. Texts wrap |
| Last comparison with the brief | The API documentation had example requests for only three endpoints and no example answers. The report did not show the fairness across buildings | [API guide](api.md) with a request and a real answer for every endpoint. The fairness index is in the report and explained in the app |

After each stage the tests were run and the errors were fixed before the next stage started. The commit history of this repository starts when most of the
analysis was already finished.
