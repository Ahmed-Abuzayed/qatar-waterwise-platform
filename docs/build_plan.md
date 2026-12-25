# Build plan and progress log

This file is the working plan for Qatar WaterWise. It is updated after every major stage so
the build can resume from any point. The final state is summarized in
[final_status.md](final_status.md).

## Ground rules

1. All consumption, occupancy and price data is synthetic or assumed, and labeled as such
   everywhere it appears.
2. No number in the README, report or portfolio text is typed by hand. Results are written by
   `scripts/run_evaluation.py` and injected into the documents.
3. The analytics never read the simulator's hidden parameters or its ground-truth labels. Ground
   truth is used only for scoring.
4. Detector thresholds are chosen on development seeds and reported on held-out seeds.
5. A leak is only ever "confirmed" by a recorded inspection, never by a model.

## Key design decisions

| Decision | Reason |
|---|---|
| Twelve months of hourly data (October 2025 to September 2026) | Covers a full seasonal cycle, including Ramadan, school holidays and the summer peak. The brief asks for at least six months. |
| Six water users: five buildings plus a landscaping operator that runs three irrigation zones | Matches the requested district and gives the game a clear set of players. |
| One meter per zone, no end-use sub-meters | Realistic, and it forces the decomposition to be an honest estimate that can be scored against the simulator. |
| One interpretable structural demand model shared by decomposition, driver attribution, anomaly residuals and what-if scenarios | One explanation for the whole product instead of four disconnected models. |
| Direct multi-horizon forecasting with horizon-safe features | Every forecast uses only information that existed at least H hours earlier, so there is no leakage. |
| Quadratic congestion game | It has an exact potential function and a unique Nash equilibrium, so the equilibrium can be computed and verified rather than asserted. |
| The district operator is a player in the cooperative game | The operator bears the overload cost, so it must be at the table for the savings to be shared consistently. |
| Small NumPy solver, checked against SciPy in the tests | Fast enough for 128 coalition problems at once, no extra solver dependency. |
| Tabular Q-learning on a small simulated environment | Small enough to inspect and explain. Compared with optimization on the same episodes. |

## Stages

- [ ] 1. Inspect the workspace
- [ ] 2. Build plan
- [ ] 3. Synthetic data generator, validation, preprocessing
- [ ] 4. Database
- [ ] 5. Minimum working dashboard
- [ ] 6. Structural model and forecasting
- [ ] 7. Anomaly detection
- [ ] 8. Explainable recommendations
- [ ] 9. District optimization
- [ ] 10. Game-theory analysis
- [ ] 11. Reinforcement-learning extension
- [ ] 12. API
- [ ] 13. Tests
- [ ] 14. Full evaluation
- [ ] 15. Visual design
- [ ] 16. Documentation and portfolio materials
- [ ] 17. Final end-to-end test
- [ ] 18. Final status report

## Progress log

Each entry records what was built, what was tested, what failed and how it was fixed.
