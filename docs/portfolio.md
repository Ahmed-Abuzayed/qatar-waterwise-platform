# Portfolio texts

Texts about this project for a profile, a resume and an interview. Every percentage comes from `evaluation/results/summary.json`, and a test checks
that they match.

**All results come from simulated data. Keep that statement when you shorten a text.**

## LinkedIn post

```text
Why did our water use go up? How much will we need tomorrow?
And which action saves the most water with the least disruption?

I built Qatar WaterWise, a prototype that answers these questions for a fictional district in Doha:
a hotel, two residential towers, a school, a mall and irrigated areas.

What it does:
- Forecasts water demand for the next hour, day and week
- Finds leaks, wrong irrigation and broken sensors, and explains every alert in plain words
- Plans irrigation, cleaning and tank refills for all buildings together
- Uses game theory to share the savings fairly

How well does it work? So far only in simulation:
- 5.2% error for the next day, against 7.5% for repeating last week
- 97% of 216 simulated problems found, and 88% of the alerts were right
- 48% lower peak demand with a coordinated plan, against 35% if every building optimizes alone

Two results that are less impressive, but worth knowing:
- In total cost, independent decisions were only 1.0% worse than the best joint plan
- A reinforcement-learning agent did not beat simple rules that use the coordinated plan

The data is synthetic, the prices are assumptions, and nothing was measured in a real building.
The next step would be real meter data, and I expect lower scores there.

Built with Python, scikit-learn, FastAPI, Streamlit and SQLite, with the help of an AI coding assistant.
Code, method and full evaluation: https://github.com/Ahmed-Abuzayed/qatar-waterwise-platform

#WaterConservation #MachineLearning #GameTheory #Python #Qatar
```

## Resume bullets

- Built an explainable decision-support prototype for district water management in Python (scikit-learn, FastAPI, Streamlit, SQLite) with demand
  forecasts, leak detection and ranked conservation actions, running on synthetic data and covered by more than 350 automated tests.
- On simulated data, reduced the next-day demand forecast error from 7.5% (repeating last week) to 5.2% in a 31-week rolling test, and detected 97%
  of 216 faults at 88% precision in eight held-out years.
- Modeled the shared peak demand of six building owners as a weighted potential game and computed the Nash equilibrium, the social optimum and
  Shapley-value shares. In simulation, coordination cut the peak by 48%, against 35% for independent decisions.

## 60-second interview explanation

> Buildings often notice a leak only when the bill arrives. I wanted to know whether software could explain a rise in water use and say what to do
> first. I had no real meter data, so I simulated a district with a hotel, two towers, a school, a mall and irrigated areas.
>
> A demand model learns what is normal from people, weather and schedules. Rules, statistics and machine learning check everything above that,
> and each alert says why it was raised. In eight simulated years that were not used for tuning, it found 97% of the problems.
>
> The most interesting part is cooperation. The buildings share one supply limit. If each one plans alone, the peak falls by 35%. With a common plan
> it falls by 48%, and the Shapley value shares the gain so that no group is better off leaving.
>
> It is a prototype on synthetic data. The next step is a test with real meters, and I would expect lower scores there.

## What the results do not show

- **48% is the hourly peak, not the water saved.** The plan saves about 5% of the water, because the calculation is told to reach that target.
- **Nothing was deployed.** No organization in Qatar was involved.
- **No real leak was confirmed.** The confirmed leak in the demo is part of the simulation.
- **The comparisons are with simple baselines**, not with commercial products.
