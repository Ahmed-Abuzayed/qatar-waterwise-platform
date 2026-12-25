# Demo script (5 minutes)

The numbers below belong to the default data (seed 42). Everything on the screen is simulated, so say that first.

**Before you start**

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 and wait until the page "Overview" is complete. If the app shows "Welcome to Qatar WaterWise", press the button and
wait about a minute.

## 1. The problem (0:00)

**Show:** Overview

> "This is a fictional district in Doha with a hotel, two towers, a school, a mall and three green areas. All data is simulated, and the project is a
> prototype for decision support, not an official system. A manager sees a rising water bill and asks: why, and what should I do first?
> The answer is at the top: the district used 8% more than expected, and four alerts need action."

## 2. Why did use increase? (0:40)

**Click:** in "Needs attention", the first entry "Irrigation outside the schedule"

> "Every alert explains itself. This park was irrigated from 11:00 to 13:00, although nothing was scheduled. The flow looks like a normal
> cycle, so the program suspects the controller and not a leak."

**Click:** in the list, the entry for "Guest rooms"

> "This one is harder. At night the flow rose slowly for 12 nights. The number of guests is normal, so it fits a leak. The program says 'possible leak'
> and never 'confirmed', because only an inspection can confirm it."

**Click:** "Ended", then the entry "Confirmed leak" in Tower A

> "Here an inspection was recorded, also simulated, and only then the status changed."

## 3. What happens next? (1:40)

**Click:** Forecast

> "This is the forecast for the next 24 hours with a 90% interval. In a test on 31 weeks that the models had not seen, the error for the next day was
> 5.2%. Simply repeating last week would have been off by 7.5%."

## 4. What should we do first? (2:10)

**Click:** Savings

> "The actions are ranked. Each one shows how much water it saves, what it costs, how sure we are, and also what speaks against it. The first is a
> cheap repair with a large effect."

## 5. Why should the buildings cooperate? (2:40)

**Click:** Cooperation

> "All buildings share one supply limit. If everyone plans only for themselves, we get a Nash equilibrium: the peak falls by 36% on this day.
> With a common plan it falls by 48% and the district saves 5% of its water. But one owner would lose by joining, so the program calculates
> a fair share with the Shapley value and checks that no group would be better off alone."

## 6. What if tomorrow is different? (3:30)

**Click:** Simulator, then "Heat wave", then "Optimize District"

> "Six degrees hotter and 15% more irrigation. The demand model recalculates the day, and the optimizer moves irrigation, cleaning and tank refills. The
> peak falls from 57 to 29 cubic meters per hour. The app also warns that this day would be hotter than anything in the data."

## 7. Can we trust it? (4:20)

**Click:** Method and results

> "I tested the detector on eight simulated years that I never used for tuning. It found 97% of the problems, and 88% of its alerts were right. This page also
> shows where the methods are weak. Real buildings are messier than my simulator, so the next step would be real meter data."

## Likely questions

**Is this real data from Qatar?**
No. Everything is simulated, apart from the average monthly temperature. There is no connection to Kahramaa or any other organization.

**Why not use deep learning?**
There is one year of data for ten meters. Simple models are easier to check, and the evaluation compares them with even simpler baselines. More
complexity needs evidence that it helps.

**Is machine learning needed here?**
For the forecast it helps clearly. For the alerts only a little: rules and statistical charts find the same problems, and the Isolation Forest mainly raises
some alerts earlier. The [evaluation](evaluation_report.md#is-the-combination-worth-it) compares both.

**Is the price of anarchy of 1.010 not disappointing?**
No. It means that independent decisions are only 1.0% more expensive than the best plan, because most of the cost is water that is needed anyway.
Coordination still matters: it lowers the peak and saves more water.

**Why does the fair split have a lower fairness index than the central plan?**
The index only measures how equal the gains are. Landscape Services can move more of its water use than any other owner, so it contributes the
most and gets the most. Under the central plan without payments it would gain less than alone and have no reason to join.

**Did reinforcement learning help?**
The agent beat simple rules, but not rules that use the coordinated plan. For this problem a short rule is the better choice.

**Could the system close a valve by itself?**
It could be built, but it should not be. A false alarm could damage equipment or cause hygiene problems. The project only recommends.

**What would you do with real data?**
First check the data quality, then learn the normal use of each building, set new thresholds and compare the alerts with real repairs. The
[limitations](methodology_limitations.md#before-real-use) list the steps.

## Shorter version (90 seconds)

Overview, first alert, Savings, Simulator with "Heat wave" and "Optimize District". End with the sentence: "All of this is simulated, and the
evaluation page shows how well it worked."
