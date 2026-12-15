# Final Project EECS545
 Final Project EECS 545 Team KIWY

This Fall 2019 University of Michigan project compared methods for selecting stock pairs and classifying spread direction. The [pairs-trading project page](https://israeldi.github.io/projects/pairs-trading-machine-learning/) links the team’s report, poster, and pinned notebooks, and explains the historical comparison.

## Original report, poster, and notebooks

- [Read the original team report (PDF)](https://israeldi.github.io/coursework/EECS545/545_Final_Project.pdf) for the research question, comparison methods, and historical results.
- [View the project poster (PDF)](https://israeldi.github.io/coursework/EECS545/Final_Project_Poster.pdf) for the project overview and team credits.
- Follow [the stock-pair selection notebook](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/pair_selection_on_SP500.ipynb) for the clustering and pair-screening steps, then open [the spread-direction classification notebook](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/ml_for_classification.ipynb) for the model comparison.

## Worked example for a chronological split

[Trace exactly when each spread label becomes observable](lessons/spread-label-boundary/) using two forecast horizons and a fictional time series. The exercise shows which training rows cross the test boundary. [Follow updates in an Atom reader](https://github.com/israeldi/Final-Project-EECS545/commits/master/lessons/spread-label-boundary.atom).

## Related Python practice

[Check which rows can train a time-series model](https://github.com/israeldi/israeldi/tree/main/time-series-label-gap) with a fictional example that shows how a label’s availability affects a chronological split.

[Compare realized volatility across sampling intervals](https://gist.github.com/israeldi/1a57e70e4f755532620b3f61cd9182d5) with a short Python example using two fictional price paths. [Subscribe to free Python and R lessons](https://israeldi.github.io/portfolio-release-feed/learning.xml) in a feed reader.
