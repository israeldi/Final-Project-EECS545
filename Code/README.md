# Pairs-trading notebooks and backtest source

These archived Team KIWY files accompany the University of Michigan EECS 545 study. The [report reading guide](https://github.com/israeldi/Final-Project-EECS545/tree/master/Final%20Paper) points to the methods, classification results, and historical portfolio comparison.

- [Pair-selection notebook](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/pair_selection_on_SP500.ipynb) shows principal-component analysis, density-based clustering, and cointegration screening.
- [Spread-direction classification notebook](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/ml_for_classification.ipynb) shows random forest, gradient boosting, and logistic regression. The notebook retains the historical output cells.
- [LSTM experiments](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/545%20Project%20LSTM/LSTM.ipynb) record the recurrent-model work discussed separately in the report.
- [Backtest script](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/algo_code.py) contains the historical Quantopian integration. The two screening and classification notebooks expect the historical `SP500_constitutes_modified.csv` input when executed.

## Load the archived notebook input

The [original archived CSV](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/545%20Project%20LSTM/SP500_constitutes_modified.csv) is in `Code/545 Project LSTM/`. From `Code/` in a local checkout, copy it beside the notebooks, then open the notebooks with `Code/` as the working directory.

```sh
cp -n "545 Project LSTM/SP500_constitutes_modified.csv" ./SP500_constitutes_modified.csv
```

The pinned notebooks let you inspect the archived analysis and saved outputs in GitHub. [Original report (PDF)](https://israeldi.github.io/coursework/EECS545/545_Final_Project.pdf)
