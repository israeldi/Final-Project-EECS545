# Keep future spread labels out of a chronological training split

The [University of Michigan EECS 545 classification notebook](https://github.com/israeldi/Final-Project-EECS545/blob/2644171329b5d9f1af58c7a4e4c37fd2291743cb/Code/ml_for_classification.ipynb) uses lagged features and a chronological split. This companion exercise uses fictional spread values to isolate one decision that comes before fitting a model. When can you first know the label for a given row?

## Try the two-session example

From the cloned repository, run this with Python 3. The exercise uses only the standard library and synthetic values.

```sh
python3 lessons/spread-label-boundary/trace_split.py
```

At each origin, the current spread is known. The label is the direction from that spread to the one two sessions later. These checkpoints show why splitting only on a row’s origin can admit a training label from the test period.

| Origin | Spread at origin | Spread two sessions later | When the label becomes known | Use |
| ---: | ---: | ---: | ---: | --- |
| 2 | 4 | 4 | 4 | Train. The label is flat. |
| 4 | 4 | 6 | 6 | Exclude. Session 6 starts the test period. |
| 5 | 6 | 5 | 7 | Exclude. The label still comes from the test period. |
| 6 | 6 | 7 | 8 | Test. The origin is in the test period. |
| 9 | 7 | — | — | Wait for a later observation. |

The training set is fixed before seeing any observation from session 6. The script admits a training row only if its label becomes observable **before** the first test session. It prints the final two origins without labels because the corresponding later observations are outside this example.

Try `python3 lessons/spread-label-boundary/trace_split.py --horizon 1`. With one session ahead, only origin 5 crosses the boundary. Origin 9 now has enough information for a test label, while origin 10 still lacks a later observation.

The synthetic exercise demonstrates label timing. The [original project and report](https://israeldi.github.io/projects/pairs-trading-machine-learning/) describe the team’s models and historical evaluation.

[Follow updates to this exercise in an Atom reader](https://github.com/israeldi/Final-Project-EECS545/commits/master/lessons/spread-label-boundary.atom).
