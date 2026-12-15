"""Trace when fictional spread-direction labels become observable."""

import argparse

SPREADS = (3, 4, 5, 4, 6, 6, 5, 7, 7, 6)
FIRST_TEST_SESSION = 6


def trace(spreads, first_test_session, horizon):
    """Yield the origin, its known spread, label session, direction, and use."""
    for origin, current in enumerate(spreads, start=1):
        label_session = origin + horizon
        if label_session > len(spreads):
            yield origin, current, None, None, "not yet labeled"
            continue

        subsequent = spreads[label_session - 1]
        direction = "flat"
        if subsequent > current:
            direction = "rise"
        elif subsequent < current:
            direction = "fall"

        if origin >= first_test_session:
            use = "test"
        elif label_session < first_test_session:
            use = "train"
        else:
            use = "exclude across split"

        yield origin, current, label_session, direction, use


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=2, help="Number of sessions ahead.")
    args = parser.parse_args()
    if not 1 <= args.horizon < len(SPREADS):
        parser.error(f"--horizon must be between 1 and {len(SPREADS) - 1}.")

    print(f"First test session: {FIRST_TEST_SESSION}; horizon: {args.horizon}")
    print(f"{'Origin':>6} {'Known spread':>12} {'Label known':>11} {'Direction':>9}  Use")
    for origin, current, label_session, direction, use in trace(SPREADS, FIRST_TEST_SESSION, args.horizon):
        print(f"{origin:>6} {current:>12} {str(label_session or '-'):>11} {direction or '-':>9}  {use}")


if __name__ == "__main__":
    main()
