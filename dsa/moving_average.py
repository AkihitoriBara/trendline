"""
Sliding-Window Moving Average Using collections.deque
-----------------------------------------------------
Computes a trailing moving average of window size k in O(n) time and O(k) space:
- Each new element is appended to the right of the deque and added to `running_sum`.
- When the deque exceeds size k, the oldest element is popped from the left and
  subtracted from `running_sum`.
- At each step i, the moving average is `running_sum / len(window)`, which matches
  the SQL window function:
      AVG(value) OVER (ORDER BY period ROWS BETWEEN k-1 PRECEDING AND CURRENT ROW)
"""

from collections import deque


def sliding_window_moving_average(values, window_size: int) -> list[float]:
    """
    Compute the trailing moving average over `values` using a deque sliding window.

    Parameters
    ----------
    values : iterable of float
        Time-ordered series values.
    window_size : int
        Maximum number of elements k in the trailing window (k >= 1).

    Returns
    -------
    list[float]
        Moving average at each index i (averaging min(i + 1, k) values).
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")

    window = deque()
    running_sum = 0.0
    averages = []

    for val in values:
        num = float(val)
        window.append(num)
        running_sum += num

        # Maintain at most `window_size` elements in the deque
        if len(window) > window_size:
            oldest = window.popleft()
            running_sum -= oldest

        averages.append(running_sum / len(window))

    return averages
