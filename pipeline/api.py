"""Retry Adaption launch calls on 429 (launch requests are rate limited; estimates count too)."""
import re
import sys
import time

from adaption import RateLimitError


def with_retry(fn, *args, tries=6, **kwargs):
    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except RateLimitError as e:
            m = re.search(r"Retry after (\d+) seconds", str(e))
            wait = int(m.group(1)) + 15 if m else 120 * (attempt + 1)
            print(f"rate limited, sleeping {wait}s (attempt {attempt + 1}/{tries})", file=sys.stderr, flush=True)
            time.sleep(wait)
    return fn(*args, **kwargs)
