# Astra stereo service follow-up

[Episode index](episodes.csv) · [Raw scores](raw/recheck/) · [47 decisions](recheck.jsonl.gz) · [Service requests](service.csv) · [Original 460 episodes](../episodes.csv)

We repeated each of the four unsuccessful Astra episodes whose full planner
session fell inside the [stereo interruption](../README.md#service-conditions).
The fifth unsuccessful Astra episode finished before the interruption.
We repeated each selected layout once. The [reported results](../scored.csv)
use all four repeats in place of the corresponding first attempts, including
the two repeats that scored zero. The other 226 Astra records are unchanged.

| Task | Layout | Original score | Follow-up score | Steps / limit | Stereo responses | Auto-fused frames |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deposit_coin` | 0 | 20 | **100** | 168 / 300 | 31 | 9 |
| `play_Xylophone` | 0 | 0 | **0** | 500 / 500 | 12 | 2 |
| `play_Xylophone` | 2 | 0 | **100** | 206 / 500 | 6 | 1 |
| `play_Xylophone` | 3 | 0 | **0** | 500 / 500 | 7 | 1 |

The model and reasoning effort, policy files, benchmark, seed and layout
IDs were unchanged. Each simulator had a dedicated local perception GPU
in place of the shared relay. All 56 logged stereo requests returned
HTTP 200. The slowest took 3.096 seconds. Every episode recorded at least
one newly fused frame. The four original episodes recorded none.
We verified all 12 follow-up videos by decoding 4,134 frames in total.
No planner retries, tool timeouts or service errors appeared in these runs.

Two episodes succeeded on the repeat. The two remaining failures reached
the step limit. The Astra precision mean changed from 90.50 to 95.00,
the four-dimension mean from 97.46 to 98.58 and successes from 225 to 227.
We selected only prior failures, and the planner generated
new action sequences. Even the initial rendered frames differed slightly
between runs with the same layout.

To compare the runs, join [episodes.csv](episodes.csv) to the Astra rows
in [the original index](../episodes.csv) on `task`, `seed` and `layout_id`.
The `source` column is relative to its own index. Each row in
[service.csv](service.csv) gives the local response time (UTC+8),
endpoint, HTTP status and elapsed time in seconds. One fused frame can
require several requests.
