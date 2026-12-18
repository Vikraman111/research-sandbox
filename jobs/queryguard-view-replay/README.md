# queryguard-view-replay (Idea #7)
Zero model calls. Implements the team's 5-step fix on BIRD mini-dev (6 DBs, 20 questions, 2 models):
1. detect changed columns (value diff of every column, before vs after) + saved-query replay
2. discover where the meaning moved (direct column / affine / sum-diff / join to a new table)
3. compatibility views exposing the original schema
4. verify: mapping must reproduce old values on the discovery half AND the held-out half of rows; then
   differential execution on two independently migrated copies (A, B)
5. replay the original cached SQL unchanged (`cached_A.csv`, from run queryguard-bird-pilot-20261217-2112)

Migration families: copy (the pilot's), unit (x100 / x1000), split (base + extra), moved (side table).
Deferred: category-code remap (none of the 6 target columns is categorical).
Interfaces: raw (stale), known (oracle views; labelled baseline), auto (discovered views).
Discovery never sees questions, gold SQL, TARGETS or the known mapping.
A synthetic self-test runs first; its results are reported separately and are NOT BIRD results.
Outputs: results.json (summary, selftest, replay_detection), discovery.json, items.csv.
Run: `python main.py --out OUT`
