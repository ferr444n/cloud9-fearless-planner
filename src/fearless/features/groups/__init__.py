"""Feature groups: one module each, all updated together by `FeatureState.update`.

- `patch`: champion rates on this patch, starting from the previous patch, and pick/ban priority
- `player`: each player's champions, results, lane lead and rating, by player ID
- `synergy`: champion pairs in a team, lane matchups, and player duos
- `opponent`: what a team picks and bans by phase, draft slot and opponent

Same leakage rule as the rest of the state: read before `update`, never after. Small samples are
always pulled toward a wider average; the number of games behind a value is kept to show it.
"""
