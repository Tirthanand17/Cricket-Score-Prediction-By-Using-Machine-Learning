# Sportmonks DLS null-payload handling

Sportmonks fixture responses include `localteam_dl_data` and `visitorteam_dl_data` objects even for ordinary matches. The documented non-DLS shape contains null values for `score`, `overs`, and `wickets_out`.

The live adapter must therefore not treat the mere presence/truthiness of those dictionaries as evidence of a revised target. A chase is marked revised only when D/L data contains meaningful score/overs values, or the fixture status/note explicitly identifies DLS/DL/Duckworth-Lewis.

This prevents standard chases from being incorrectly blocked as `revised_target_not_supported`, while keeping genuine revised-target chases outside the frozen T20 innings-2 model contract.
