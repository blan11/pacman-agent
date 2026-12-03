"""Strategy-independent movement and survival primitives built on ctflab.maps.

- navigation: actions between cells, shortest-path steps, BFS around blocked cells.
- safety: threat filtering, arrival races, safe escape routes, pocket checks, time-to-return.

Functions take explicit threat positions so they work with seen ghosts today and with believed
positions once a tracker exists. Strategy choices (when to bank, how much risk) stay in policies.
"""
