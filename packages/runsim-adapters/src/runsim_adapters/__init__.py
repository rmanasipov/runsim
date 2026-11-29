"""
Adapters that run reservoir simulators from an Eclipse deck and return Eclipse result files.

Kept free of any web-service code so it can move into ``runsim`` unchanged: it depends on numpy and resfo
only, plus each simulator's own package when that adapter is used.
"""
