"""Quantum research engine (experimental, research-only).

Isolated from the live bot: nothing here is imported by the live engine,
the paper accounts or the dashboard. Deleting this package changes nothing
else. All circuits run on an exact statevector simulator written in numpy
(simulator.py); there is no hardware backend and no order placement.
"""
