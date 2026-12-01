"""Quantum route solvers.

grover   stage 1: Grover search, which makes every valid route equally likely
qaoa     stage 2: QAOA with the Grover mixer (GM-QAOA)
noise    stage 3: the circuits on noisy devices (depolarizing noise, FakeFez)

Use them as modules, e.g. ``from src.quantum import grover, qaoa``.
"""
