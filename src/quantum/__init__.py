"""Quantum route solvers.

grover   stage 1: Grover search, which makes every valid route equally likely
qaoa     stage 2: QAOA with the Grover mixer (GM-QAOA), and standard QAOA to compare
noise    noise models and fake devices (not implemented yet)

Use them as modules, e.g. ``from src.quantum import grover, qaoa``.
"""
