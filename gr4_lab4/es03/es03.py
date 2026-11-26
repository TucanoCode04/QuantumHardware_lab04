"""
Lab 4 - Exercise 3: Luggage (knapsack) problem as a QUBO.

x_i = 1 if object i is taken.

Objective (maximize preferences -> minimize the negative):
    f(x) = - sum_i p_i * x_i

Constraint:  sum_i w_i * x_i <= W_max
Turned into an equality with a slack variable S in [0, W_max]:
    sum_i w_i * x_i + S = W_max
S is binary-encoded with m = ceil(log2(W_max + 1)) bits:  S = sum_k 2^k * s_k
(with m bits S can exceed W_max; harmless, it would require a negative total weight).

Penalty:
    P(x, s) = ( sum_i w_i*x_i + sum_k 2^k*s_k - W_max )^2

QUBO:
    F(x, s) = f(x) + M * P(x, s)

Choice of M: violating the constraint can gain at most sum_i p_i preference points,
while (integer weights) any violation costs at least M * 1^2.
So M = sum_i p_i + 1 guarantees that a violation never pays off.
"""

import os

import numpy as np
from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- read input ----------
with open(os.path.join(HERE, "objects.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_obj, W_max = map(int, lines[0].split())
p = []
w = []
for line in lines[1:]:
    p_i, w_i = map(int, line.split())
    p.append(p_i)
    w.append(w_i)

print(f"n_obj: {n_obj}, W_max: {W_max}")
print(f"preferences: {p}")
print(f"weights:     {w}")

# ---------- QUBO model ----------
x = [boolean_var(f"x_{i}") for i in range(n_obj)]

m = int(np.ceil(np.log2(W_max + 1)))
s = [boolean_var(f"s_{k}") for k in range(m)]

total_weight = sum(w[i] * x[i] for i in range(n_obj))
slack = sum(2 ** k * s[k] for k in range(m))
P = (total_weight + slack - W_max) ** 2

f = -sum(p[i] * x[i] for i in range(n_obj))

M = sum(p) + 1
model = f + M * P

print(f"slack bits: {m}, M = {M}")

# ---------- solve ----------
# Many anneals: with a large M the landscape is rugged and a single run easily gets
# stuck in a local minimum (1 anneal -> 10, 100 anneals -> 17 in ~9/10 runs,
# 500 anneals -> 17 in 10/10 runs). A smaller M (e.g. 3-5) also finds 17 reliably,
# but loses the guarantee that violating the constraint never pays off.
results = anneal_qubo(model, num_anneals=500)
state = results.best.state

print("\nBest energy:", results.best.value)

# ---------- check the solution ----------
taken = [i for i in range(n_obj) if state[f"x_{i}"] == 1]
weight = sum(w[i] for i in taken)
preference = sum(p[i] for i in taken)
S_value = sum(2 ** k * state[f"s_{k}"] for k in range(m))

print(f"Objects taken: {taken}")
print(f"Total weight:     {weight} / {W_max}")
print(f"Total preference: {preference}")
print(f"Slack S = {S_value}  (weight + S = {weight + S_value})")
print(f"Weight constraint respected: {weight <= W_max}")
