"""
Lab 4 - Exercise 5: Max 3-SAT as a QUBO with ONE auxiliary variable per clause.

Formulation
-----------
For each literal define its "is it false?" factor u (0/1):
    positive literal  x  ->  u = 1 - x
    negated literal  ¬x  ->  u = x

A clause (l1 v l2 v l3) is unsatisfied only when all literals are false, so its
cost is the cubic term  u1*u2*u3  (1 if broken, 0 if satisfied).

To make it quadratic we introduce one auxiliary variable y per clause that should
equal u2*u3 (Rosenberg substitution):
    cost      = u1*y                                   (quadratic)
    penalty   = u2*u3 - 2*u2*y - 2*u3*y + 3*y          (0 iff y == u2*u3, else >= 1)
    g_clause  = u1*y + M*penalty

Each u is linear in x, so g_clause is quadratic for every combination of negations.
With M = 2 the minimum (over y) of g_clause is exactly 1 for a broken clause and 0
for a satisfied one, so the total energy = number of unsatisfied clauses.

Variables: n boolean variables + 1 auxiliary per clause  ->  n + c
(instead of n + 2c with the slack-variable approach).
"""

import os

from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------- read input ----------
with open(os.path.join(HERE, "clauses.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_vars, n_clauses = map(int, lines[0].split())
clauses = [tuple(map(int, line.split())) for line in lines[1:]]

print(f"n_vars: {n_vars}, n_clauses: {n_clauses} (read {len(clauses)})")


# ---------- variables ----------
x = [boolean_var(f"x{i}") for i in range(1, n_vars + 1)]   # x1 ... xn


def u(lit):
    """'Is this literal false?' as a 0/1 expression."""
    v = x[abs(lit) - 1]          # file numbers variables from 1
    return v if lit < 0 else 1 - v


# ---------- QUBO model ----------
M = 2
model = 0
for k, (l1, l2, l3) in enumerate(clauses):
    y = boolean_var(f"y{k}")     # one auxiliary variable per clause
    a, b, c = u(l1), u(l2), u(l3)
    model += a * y + M * (b * c - 2 * b * y - 2 * c * y + 3 * y)

print(f"QUBO variables: {model.num_binary_variables} "
      f"(= {n_vars} x + {len(clauses)} y)")


# ---------- solve ----------
results = anneal_qubo(model, num_anneals=100)
state = results.best.state

print("\nBest energy:", results.best.value)


# ---------- check the solution directly on the clauses ----------
assignment = {i: state[f"x{i}"] for i in range(1, n_vars + 1)}


def literal_true(lit):
    return assignment[abs(lit)] == 1 if lit > 0 else assignment[abs(lit)] == 0


satisfied = [any(literal_true(l) for l in clause) for clause in clauses]

print("Assignment:", " ".join(f"x{i}={v}" for i, v in assignment.items()))
for clause, ok in zip(clauses, satisfied):
    print(f"  {clause}: {'satisfied' if ok else 'NOT satisfied'}")

n_sat = sum(satisfied)
print(f"\nSatisfied clauses: {n_sat}/{len(clauses)}")
print("Energy == number of unsatisfied clauses:",
      results.best.value == len(clauses) - n_sat)
