import os

from qubovert import boolean_var
from qubovert.sim import anneal_qubo

HERE = os.path.dirname(os.path.abspath(__file__))


# Read input
with open(os.path.join(HERE, "clauses.txt"), "r") as file:
    lines = [line for line in file.read().splitlines() if line.strip()]

n_vars, n_clauses = map(int, lines[0].split())
clauses = [tuple(map(int, line.split())) for line in lines[1:]]

print(f"n_vars: {n_vars}, n_clauses: {n_clauses} (read {len(clauses)})")


# Variables
x = [boolean_var(f"x{i}") for i in range(1, n_vars + 1)]


def u(lit):
    v = x[abs(lit) - 1]
    return v if lit < 0 else 1 - v


# QUBO model
M = 2
model = 0
for k, (l1, l2, l3) in enumerate(clauses):
    y = boolean_var(f"y{k}")
    a, b, c = u(l1), u(l2), u(l3)
    model += a * y + M * (b * c - 2 * b * y - 2 * c * y + 3 * y)

print(f"QUBO variables: {model.num_binary_variables} "
      f"(= {n_vars} x + {len(clauses)} y)")


# Solve
results = anneal_qubo(model, num_anneals=100)
state = results.best.state

print("\nBest energy:", results.best.value)


# Check the solution on the clauses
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
