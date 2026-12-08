import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv('stock_prices.csv', index_col=0)
returns = data.pct_change().dropna()
mean_returns = returns.mean()
cov_matrix = returns.cov()
num_assets = len(mean_returns)

def fitness_function(weights):
    portfolio_return = np.sum(weights * mean_returns)
    portfolio_risk = np.dot(
        weights.T,
        np.dot(cov_matrix, weights)
    )
    lambda_value = 0.5
    fitness = portfolio_return - (
        lambda_value * portfolio_risk
    )
    return fitness

num_particles = 30
max_iterations = 100

w = 0.7
c1 = 2
c2 = 2

particles = []
velocities = []
pbest_positions = []
pbest_scores = []

gbest_position = None
gbest_score = -999999

for i in range(num_particles):
    weights = np.random.rand(num_assets)
    weights = weights / np.sum(weights)
    velocity = np.random.rand(num_assets) * 0.01

    particles.append(weights)
    velocities.append(velocity)
    pbest_positions.append(weights.copy())
    score = fitness_function(weights)
    pbest_scores.append(score)

    if score > gbest_score:
        gbest_score = score
        gbest_position = weights.copy()


best_fitness_history = []
average_fitness_history = []

for iteration in range(max_iterations):

    fitness_values = []
    for i in range(num_particles):
        r1 = np.random.rand(num_assets)
        r2 = np.random.rand(num_assets)

        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (
                pbest_positions[i] - particles[i]
            )
            + c2 * r2 * (
                gbest_position - particles[i]
            )
        )

        particles[i] = (
            particles[i] + velocities[i]
        )
        particles[i] = np.clip(
            particles[i],
            0.05,
            0.30
        )

        particles[i] = (
            particles[i] /
            np.sum(particles[i])
        )

        score = fitness_function(
            particles[i]
        )

        fitness_values.append(score)
        if score > pbest_scores[i]:
            pbest_scores[i] = score
            pbest_positions[i] = (
                particles[i].copy()
            )

        if score > gbest_score:
            gbest_score = score
            gbest_position = (
                particles[i].copy()
            )

    best_fitness_history.append(
        gbest_score
    )

    average_fitness_history.append(
        np.mean(fitness_values)
    )

    print(
        f"Iteration {iteration + 1}/{max_iterations} "
        f"Best Fitness = {gbest_score:.4f}"
    )
print("\nOptimal Portfolio Allocation\n")

for stock, weight in zip(
        mean_returns.index,
        gbest_position
):
    print(f"{stock}: {weight:.4f}")

final_return = np.sum(
    gbest_position * mean_returns
)

final_risk = np.dot(
    gbest_position.T,
    np.dot(
        cov_matrix,
        gbest_position
    )
)

print("\nPortfolio Return:")
print(final_return)
print("\nPortfolio Risk:")
print(final_risk)
print("\nBest Fitness:")
print(gbest_score)

plt.figure(figsize=(10, 5))
plt.plot(
    best_fitness_history,
    label='Best Fitness',
    linewidth=2
)

plt.plot(
    average_fitness_history,
    label='Average Fitness',
    linewidth=2
)

plt.xlabel('Iterations')
plt.ylabel('Fitness')
plt.title(
    'PSO Portfolio Optimization Convergence'
)

plt.legend()
plt.grid(True)
plt.show()
plt.figure(figsize=(8, 8))
plt.pie(
    gbest_position,
    labels=mean_returns.index,
    autopct='%1.1f%%'
)

plt.title(
    'Optimal Portfolio Allocation'
)

plt.show()
plt.figure(figsize=(10, 5))
plt.bar(
    mean_returns.index,
    gbest_position
)

plt.xlabel('Stocks')
plt.ylabel('Allocation Weight')
plt.title(
    'Portfolio Allocation Bar Chart'
)

plt.grid(True)
plt.show()