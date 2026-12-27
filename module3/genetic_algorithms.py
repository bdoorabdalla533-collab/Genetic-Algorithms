#!/usr/bin/env python3
"""Optimize the antenna frequencies of Forty2 with a genetic algorithm."""

import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

MIN_FREQ = 45.0
MAX_FREQ = 50.0
GENES = 4
LOCATIONS = ("dorms", "kitchen", "showers", "cluster", "entrance")


def parse_args():
    """Read the parameters chosen by the user."""
    default_binary = "cellular_macos" if sys.platform == "darwin" else "cellular_linux"
    folder = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-g", "--generations", type=int, default=100)
    parser.add_argument("-p", "--population", type=int, default=1000)
    parser.add_argument("-e", "--elite", type=int, default=20,
                        help="best individuals copied unchanged")
    parser.add_argument("-r", "--random", type=float, default=0.05,
                        help="share of new random individuals (0 to 1)")
    parser.add_argument("-m", "--mutation-rate", type=float, default=0.2,
                        help="chance to mutate each gene (0 to 1)")
    parser.add_argument("-s", "--sigma", type=float, default=0.2,
                        help="step size of the gaussian mutation")
    parser.add_argument("--mutation", choices=("gaussian", "reset"),
                        default="gaussian")
    parser.add_argument("--crossover", choices=("blend", "uniform", "one-point"),
                        default="blend")
    parser.add_argument("-t", "--tournament", type=int, default=3,
                        help="tournament size used for selection")
    parser.add_argument("-b", "--balance", type=float, default=0.5,
                        help="0 = best average, 1 = best weakest location")
    parser.add_argument("--seed", type=int, help="replay the same run")
    parser.add_argument("--binary", default=os.path.join(folder, default_binary))
    args = parser.parse_args()

    if args.generations < 1 or args.population < 2 or args.tournament < 1:
        parser.error("generations >= 1, population >= 2, tournament >= 1")
    if not 0 <= args.elite < args.population:
        parser.error("elite must be between 0 and population - 1")
    for value in (args.random, args.mutation_rate, args.balance):
        if not 0 <= value <= 1:
            parser.error("random, mutation-rate and balance must be in [0, 1]")
    if args.sigma < 0:
        parser.error("sigma must be positive")
    args.binary = os.path.abspath(args.binary)
    if not os.access(args.binary, os.X_OK):
        parser.error(f"cannot execute {args.binary} (try: chmod +x)")
    return args


def random_individual():
    """Return 4 random frequencies."""
    return tuple(round(random.uniform(MIN_FREQ, MAX_FREQ), 2)
                 for _ in range(GENES))


def run_binary(binary, individual):
    """Run the binary and return the 5 reliability indices."""
    command = [binary] + [f"{freq:.2f}" for freq in individual]
    result = subprocess.run(command, capture_output=True, text=True,
                            check=True)
    scores = {}
    for line in result.stdout.splitlines():
        name, separator, value = line.partition(":")
        if separator:
            scores[name.strip()] = float(value)
    return tuple(scores[name] for name in LOCATIONS)


def fitness(scores, balance):
    """Mix the average quality with the quality of the worst location."""
    average = sum(scores) / len(scores)
    return (1 - balance) * average + balance * min(scores)


def evaluate(population, cache, binary, pool):
    """Run the binary only for individuals never seen before."""
    new = list({ind for ind in population if ind not in cache})
    results = pool.map(lambda ind: run_binary(binary, ind), new)
    cache.update(zip(new, results))


def select(ranked, size):
    """Tournament selection: the best of a few random individuals wins."""
    # ranked is sorted best first, so the smallest index is the winner
    return ranked[min(random.randrange(len(ranked)) for _ in range(size))]


def crossover(mother, father, strategy):
    """Combine two parents into one child."""
    if strategy == "uniform":
        return [random.choice(pair) for pair in zip(mother, father)]
    if strategy == "one-point":
        cut = random.randint(1, GENES - 1)
        return list(mother[:cut] + father[cut:])
    child = []
    for a, b in zip(mother, father):
        weight = random.random()
        child.append(weight * a + (1 - weight) * b)
    return child


def mutate(child, args):
    """Randomly change some genes and keep them inside the range."""
    for i in range(GENES):
        if random.random() < args.mutation_rate:
            if args.mutation == "reset":
                child[i] = random.uniform(MIN_FREQ, MAX_FREQ)
            else:
                child[i] += random.gauss(0, args.sigma)
    return tuple(round(min(MAX_FREQ, max(MIN_FREQ, g)), 2) for g in child)


def next_generation(ranked, args):
    """Build a new population with exactly the same size."""
    population = ranked[:args.elite]
    newcomers = int(args.population * args.random)
    newcomers = min(newcomers, args.population - len(population))
    population += [random_individual() for _ in range(newcomers)]
    while len(population) < args.population:
        mother = select(ranked, args.tournament)
        father = select(ranked, args.tournament)
        child = crossover(mother, father, args.crossover)
        population.append(mutate(child, args))
    return population


def describe(individual, scores):
    """Format one individual for display."""
    freqs = " ".join(f"{freq:.2f}" for freq in individual)
    details = " ".join(f"{name}={score:.3f}"
                       for name, score in zip(LOCATIONS, scores))
    return f"[{freqs}] {details}"


def main():
    """Run the genetic algorithm."""
    args = parse_args()
    random.seed(args.seed)
    population = [random_individual() for _ in range(args.population)]
    cache = {}
    best = None

    def score(individual):
        return fitness(cache[individual], args.balance)

    try:
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            for generation in range(1, args.generations + 1):
                evaluate(population, cache, args.binary, pool)
                ranked = sorted(population, key=score, reverse=True)
                top = ranked[0]
                if best is None or score(top) > score(best):
                    best = top
                print(f"Gen {generation:4} | fitness {score(top):.3f} | "
                      f"{describe(top, cache[top])}")
                if generation < args.generations:
                    population = next_generation(ranked, args)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as err:
        sys.exit(f"Error while running the binary: {err}")

    if best is None:
        return
    print("\n=== Best settings found ===")
    print("Frequencies:", " ".join(f"{freq:.2f}" for freq in best))
    for name, value in zip(LOCATIONS, cache[best]):
        print(f"  {name:8}: {value:.3f}")
    print(f"  average : {sum(cache[best]) / len(LOCATIONS):.3f}")
    print(f"  fitness : {score(best):.3f}")


if __name__ == "__main__":
    main()