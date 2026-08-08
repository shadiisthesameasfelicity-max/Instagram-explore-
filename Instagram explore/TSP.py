#GA - TSP Project  - By Shadi Alaghehmand for @AetherCore_Channel

import random

NUM_CITIES = 20         
POPULATION_SIZE = 100    
GENERATIONS = 500        
MUTATION_RATE = 0.1      

cities = [(random.randint(0, 100), random.randint(0, 100)) for _ in range(NUM_CITIES)]

def distance(city1, city2):
    return ((city1[0] - city2[0]) ** 2 + (city1[1] - city2[1]) ** 2) ** 0.5

def fitness(route):
    total = 0
    for i in range(len(route) - 1):
        total += distance(cities[route[i]], cities[route[i + 1]])
    total += distance(cities[route[-1]], cities[route[0]])  
    return total

#GN
population = [random.sample(range(NUM_CITIES), NUM_CITIES) for _ in range(POPULATION_SIZE)]

best_distance = float('inf')
best_route = None

for gen in range(GENERATIONS):
    scored_population = [(fitness(route), route) for route in population]
    scored_population.sort() 
    
    current_best = scored_population[0][0]
    
    if current_best < best_distance:
        best_distance = current_best
        best_route = scored_population[0][1]
    
    if gen % 50 == 0:
        print(f"Generation {gen:3d} | Best Distance: {current_best:.2f}")

    # Elitism
    elites = [route for _, route in scored_population[:10]]

    # Create new population
    new_population = elites[:]

    while len(new_population) < POPULATION_SIZE:
        parent1 = random.choice(elites)
        parent2 = random.choice(elites)

        #Crossover
        start, end = sorted(random.sample(range(NUM_CITIES), 2))
        child = [-1] * NUM_CITIES
        child[start:end] = parent1[start:end]

        #remaining cities
        idx = end
        for city in parent2:
            if city not in child:
                if idx == NUM_CITIES:
                    idx = 0
                child[idx] = city
                idx += 1

        #Mutation
        if random.random() < MUTATION_RATE:
            i, j = random.sample(range(NUM_CITIES), 2)
            child[i], child[j] = child[j], child[i]

        new_population.append(child)

    population = new_population


print("\n" + "="*50)
print(f"Best Route Found: {best_route}")
print(f"Best Distance: {best_distance:.2f}")
print("="*50)