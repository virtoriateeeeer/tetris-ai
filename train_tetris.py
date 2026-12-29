import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pygad
import pygad.torchga
from tetris_env import TetrisEnv, W, H
import time
import csv
import random
import os
from datetime import datetime

# --- 1. БЫСТРАЯ Нейросеть (19 входов, 128 нейронов) ---
class TetrisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(19, 128)   # 19 входов
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 32)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

NUM_SOLUTIONS = 50
NUM_GENERATIONS = 1000

model = TetrisNet()
torch_ga = pygad.torchga.TorchGA(model=model, num_solutions=NUM_SOLUTIONS)
inference_model = TetrisNet()

def fitness_func(ga_instance, solution, solution_idx):
    weights_dict = pygad.torchga.model_weights_as_dict(model=inference_model, weights_vector=solution)
    inference_model.load_state_dict(weights_dict)
    inference_model.eval()

    env = TetrisEnv()
    state = env.reset()
    total_reward = 0.0
    steps = 0

    while not env.game_over and steps < 500:
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = inference_model(state_tensor)

        if random.random() < 0.1:
            action_idx = random.randint(0, 31)
        else:
            action_idx = torch.argmax(q_values).item()

        target_x = action_idx % W
        target_rot = action_idx // W

        state, reward, done = env.step((target_x, target_rot))
        total_reward += reward
        steps += 1
        if done:
            break
    return total_reward

# --- 2. Умное создание файла лога ---
if not os.path.exists("logs"):
    os.makedirs("logs")

now_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
log_filename = f"logs/training_{now_str}_{NUM_GENERATIONS}gen.csv"

with open(log_filename, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Generation', 'Best_Fitness', 'Avg_Fitness', 'Lines_Best'])

print(f"Данные обучения будут сохраняться в: {log_filename}")

_last_time = [time.time()]

def on_generation(ga_instance):
    gen = ga_instance.generations_completed
    best_fitness = ga_instance.best_solution()[1]
    avg_fitness = float(np.mean(ga_instance.last_generation_fitness))
    now = time.time()
    elapsed = now - _last_time[0]
    _last_time[0] = now

    best_solution = ga_instance.best_solution()[0]
    weights_dict = pygad.torchga.model_weights_as_dict(model=inference_model, weights_vector=best_solution)
    inference_model.load_state_dict(weights_dict)
    inference_model.eval()

    env = TetrisEnv()
    state = env.reset()
    steps = 0
    while not env.game_over and steps < 500:
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = inference_model(state_tensor)
        action_idx = torch.argmax(q_values).item()
        target_x = action_idx % W
        target_rot = action_idx // W
        state, reward, done = env.step((target_x, target_rot))
        steps += 1
        if done:
            break
    lines_best = env.lines_cleared_total

    with open(log_filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([gen, f"{best_fitness:.2f}", f"{avg_fitness:.2f}", lines_best])

    print(f"Поколение {gen:3d} | Лучший: {best_fitness:8.2f} | Средний: {avg_fitness:8.2f} | Линий: {lines_best:3d} | Время: {elapsed:5.1f}с")

ga_instance = pygad.GA(
    num_generations=NUM_GENERATIONS,
    num_parents_mating=10,
    initial_population=torch_ga.population_weights,
    fitness_func=fitness_func,
    on_generation=on_generation,
    sol_per_pop=NUM_SOLUTIONS,
    mutation_percent_genes=20,    # Сильная мутация
    keep_elitism=1,               # Сохраняем лучшего
    keep_parents=2                # И родителей
)

print("Начинаем обучение...")
start_time = time.time()
ga_instance.run()
print(f"Обучение завершено за {time.time() - start_time:.1f} секунд.")

model_filename = f"{log_filename.replace('.csv', '.pth')}"
solution, solution_fitness, solution_idx = ga_instance.best_solution()
best_weights = pygad.torchga.model_weights_as_dict(model=inference_model, weights_vector=solution)
torch.save(best_weights, model_filename)
print(f"Лучшая модель сохранена в {model_filename}")