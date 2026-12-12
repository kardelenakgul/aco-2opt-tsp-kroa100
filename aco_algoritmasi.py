# Karınca Kolonisi Optimizasyonu + 2-opt ile Gezgin Satıcı Problemi (TSP)
# Veri Seti: kroA100 (100 Şehir, Bilinen Global Optimum: 21282)

# %% Aşama 0: Kütüphaneler ve dosya yolları
import math
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJE_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJE_DIR / "data"
OPTIMUM = 21282

print("Hazır! Python", sys.version.split()[0], "| numpy", np.__version__)


# %% Aşama 1: kroA100 verisini oku
# TSPLIB (.tsp) dosyasından NODE_COORD_SECTION ile EOF arasındaki 100 şehrin (x, y) koordinatını alır.
def read_tsp(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    coords = []
    in_coords = False
    for line in lines:
        line = line.strip()
        if line == "NODE_COORD_SECTION":
            in_coords = True
        elif line == "EOF":
            break
        elif in_coords and line:
            parts = line.split()
            coords.append((float(parts[1]), float(parts[2])))
    return coords


cities = read_tsp(DATA_DIR / "kroA100.tsp")
print("kroA100 şehir sayısı:", len(cities), "| İlk 3 şehir:", cities[:3])


# %% Aşama 2: Mesafe matrisi ve tur uzunluğu hesabı
# TSPLIB standardına göre Öklid mesafesi en yakın tam sayıya yuvarlanır: int(exact + 0.5)
def distance(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return int(math.sqrt(dx ** 2 + dy ** 2) + 0.5)


def build_distance_matrix(coords):
    n = len(coords)
    D = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            dist = distance(coords[i], coords[j])
            D[i, j] = dist
            D[j, i] = dist
    return D


def tour_length(tour, D):
    total = 0
    for i in range(len(tour) - 1):
        total += D[tour[i], tour[i + 1]]
    total += D[tour[-1], tour[0]]  # Son şehirden başlangıç şehrine dönüş
    return int(total)


D = build_distance_matrix(cities)
print("Mesafe matrisi boyutu:", D.shape, "| 0-1 arası mesafe:", D[0, 1])


# %% Aşama 3: Taban çizgisi (Baseline) — Rastgele tur ve En Yakın Komşu
def random_tour(n, rng):
    tour = list(range(n))
    rng.shuffle(tour)
    return tour


def nearest_neighbor(D, start=0):
    n = len(D)
    tour = [start]
    unvisited = [city for city in range(n) if city != start]
    while unvisited:
        last = tour[-1]
        nearest = min(unvisited, key=lambda city: D[last, city])
        tour.append(nearest)
        unvisited.remove(nearest)
    return tour


rand_len = tour_length(random_tour(len(cities), random.Random(42)), D)
nn_len = tour_length(nearest_neighbor(D, start=0), D)
print(f"kroA100 Rastgele Tur: {rand_len} | En Yakın Komşu (NN): {nn_len}")


# %% Aşama 4a: Karınca Kolonisi (ACO) — Feromon (tau) ve Yakınlık (eta) matrisleri
def init_aco_matrices(D):
    n = len(D)
    tau = np.ones((n, n), dtype=float)
    eta = np.zeros((n, n), dtype=float)
    mask = D > 0
    eta[mask] = 1.0 / D[mask]
    return tau, eta


# %% Aşama 4b: Tek karıncanın olasılıksal şehir seçimiyle tur kurması
# Geçiş olasılığı: P_ij ~ (tau_ij ^ alpha) * (eta_ij ^ beta)
def build_ant_tour(D, tau, eta, alpha, beta, rng):
    n = len(D)
    start = int(rng.integers(0, n))
    tour = [start]
    visited = np.zeros(n, dtype=bool)
    visited[start] = True

    for _ in range(n - 1):
        current = tour[-1]
        candidates = np.where(~visited)[0]

        weights = (tau[current, candidates] ** alpha) * (eta[current, candidates] ** beta)
        weight_sum = weights.sum()

        if weight_sum <= 0:
            next_city = int(rng.choice(candidates))
        else:
            probs = weights / weight_sum
            next_city = int(rng.choice(candidates, p=probs))

        tour.append(next_city)
        visited[next_city] = True

    return tour


# %% Aşama 4c: Yerel arama — 2-opt (Çapraz kenarları açma)
def two_opt(tour, D):
    best_tour = list(tour)
    n = len(best_tour)
    improved = True

    while improved:
        improved = False
        for i in range(1, n - 1):
            a = best_tour[i - 1]
            b = best_tour[i]
            for j in range(i + 1, n):
                c = best_tour[j]
                d = best_tour[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d]:
                    best_tour[i : j + 1] = reversed(best_tour[i : j + 1])
                    b = best_tour[i]
                    improved = True
    return best_tour


# %% Aşama 4d: Feromon buharlaşması ve güncelleme
def update_pheromones(tau, all_tours, all_lengths, rho, Q):
    n = len(tau)
    tau *= (1.0 - rho)
    for tour, length in zip(all_tours, all_lengths):
        deposit = Q / length
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            tau[a, b] += deposit
            tau[b, a] += deposit
        a, b = tour[-1], tour[0]
        tau[a, b] += deposit
        tau[b, a] += deposit


# %% Aşama 5: Ana algoritma döngüsü — kroA100 üzerinde ACO + 2-opt
def run_aco_2opt(D, n_ants=25, n_iter=100, alpha=1.0, beta=3.0, rho=0.5, Q=100.0, seed=49):
    rng = np.random.default_rng(seed)
    tau, eta = init_aco_matrices(D)

    best_tour = None
    best_length = float("inf")
    history = []

    for it in range(1, n_iter + 1):
        all_tours = []
        all_lengths = []

        # 1) 25 karınca olasılıksal seçimle kendi turlarını oluşturur
        for _ in range(n_ants):
            tour = build_ant_tour(D, tau, eta, alpha, beta, rng)
            all_tours.append(tour)
            all_lengths.append(tour_length(tour, D))

        # 2) İterasyonun en iyi karıncasına 2-opt yerel arama uygulanır
        iter_best_idx = int(np.argmin(all_lengths))
        ham_en_iyi = all_lengths[iter_best_idx]
        imp_tour = two_opt(all_tours[iter_best_idx], D)
        imp_len = tour_length(imp_tour, D)
        all_tours[iter_best_idx] = imp_tour
        all_lengths[iter_best_idx] = imp_len

        # 3) Küresel en iyi tur güncellenir
        if imp_len < best_length:
            best_length = imp_len
            best_tour = list(imp_tour)

        history.append(int(best_length))

        # 4) Feromon buharlaşması ve güncellemesi
        update_pheromones(tau, all_tours, all_lengths, rho, Q)

        if it == 1:
            print(f"  İterasyon   1/{n_iter} | Ham Karınca (2-opt öncesi): {ham_en_iyi} -> 2-opt Sonrası: {best_length}")
        elif it % 20 == 0:
            print(f"  İterasyon {it:3d}/{n_iter} | En İyi Tur: {best_length}")

    return best_tour, int(best_length), history


print("\nkroA100 üzerinde ACO + 2-opt çalıştırılıyor...")
t0 = time.perf_counter()
best_tour, best_len, history = run_aco_2opt(
    D, n_ants=25, n_iter=100, alpha=1.0, beta=3.0, rho=0.5, Q=100.0, seed=49
)
sure = time.perf_counter() - t0
sapma = (best_len - OPTIMUM) / OPTIMUM * 100

print("-" * 55)
print(f"Bulunan En İyi Tur : {best_len} (Bilinen Optimum: {OPTIMUM})")
print(f"Optimumdan Sapma   : %{sapma:.2f}")
print(f"Çalışma Süresi     : {sure:.2f} saniye")
print("-" * 55)


# %% Aşama 6: Yakınsama eğrisi ve en iyi tur haritası
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.plot(range(1, len(history) + 1), history, color="#1D4ED8", linewidth=2, label="ACO + 2-opt")
ax1.axhline(OPTIMUM, color="#DC2626", linestyle="--", label=f"Optimum ({OPTIMUM})")
ax1.set_title("kroA100 Yakınsama Eğrisi")
ax1.set_xlabel("İterasyon")
ax1.set_ylabel("En İyi Tur Uzunluğu")
ax1.legend(frameon=False)
ax1.grid(True, alpha=0.25, linestyle="--")

xs = [cities[i][0] for i in best_tour] + [cities[best_tour[0]][0]]
ys = [cities[i][1] for i in best_tour] + [cities[best_tour[0]][1]]
ax2.plot(xs, ys, "-o", markersize=3, linewidth=1.2, color="#1F2937")
ax2.scatter(xs[0], ys[0], color="#DC2626", s=60, zorder=4, label="Başlangıç Şehri")
ax2.set_title(f"En İyi Tur: {best_len} (Sapma: %{sapma:.2f})")
ax2.set_xlabel("X Koordinatı")
ax2.set_ylabel("Y Koordinatı")
ax2.legend(frameon=False)
ax2.grid(True, alpha=0.25, linestyle="--")

plt.tight_layout()
plt.show()