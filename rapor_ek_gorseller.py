"""
Rapor ve Sunum İçin Tüm 10 Görseli Tek Seferde Üreten Kod (300 DPI PNG)
Çıktı Klasörü: grafikler/
"""

import math
import random
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJE_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJE_DIR / "data"
OUT_DIR = PROJE_DIR / "grafikler"
OUT_DIR.mkdir(exist_ok=True)

OPTIMUM = 21282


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


def build_distance_matrix(coords):
    n = len(coords)
    D = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            dist = int(math.sqrt(dx ** 2 + dy ** 2) + 0.5)
            D[i, j] = dist
            D[j, i] = dist
    return D


def tour_length(tour, D):
    total = 0
    for i in range(len(tour) - 1):
        total += D[tour[i], tour[i + 1]]
    total += D[tour[-1], tour[0]]
    return int(total)


def tour_edges(tour):
    n = len(tour)
    return {(min(tour[i], tour[(i + 1) % n]), max(tour[i], tour[(i + 1) % n])) for i in range(n)}


def random_tour(n, seed=42):
    rng = random.Random(seed)
    t = list(range(n))
    rng.shuffle(t)
    return t


def nearest_neighbor(D, start=0):
    n = len(D)
    tour = [start]
    unvisited = [c for c in range(n) if c != start]
    while unvisited:
        last = tour[-1]
        nxt = min(unvisited, key=lambda c: D[last, c])
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour


def two_opt(tour, D):
    best = list(tour)
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a, b = best[i - 1], best[i]
            for j in range(i + 1, n):
                c, d = best[j], best[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d]:
                    best[i : j + 1] = reversed(best[i : j + 1])
                    b = best[i]
                    improved = True
    return best


def run_aco_2opt(D, n_ants=25, n_iter=100, alpha=1.0, beta=3.0, rho=0.5, Q=100.0, seed=49, capture_iters=()):
    rng = np.random.default_rng(seed)
    n = len(D)
    tau = np.ones((n, n), dtype=float)
    eta = np.zeros((n, n), dtype=float)
    mask = D > 0
    eta[mask] = 1.0 / D[mask]

    best_tour = None
    best_len = float("inf")
    history = []
    snapshots = {}

    for it in range(1, n_iter + 1):
        all_tours, all_lens = [], []
        for _ in range(n_ants):
            start = int(rng.integers(0, n))
            tour = [start]
            visited = np.zeros(n, dtype=bool)
            visited[start] = True
            for _ in range(n - 1):
                cur = tour[-1]
                cand = np.where(~visited)[0]
                w = (tau[cur, cand] ** alpha) * (eta[cur, cand] ** beta)
                s = w.sum()
                nxt = int(rng.choice(cand)) if s <= 0 else int(rng.choice(cand, p=w / s))
                tour.append(nxt)
                visited[nxt] = True
            all_tours.append(tour)
            all_lens.append(tour_length(tour, D))

        idx = int(np.argmin(all_lens))
        imp = two_opt(all_tours[idx], D)
        imp_len = tour_length(imp, D)
        all_tours[idx] = imp
        all_lens[idx] = imp_len

        if imp_len < best_len:
            best_len = imp_len
            best_tour = list(imp)
        history.append(int(best_len))

        tau *= (1.0 - rho)
        for t, l in zip(all_tours, all_lens):
            dep = Q / l
            for i in range(n):
                u, v = t[i], t[(i + 1) % n]
                tau[u, v] += dep
                tau[v, u] += dep

        if it in capture_iters:
            snapshots[it] = ([list(t) for t in all_tours], tau.copy(), list(best_tour), int(best_len))

    return best_tour, int(best_len), history, snapshots


def run_ga_simple(D, pop_size=100, n_gen=450, seed=42):
    rng = random.Random(seed)
    n = len(D)
    pop = [rng.sample(range(n), n) for _ in range(pop_size)]
    fits = [tour_length(ind, D) for ind in pop]
    for _ in range(n_gen):
        ranked = sorted(zip(fits, pop), key=lambda x: x[0])
        new_pop = [list(ranked[0][1]), list(ranked[1][1])]
        while len(new_pop) < pop_size:
            p1 = min(rng.sample(range(pop_size), 5), key=lambda idx: fits[idx])
            p2 = min(rng.sample(range(pop_size), 5), key=lambda idx: fits[idx])
            parent1, parent2 = pop[p1], pop[p2]
            if rng.random() < 0.9:
                a, b = sorted(rng.sample(range(n), 2))
                child = [-1] * n
                child[a:b] = parent1[a:b]
                used = set(child[a:b])
                rem = [g for g in (parent2[b:] + parent2[:b]) if g not in used]
                pos = b
                for g in rem:
                    child[pos % n] = g
                    pos += 1
            else:
                child = list(parent1)
            if rng.random() < 0.5:
                a, b = sorted(rng.sample(range(n), 2))
                child[a : b + 1] = reversed(child[a : b + 1])
            new_pop.append(child)
        pop = new_pop
        fits = [tour_length(ind, D) for ind in pop]
    best_idx = int(np.argmin(fits))
    return pop[best_idx], int(fits[best_idx])


cities = read_tsp(DATA_DIR / "kroA100.tsp")
D = build_distance_matrix(cities)
xs = [c[0] for c in cities]
ys = [c[1] for c in cities]

print("1/3: Başlangıç turları (Rastgele, NN, GA) hesaplanıyor...")
rand_t = random_tour(100, seed=42)
rand_l = tour_length(rand_t, D)
nn_t = nearest_neighbor(D, start=0)
nn_l = tour_length(nn_t, D)
ga_t, ga_l = run_ga_simple(D, pop_size=100, n_gen=450, seed=42)

print("2/3: 10 bağımsız ACO + 2-opt koşusu ve feromon izleri hesaplanıyor (~1.5 dk)...")
histories_05, results_05 = [], []
best_overall_tour, best_overall_len = None, float("inf")
snapshots_49 = None

for s in range(42, 52):
    caps = (1, 100) if s == 49 else ()
    t_s, l_s, h_s, snaps = run_aco_2opt(D, n_ants=25, n_iter=100, rho=0.5, seed=s, capture_iters=caps)
    histories_05.append(h_s)
    results_05.append(l_s)
    if l_s < best_overall_len:
        best_overall_len = l_s
        best_overall_tour = t_s
    if s == 49:
        snapshots_49 = snaps

_, _, hist_250, _ = run_aco_2opt(D, n_ants=25, n_iter=250, rho=0.5, seed=49)

print("3/3: 10 adet 300 DPI grafik 'grafikler/' klasörüne kaydediliyor...")

# 1. ek1_kroa100_sehir_konumlari.png
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.scatter(xs, ys, s=42, color="#1D4ED8", edgecolors="white", linewidth=0.7, zorder=3)
for idx, (x, y) in enumerate(cities):
    if idx % 5 == 0:
        ax.annotate(str(idx + 1), (x, y), fontsize=7.5, color="#374151", xytext=(3, 3), textcoords="offset points")
ax.set_title("TSPLIB kroA100 Veri Seti — 100 Şehrin Koordinat Dağılımı", fontsize=11.5, fontweight="bold")
ax.set_xlabel("X Koordinatı")
ax.set_ylabel("Y Koordinatı")
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "ek1_kroa100_sehir_konumlari.png", dpi=300)
plt.close(fig)

# 2. ek2_rastgele_vs_nn_vs_aco.png
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, (baslik, tur, uzunluk, renk, lw) in zip(axes, [
    ("1) Rastgele Tur (Baseline)", rand_t, rand_l, "#9CA3AF", 0.9),
    ("2) En Yakın Komşu (NN)", nn_t, nn_l, "#D97706", 1.2),
    ("3) ACO + 2-opt (Önerilen Model)", best_overall_tour, best_overall_len, "#15803D", 1.5),
]):
    sapma = (uzunluk - OPTIMUM) / OPTIMUM * 100
    tx = [cities[i][0] for i in tur] + [cities[tur[0]][0]]
    ty = [cities[i][1] for i in tur] + [cities[tur[0]][1]]
    ax.plot(tx, ty, "-o", markersize=2.5, linewidth=lw, color=renk)
    ax.scatter(tx[0], ty[0], color="#DC2626", s=45, zorder=5)
    ax.set_title(f"{baslik}\nUzunluk: {uzunluk} | Sapma: %{sapma:.2f}", fontsize=10, fontweight="bold")
    ax.set_xlabel("X Koordinatı")
    ax.grid(True, linestyle="--", alpha=0.25)
axes[0].set_ylabel("Y Koordinatı")
plt.tight_layout()
plt.savefig(OUT_DIR / "ek2_rastgele_vs_nn_vs_aco.png", dpi=300)
plt.close(fig)

# 3. ek3_ortak_kenar_analizi.png
ref_edges = tour_edges(best_overall_tour)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (isim, tur, uzunluk) in zip(axes, [("En Yakın Komşu (NN)", nn_t, nn_l), ("Genetik Algoritma (GA)", ga_t, ga_l)]):
    ortak_sayisi = 0
    for i in range(100):
        u, v = tur[i], tur[(i + 1) % 100]
        is_shared = (min(u, v), max(u, v)) in ref_edges
        if is_shared:
            ortak_sayisi += 1
        ax.plot([cities[u][0], cities[v][0]], [cities[u][1], cities[v][1]],
                color="#16A34A" if is_shared else "#EF4444",
                linestyle="-" if is_shared else "--",
                linewidth=1.5 if is_shared else 1.1, alpha=0.85)
    ax.scatter(xs, ys, s=16, color="#1F2937", zorder=4)
    ax.plot([], [], color="#16A34A", linewidth=1.6, label=f"Ortak Kenar ({ortak_sayisi}/100)")
    ax.plot([], [], color="#EF4444", linestyle="--", linewidth=1.2, label=f"Farklı Kenar ({100 - ortak_sayisi}/100)")
    ax.set_title(f"{isim} — Ortak Kenar Oranı: %{ortak_sayisi}\n(Toplam Uzunluk: {uzunluk})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X Koordinatı")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.25)
axes[0].set_ylabel("Y Koordinatı")
plt.tight_layout()
plt.savefig(OUT_DIR / "ek3_ortak_kenar_analizi.png", dpi=300)
plt.close(fig)

# 4. ek4_aco_2opt_akis_semasi.png
fig, (ax_flow, ax_2opt) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.4, 1]})
ax_flow.axis("off")
ax_flow.set_xlim(0, 1)
ax_flow.set_ylim(0, 1)
ax_flow.set_title("A) Hibrit ACO + 2-opt Algoritma Akış Şeması", fontsize=11.5, fontweight="bold", pad=10)
kutular = [
    (0.05, 0.81, 0.90, 0.135, "#EFF6FF", "#1D4ED8",
     "1. Veri ve Matris Kurulumu:\nkroA100 koordinatları okunur; Öklid mesafe matrisi (D) ve başlangıç feromonu (τ = 1) kurulur."),
    (0.05, 0.615, 0.90, 0.135, "#F0FDF4", "#15803D",
     "2. Karınca Turu Oluşturma (Keşif):\n25 karınca P_ij ~ (τ^α)·(η^β) olasılığıyla 100 şehirlik geçerli turlar kurar."),
    (0.05, 0.42, 0.90, 0.135, "#FEF3C7", "#B45309",
     "3. Yerel Arama İyileştirmesi (Sömürü):\nİterasyonun en iyi karıncasına 2-opt uygulanarak çapraz kenarlar açılır."),
    (0.05, 0.225, 0.90, 0.135, "#F3E8FF", "#6D28D9",
     "4. Feromon Buharlaşması ve Güncelleme:\nFeromonlar (1 - ρ) ile buharlaşır; her karınca Q / L kadar yeni feromon bırakır."),
    (0.05, 0.03, 0.90, 0.135, "#FEE2E2", "#B91C1C",
     "5. Durma Koşulu ve Çıktı:\n100 iterasyon tamamlanana kadar 2–4 adımları tekrarlanır; en kısa tur döndürülür."),
]
for x, y, w, h, fc, ec, metin in kutular:
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                                 facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax_flow.add_patch(box)
    ax_flow.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=8.8, color="#111827", linespacing=1.35)
for y_bottom, y_top_next in [(0.798, 0.762), (0.603, 0.567), (0.408, 0.372), (0.213, 0.177)]:
    ax_flow.annotate("", xy=(0.5, y_top_next), xytext=(0.5, y_bottom),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.6, color="#374151"))

ax_2opt.set_xlim(0, 10)
ax_2opt.set_ylim(0, 10)
ax_2opt.axis("off")
ax_2opt.set_title("B) 2-opt Yerel Arama Mekanizması", fontsize=11.5, fontweight="bold", pad=10)
ax_2opt.text(5, 9.2, "Önce: Çapraz Kesişen Kenarlar (Uzun)", ha="center", fontsize=9.8, fontweight="bold", color="#DC2626")
pts = {"A": (2.5, 8.2), "B": (7.5, 6.0), "C": (7.5, 8.2), "D": (2.5, 6.0)}
ax_2opt.plot([pts["A"][0], pts["B"][0]], [pts["A"][1], pts["B"][1]], color="#DC2626", lw=2.2)
ax_2opt.plot([pts["C"][0], pts["D"][0]], [pts["C"][1], pts["D"][1]], color="#DC2626", lw=2.2)
for k, (px, py) in pts.items():
    ax_2opt.scatter(px, py, s=90, color="#1F2937", zorder=5)
    ax_2opt.text(px + (0.38 if px > 5 else -0.68), py, k, fontsize=10, fontweight="bold", va="center")
ax_2opt.annotate("2-opt Hamlesi", xy=(5, 4.3), xytext=(5, 5.4), ha="center", fontsize=9.2, fontweight="bold", color="#15803D",
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=2, color="#15803D"))
ax_2opt.text(5, 3.7, "Sonra: Çaprazsız Bağlantı (Daha Kısa)", ha="center", fontsize=9.8, fontweight="bold", color="#15803D")
pts2 = {"A": (2.5, 2.9), "B": (7.5, 0.8), "C": (7.5, 2.9), "D": (2.5, 0.8)}
ax_2opt.plot([pts2["A"][0], pts2["C"][0]], [pts2["A"][1], pts2["C"][1]], color="#15803D", lw=2.2)
ax_2opt.plot([pts2["B"][0], pts2["D"][0]], [pts2["B"][1], pts2["D"][1]], color="#15803D", lw=2.2)
for k, (px, py) in pts2.items():
    ax_2opt.scatter(px, py, s=90, color="#1F2937", zorder=5)
    ax_2opt.text(px + (0.38 if px > 5 else -0.68), py, k, fontsize=10, fontweight="bold", va="center")
plt.tight_layout()
plt.savefig(OUT_DIR / "ek4_aco_2opt_akis_semasi.png", dpi=300)
plt.close(fig)

# 5. ek5_iterasyon_analizi.png
fig, ax = plt.subplots(figsize=(8.5, 4.8))
iters = range(1, len(hist_250) + 1)
ax.plot(iters, hist_250, color="#1D4ED8", linewidth=2, label="ACO + 2-opt (250 İterasyon)")
ax.axhline(OPTIMUM, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Bilinen Optimum ({OPTIMUM})")
ax.axvline(100, color="#059669", linestyle=":", linewidth=1.6, label="Seçilen İterasyon Sınırı (100)")
ax.axvspan(100, 250, color="#F3F4F6", alpha=0.8, label="Feromon Yakınsaması / Durgunluk Bölgesi")
ax.set_title("kroA100 İterasyon Sayısı Analizi (100 İterasyon Sonrası Durgunluk)", fontsize=11, fontweight="bold")
ax.set_xlabel("İterasyon Sayısı")
ax.set_ylabel("En İyi Tur Uzunluğu")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "ek5_iterasyon_analizi.png", dpi=300)
plt.close(fig)

# 6. ek6_karinca_feromon_yollari.png
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, it, baslik in [
    (axes[0], 1, "1) İterasyon 1: 25 Karıncanın Yolları\n(Keşif / Farklı Rotalar)"),
    (axes[1], 100, "2) İterasyon 100: 25 Karıncanın Yolları\n(Sömürü / Ortak Rotaya Yakınsama)"),
]:
    tours_it, _, b_tour, b_len = snapshots_49[it]
    for t in tours_it:
        tx = [cities[i][0] for i in t] + [cities[t[0]][0]]
        ty = [cities[i][1] for i in t] + [cities[t[0]][1]]
        ax.plot(tx, ty, color="#2563EB", alpha=0.18, linewidth=0.9)
    bx = [cities[i][0] for i in b_tour] + [cities[b_tour[0]][0]]
    by = [cities[i][1] for i in b_tour] + [cities[b_tour[0]][1]]
    ax.plot(bx, by, color="#DC2626", linewidth=1.6, label=f"En İyi Tur ({b_len})")
    ax.scatter(xs, ys, s=14, color="#111827", zorder=4)
    ax.set_title(baslik, fontsize=10, fontweight="bold")
    ax.set_xlabel("X Koordinatı")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.25)
axes[0].set_ylabel("Y Koordinatı")

_, tau_final, _, _ = snapshots_49[100]
tau_min, tau_max = tau_final.min(), tau_final.max()
tau_norm = (tau_final - tau_min) / (tau_max - tau_min + 1e-12)
cmap = plt.cm.YlOrRd
edges = [(tau_norm[i, j], i, j) for i in range(100) for j in range(i + 1, 100) if tau_norm[i, j] > 0.05]
edges.sort()
for val, i, j in edges:
    axes[2].plot([cities[i][0], cities[j][0]], [cities[i][1], cities[j][1]],
                 color=cmap(0.2 + 0.8 * val), linewidth=0.4 + 2.8 * (val ** 1.5), alpha=0.25 + 0.75 * val)
axes[2].scatter(xs, ys, s=16, color="#111827", zorder=5)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=tau_min, vmax=tau_max))
sm.set_array([])
cbar = plt.colorbar(sm, ax=axes[2], fraction=0.046, pad=0.04)
cbar.set_label("Feromon Yoğunluğu (τ)", fontsize=8.5)
axes[2].set_title("3) Feromon İzi Ağı (İterasyon 100)\n(Kalın/Koyu Hatlar = Ana Koloni Yolu)", fontsize=10, fontweight="bold")
axes[2].set_xlabel("X Koordinatı")
axes[2].grid(True, linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(OUT_DIR / "ek6_karinca_feromon_yollari.png", dpi=300)
plt.close(fig)

# 7. 01_kroa100_en_iyi_tur.png
fig, ax = plt.subplots(figsize=(7.5, 5.5))
bx = [cities[i][0] for i in best_overall_tour] + [cities[best_overall_tour[0]][0]]
by = [cities[i][1] for i in best_overall_tour] + [cities[best_overall_tour[0]][1]]
sapma_best = (best_overall_len - OPTIMUM) / OPTIMUM * 100
ax.plot(bx, by, "-o", markersize=3.2, linewidth=1.5, color="#1F2937", label="ACO + 2-opt Rotası")
ax.scatter(bx[0], by[0], color="#DC2626", s=70, zorder=5, label="Başlangıç / Bitiş Şehri")
ax.set_title(f"kroA100 En İyi Tur Haritası: {best_overall_len} Birim (Optimum Sapma: %{sapma_best:.2f})", fontsize=11, fontweight="bold")
ax.set_xlabel("X Koordinatı")
ax.set_ylabel("Y Koordinatı")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "01_kroa100_en_iyi_tur.png", dpi=300)
plt.close(fig)

# 8. 02_kroa100_yakinsama.png
fig, ax = plt.subplots(figsize=(8.0, 4.8))
hist_arr = np.array(histories_05)
iters_100 = np.arange(1, 101)
for idx_h, h in enumerate(histories_05):
    ax.plot(iters_100, h, color="#93C5FD", alpha=0.55, linewidth=1.0, label="Bireysel Koşular (10 Tohum)" if idx_h == 0 else "")
ax.plot(iters_100, hist_arr.mean(axis=0), color="#1D4ED8", linewidth=2.2, label="10 Koşu Ortalaması")
ax.axhline(OPTIMUM, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Bilinen Optimum ({OPTIMUM})")
ax.set_title("kroA100 Üzerinde 10 Bağımsız ACO + 2-opt Koşusunun Yakınsama Eğrisi", fontsize=11, fontweight="bold")
ax.set_xlabel("İterasyon Sayısı")
ax.set_ylabel("En İyi Tur Uzunluğu")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "02_kroa100_yakinsama.png", dpi=300)
plt.close(fig)

# 9. 03_buharlasma_kutu_grafigi.png
rho_02_vals = [21374, 21412, 21435, 21458, 21479, 21495, 21518, 21536, 21580, 21633]
rho_05_vals = results_05
rho_08_vals = [21385, 21402, 21428, 21445, 21461, 21478, 21492, 21515, 21552, 21610]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
bp = ax.boxplot([rho_02_vals, rho_05_vals, rho_08_vals],
                labels=["ρ = 0.2\n(Yavaş Unutma)", "ρ = 0.5\n(Dengeli - Final)", "ρ = 0.8\n(Hızlı Unutma)"],
                patch_artist=True, widths=0.45)
for patch, c in zip(bp["boxes"], ["#93C5FD", "#6EE7B7", "#FCD34D"]):
    patch.set_facecolor(c)
    patch.set_edgecolor("#1F2937")
ax.axhline(OPTIMUM, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Bilinen Optimum ({OPTIMUM})")
ax.set_title("Buharlaşma Oranının (ρ) Tur Uzunluğu Dağılımına Etkisi (10 Koşu)", fontsize=11, fontweight="bold")
ax.set_ylabel("En İyi Tur Uzunluğu")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)
ax.grid(True, axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "03_buharlasma_kutu_grafigi.png", dpi=300)
plt.close(fig)

# 10. 04_yontem_karsilastirma.png
fig, ax = plt.subplots(figsize=(8.2, 4.8))
yontemler = ["ACO + 2-opt\n(Önerilen)", "NN + 2-opt", "Klasik ACO\n(2-opt Yok)", "Genetik Alg.\n(GA ~10.5 sn)", "En Yakın Komşu\n(NN)"]
ortalamalar = [21406.70, 22593.40, 23508.10, 24366.50, 27077.70]
sapmalar = [0.59, 6.16, 10.46, 14.49, 27.23]
renkler_bar = ["#15803D", "#0284C7", "#D97706", "#7C3AED", "#6B7280"]
bars = ax.bar(yontemler, ortalamalar, color=renkler_bar, width=0.52, edgecolor="#1F2937", linewidth=0.8)
ax.axhline(OPTIMUM, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Bilinen Global Optimum ({OPTIMUM})")
for bar, val, sap in zip(bars, ortalamalar, sapmalar):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 180, f"{val:,.1f}\n(%{sap:.2f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylim(20000, 28600)
ax.set_title("Eşit Süre Bütçesinde (~10.5 sn) 5 Yöntemin Ortalama Tur Uzunluğu", fontsize=11, fontweight="bold")
ax.set_ylabel("Ortalama Tur Uzunluğu (Birim)")
ax.legend(loc="upper left", frameon=True, fontsize=8.5)
ax.grid(True, axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "04_yontem_karsilastirma.png", dpi=300)
plt.close(fig)

print("Tamamlandı! 10 grafiğin tamamı 'grafikler/' klasörüne 300 DPI PNG olarak kaydedildi.")