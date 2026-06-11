import numpy as np
import matplotlib.pyplot as plt

np.random.seed(13) 

# =====================================================================
# CZĘŚĆ 1: WERYFIKACJA STATYSTYCZNA 
# =====================================================================
print("Trwa symulacja Monte Carlo (5000 czujników)...")

n_simulations = 5000
n_days_sim = 15000
n_days_plot = 1200
target_a = 50          

tau_samples = []

# Symulacja 5000 trajektorii
for i in range(n_simulations):
    dW = np.random.normal(loc=0.0, scale=1.0, size=n_days_sim)
    W = np.cumsum(dW)
    
    crossed_indices = np.where(np.abs(W) >= target_a)[0]
    if len(crossed_indices) > 0:
        tau_samples.append(crossed_indices[0] + 1)

tau_samples = np.array(tau_samples)

# Teoria
time_vector = np.arange(1, n_days_plot + 1)
density_theoretical = (
    2 * (np.abs(target_a) / (time_vector * np.sqrt(2 * np.pi * time_vector))) 
    * np.exp(-(target_a**2) / (2 * time_vector))
)

# ----------------- WIZUALIZACJA 1 -----------------
plt.figure(figsize=(12, 6))

bin_width = 20
bins_structure = np.arange(0, n_days_plot + bin_width, bin_width)
true_weights = np.ones_like(tau_samples) / (n_simulations * bin_width)

plt.hist(tau_samples, bins=bins_structure, weights=true_weights, 
         color="#3498db", edgecolor="white", alpha=0.7, 
         label="Gęstość Empiryczna (5000 czujników)")

plt.plot(time_vector, density_theoretical, color="#e74c3c", linewidth=2.5, 
         label="Gęstość teoretyczna $f_{\\tau_a}(t)$")

plt.axvline(x=365, color="black", linestyle="--", linewidth=1.2)
plt.axvline(x=651, color="#27ae60", linestyle="-.", linewidth=1.2)
plt.text(290, 0.00020, "1 rok (365 dni)", rotation=90, verticalalignment='center')
plt.text(710, 0.00020, "Wymiana (651 dni, 5% awarii)", rotation=90, verticalalignment='center', color="#27ae60")

plt.xlim(0, n_days_plot)
plt.ylim(0, 0.00045)
plt.title("CZĘŚĆ 1: Rozkład czasu do awarii czujnika (Proces Wienera)", fontsize=14, pad=15)
plt.xlabel("Czas do awarii t (dni)", fontsize=11)
plt.ylabel("Gęstość prawdopodobieństwa f(t)", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper right")
plt.tight_layout()


# =====================================================================
# CZĘŚĆ 2: PORÓWNANIE TRAJEKTORII 
# =====================================================================
alpha_OU = 0.015  

# 1. Zwykły proces Wienera (szum czujnika)
dW_single = np.random.normal(loc=0.0, scale=0.1, size=n_days_plot)
W_traj = np.cumsum(dW_single)

# 2. Proces O-U za pomocą czystej transformacji czasu 
s_times = np.exp(2 * alpha_OU * time_vector)
delta_s = np.diff(s_times, prepend=0)

dW_s = np.random.normal(loc=0.0, scale=0.1 * np.sqrt(delta_s))
W_s_traj = np.cumsum(dW_s)
V_traj = np.exp(-alpha_OU * time_vector) * W_s_traj

# --- SZUKANIE PIERWSZEGO PUNKTU AWARII ---
awaria_W = np.where(np.abs(W_traj) >= 5)[0]
awaria_V = np.where(np.abs(V_traj) >= 5)[0]

# ----------------- WIZUALIZACJA 2 -----------------
plt.figure(figsize=(12, 6))
plt.plot(time_vector, W_traj, color="#e74c3c", linewidth=1.5, alpha=0.9, 
         label="Proces Wienera")
plt.plot(time_vector, V_traj, color="#2ecc71", linewidth=1.8, alpha=0.9, 
         label=f"Proces Ornsteina-Uhlenbecka ($\\alpha={alpha_OU}$)")

# ZAZNACZANIE AWARII DLA PROCESU WIENERA
if len(awaria_W) > 0:
    dzien_awarii_W = time_vector[awaria_W[0]]
    wartosc_awarii_W = W_traj[awaria_W[0]]
    # Rysujemy kropkę
    plt.plot(dzien_awarii_W, wartosc_awarii_W, 'ro', markersize=8, markeredgecolor='black', zorder=5)
    # Rysujemy strzałkę z opisem
    kierunek_y = 1.5 if wartosc_awarii_W > 0 else -1.5 # Strzałka od góry lub dołu zależnie od uderzenia
    plt.annotate(f'Awaria (Wiener):\ndzień {dzien_awarii_W}',
                 xy=(dzien_awarii_W, wartosc_awarii_W),
                 xytext=(dzien_awarii_W - 150, wartosc_awarii_W - kierunek_y),
                 arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5),
                 fontsize=10, color='#c0392b', ha='center', weight='bold')

# ZAZNACZANIE AWARII DLA PROCESU O-U 
if len(awaria_V) > 0:
    dzien_awarii_V = time_vector[awaria_V[0]]
    wartosc_awarii_V = V_traj[awaria_V[0]]
    plt.plot(dzien_awarii_V, wartosc_awarii_V, 'go', markersize=8, markeredgecolor='black', zorder=5)
    plt.annotate(f'Awaria (O-U):\ndzień {dzien_awarii_V}',
                 xy=(dzien_awarii_V, wartosc_awarii_V),
                 xytext=(dzien_awarii_V + 150, wartosc_awarii_V - 1.5),
                 arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5),
                 fontsize=10, color='#27ae60', ha='center', weight='bold')
else:
    # Informacja na wykresie, że O-U przeżył całą symulację
    plt.text(20, 6, " ", color="#27ae60", fontsize=11, weight="bold", bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))


# Poziome i pionowe linie referencyjne
plt.axhline(y=5, color="black", linestyle="--", linewidth=1.5, label="Próg krytycznej awarii (±5°C)")
plt.axhline(y=-5, color="black", linestyle="--", linewidth=1.5)
plt.axhline(y=0, color="gray", linestyle=":", linewidth=1)

plt.xlim(0, n_days_plot)
plt.ylim(-7, 7)
plt.title("CZĘŚĆ 2: Ewolucja błędu czujnika w czasie", fontsize=14, pad=15)
plt.suptitle("Wizualizacja stacjonarności z użyciem algebraicznej transformacji czasu", fontsize=10, y=0.92)
plt.xlabel("Czas t (dni)", fontsize=11)
plt.ylabel("Odchylenie temperatury [°C]", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.5)
plt.legend(loc="upper left")
plt.tight_layout()

# =====================================================================
# KOMUNIKATY W KONSOLI 
# =====================================================================
print("\n" + "=" * 60)
print("WYNIKI SYMULACJI MONTE CARLO (5000 trajektorii):")
print("=" * 60)
print(f"Empiryczne P(Tau <= 365):  {np.mean(tau_samples <= 365):.4f} (Teoria: ~0.0090)")
print(f"Empiryczne P(Tau <= 651):  {np.mean(tau_samples <= 651):.4f} (Teoria: ~0.0500 | Poziom 5%)")
print("=" * 60)
print("Generowanie wykresów zakończone. Jeśli drugi się nie wyświetla, zamknij pierwsze okno.")

plt.show()