import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

num_samples = 3000  # Numero di esempi gigante per soddisfare le proporzioni di Scikit-Learn
input_size = 10000

# ==========================================
# GESTIONE DELLA CARTELLA DI DESTINAZIONE
# ==========================================
# Definiamo la cartella e la creiamo se non esiste (exist_ok=True evita crash se c'è già)
cartella_destinazione = Path("toy_assets")
cartella_destinazione.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. GENERAZIONE DATASET
# ==========================================
print(f"Generazione dataset massivo nella cartella '{cartella_destinazione}' in corso...")

D = np.random.rand(num_samples, input_size).astype(np.float32)

# Forziamo una distribuzione uniforme perfetta: 100 immagini esatte per ogni numerosità da 1 a 30
N_list = np.repeat(np.arange(1, 31), 100)
np.random.shuffle(N_list) # Mischiamo l'ordine

# Aggiungiamo le variabili confondenti fittizie per l'analisi geometrica
cumArea_list = np.random.rand(num_samples) * 100
CH_list = np.random.rand(num_samples) * 50

# Uniamo il percorso della cartella al nome del file usando l'operatore / di pathlib
percorso_dataset = cartella_destinazione / 'toy_dataset.npz'
np.savez(percorso_dataset, D=D, N_list=N_list, cumArea_list=cumArea_list, CH_list=CH_list)
print(f">> [OK] {percorso_dataset} creato.")

# ==========================================
# 2. GENERAZIONE MODELLI DUALI
# ==========================================
print("\nGenerazione modelli (Uniforme e Zipfiano)...")

# --- Modello 1: Addestramento Fittizio Uniforme ---
model_uniform = nn.Sequential(
    nn.Linear(input_size, 500),
    nn.ReLU(),
    nn.Linear(500, 30)
)
percorso_uniforme = cartella_destinazione / 'toy_uniform_model.pkl'
with open(percorso_uniforme, 'wb') as f:
    torch.save(model_uniform, f)
print(f">> [OK] {percorso_uniforme} creato.")


# --- Modello 2: Addestramento Fittizio Zipfiano ---
model_zipfian = nn.Sequential(
    nn.Linear(input_size, 500),
    nn.ReLU(),
    nn.Linear(500, 30)
)
percorso_zipfiano = cartella_destinazione / 'toy_zipfian_model.pkl'
with open(percorso_zipfiano, 'wb') as f:
    torch.save(model_zipfian, f)
print(f">> [OK] {percorso_zipfiano} creato.\nToy assets creati nella cartella toy_assets")