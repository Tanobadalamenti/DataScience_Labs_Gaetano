import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchsummary import summary

from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

#Creiamo i path per salvare i dati
#Cartelle
script_dir = os.path.dirname(os.path.abspath(__file__)) #Prende il nome della cartella in cui si trova il file
data_dir = os.path.join(script_dir, "data") #crea un path con alla fine data
img_dir = os.path.join(script_dir, "img")
os.makedirs(data_dir, exist_ok=True) # crea cartella con il path precedente
os.makedirs(img_dir, exist_ok=True) # crea cartella con il path precedente

np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

##PUNTO A

X = np.random.randint(0, 1000, size=(10000, 3)) #shape=(10000, 2)
y = np.sum(X, axis=1).reshape(-1, 1) #shape=(1000, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Creiamo la Classe di Dataset

class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, Y):
        self.x = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(Y, dtype=torch.float32)
        self.len = self.x.shape[0]

    def __len__(self):
        return self.len
    
    def __getitem__(self, index):
        return self.x[index], self.y[index]
    
#Creiamo i Dataset
train_dataset = Dataset(X_train, y_train)
val_dataset = Dataset(X_test, y_test) #Perché il test glielo forniremo dopo

#Creiamo i DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

print(train_loader)

##PUNTO B

#Vogliamo una rete con due layer nascosti da 64 neuroni
class DenseNN(nn.Module):
    def __init__(self):
        super(DenseNN, self).__init__()
        self.fc1 = nn.Linear(X.shape[1], 64) #cosi posso anche aggiungere colonne a X
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1) #output scalare

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Lista dei Learning Rate da testare
learning_rates = [0.1, 0.01, 0.001, 0.0001]

# Dizionario per salvare i risultati di ogni esperimento
# Struttura: { 0.01: {'train': [], 'val': []}, ... }
history = {} 

epochs = 100
model_save_base_path = os.path.join(data_dir, "somma_model_lr")


# --- CICLO PRINCIPALE SUI LEARNING RATES ---
for lr in learning_rates:
    print(f"\n--- Inizio Training con Learning Rate: {lr} ---")
    
    # 1. IMPORTANTE: Reinizializziamo il modello da zero per ogni LR!
    # Se non lo facciamo, continuiamo ad allenare i pesi vecchi.
    model = DenseNN().to(device)
    
    # 2. Reinizializziamo optimizer con il LR corrente
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Liste temporanee per questo LR
    train_losses = []
    val_losses = []

    # --- CICLO DI TRAINING (EPOCHS) ---
    for epoch in range(epochs):
        # Training
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
        
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # Validation
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item() * inputs.size(0)
        
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)

        # Log ogni 10 epoche per non intasare la console
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train: {epoch_loss:.4f} | Val: {epoch_val_loss:.4f}")

    # Salviamo i risultati nel dizionario globale
    history[lr] = {
        'train': train_losses,
        'val': val_losses
    }
    
    # Salva un modello diverso per ogni LR
    torch.save(model.state_dict(), f"{model_save_base_path}_{lr}.pth")

print("\nTraining Completato per tutti i Learning Rates.")

# --- PLOTTING UNICO ---
plt.figure(figsize=(12, 8))

# Iteriamo sui risultati salvati
for lr, data in history.items():
    # Plot Train (Linea Continua)
    # Usiamo p per catturare il colore assegnato automaticamente e riusarlo per la validation
    p = plt.plot(range(1, epochs + 1), data['train'], label=f'Train (lr={lr})')
    color = p[0].get_color()
    
    # Plot Val (Linea Tratteggiata, stesso colore)
    plt.plot(range(1, epochs + 1), data['val'], linestyle='--', color=color, alpha=0.7) #label=f'Val (lr={lr})'

plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Confronto Learning Rates: Linea continua = Train, Tratteggiata = Val')

# Gestione griglia
plt.gca().xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
plt.grid(True, which='major', linestyle='-', alpha=0.6)
plt.grid(True, which='minor', linestyle=':', alpha=0.3)

plt.legend()
plt.tight_layout()

# Salvataggio
plt.savefig(os.path.join(img_dir, "Compare_LR_Loss.png"), dpi=300, bbox_inches='tight')
print("Figura Compare_LR_Loss.png salvata")
#plt.show()

# PER RELAZIONE: alla prima epoca train loss è altissimo perché ai primi step i valori sono ancora tutti casuali,
#                quando arriva il test invece ha già visto 10mila somme


print("Riassunto modello")
summary(model, (X.shape[1],))


## PUNTO E
# while True:
#     num1 = input("\nInserisci il primo numero (o 'q' per uscire): ")
#     if num1.lower() == 'q':
#         break
#     num2 = input("Inserisci il secondo numero:\t")

#     num1, num2 = float(num1), float(num2)
#     somma_vera = num1 + num2

#     #Trasformiamo l'input in un tensore (serve che sia float 32)
#     input_casuale = torch.tensor([[num1, num2]], dtype=torch.float32, device=device)

#     #come abbiamo fatto nel validation
#     model.eval()
#     with torch.no_grad():
#         output = model(input_casuale)
    
#     somma_predetta = output.item()

#     print(f"Input:           {num1}, {num2}")
#     print(f"Somma reale:     {somma_vera:.2f}")
#     print(f"Somma predetta:  {somma_predetta:.2f}")
#     print(f"Differenza:      {somma_vera - somma_predetta:.2f}")


##PUNTO F

test_cases = [[5, 7], [100, 200], [535.7958, 274.4633], [400, 200], [999, 999], [2, 3], [856, 239]]
test_cases = [[5, 7, 6], [100, 200, 300], [535.7958, 274.4633, 245.3563], [400, 200, 235], [999, 999, 463], [2, 3, 1], [856, 239, 324]]

print("\n--- Test su casi specifici ---")

model.eval()
with torch.no_grad():
    for coppia in test_cases:
        input_tensor = torch.tensor([coppia], dtype=torch.float32).to(device)
        
        # Predizione
        output = model(input_tensor)
        
        predizione = output.item()
        reale = sum(coppia)
        
        print(f"Input: {coppia} | Reale: {reale:.2f} | Predetto: {predizione:.2f} | Diff: {reale - predizione:.2f}")