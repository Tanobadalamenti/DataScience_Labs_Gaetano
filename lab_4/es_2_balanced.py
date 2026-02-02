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

rng = np.random.default_rng(seed=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#### ----- INIZIO ESERCIZIO -----

#Dobbiamo forzare il Dataset ad avere 33% pos, 33% neg e 33% zero

n_samples = 10000 #n dati di partenza
n_zeros = n_samples // 3 #return an integer

X = np.random.randint(-999, 1000, size=(n_samples, 2)) #shape=(10000, 2)
X[:n_zeros, 1] = -X[:n_zeros, 0] #ora i primi n_zeros elementi hanno le colonne opposte
y = np.sum(X, axis=1).reshape(-1, 1) #shape=(1000, 1)
y = np.sign(y) + 1 #ora è un array di soli 0, 1, 2

#Per essere certi possiamo usare np.unique
unique, counts = np.unique(y, return_counts=True)
print("Distribuzione Dataset nelle 3 classi:")
print(dict(zip(unique.tolist(), counts.tolist())))

#Tanto non abbiamo problemi perché train_test_split fa lo shuffle
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- COSTRUZIONE CLASSE DATASET ---

class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, Y):
        self.x = torch.tensor(X, dtype=torch.float32)
        #al posto di usare onehot encoding posso cambiare il tipo di y con torch.long
        self.y = torch.tensor(Y, dtype=torch.long).view(-1) #per questo crossentropy vuole vettori 1D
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

# --- COSTRUZIONE RETE NEURALE ---

#Vogliamo una rete con due layer nascosti da 64 neuroni
class DenseNN(nn.Module):
    def __init__(self):
        super(DenseNN, self).__init__()
        self.fc1 = nn.Linear(X.shape[1], 64) #cosi posso anche aggiungere colonne a X
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 3) #ora abbiamo 3 casi differenti

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

#Definiamo modello, loss function e ottimizzatore
model = DenseNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)




# --- TRAINING ---
model_save_path = os.path.join(data_dir, "sign_model.pth")

if os.path.exists(model_save_path):
    print("Caricamento Modello...")
    model.load_state_dict(torch.load(model_save_path))

else:

    epochs = 100
    train_losses = [] #come nel jupyter teniamo traccia della loss
    val_losses = []

    for epoch in range(epochs):
        model.train() #Settiamolo in mod training
        running_loss = 0.0 #loss di questa epoca

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device) #per spostare dati su disp

            optimizer.zero_grad() #azzeramento gradienti

            outputs = model(inputs) #Forward pass
            loss = criterion(outputs, labels) #Calcolo errore

            loss.backward() #Backward Propagation
            optimizer.step() #Aggiornamento pesi

            running_loss += loss.item() * inputs.size(0)
        
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # --- VALIDATION ---
        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels) #Calcoliamo così l'errore di validation

                running_val_loss += loss.item() * inputs.size(0)
            
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)


        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

    # Salvataggio fine training
    torch.save(model.state_dict(), model_save_path)
    print(f"Training completato. Modello salvato in '{model_save_path}'.")

    # Visualizziamo l'andamento della perdita durante il training
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_losses, label='Training Loss')
    plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (CrossEntropy)')
    plt.gca().xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    plt.gca().yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    plt.grid(True, which='major', linestyle='--', alpha=0.8, color='gray')
    plt.grid(True, which='minor', linestyle=':', alpha=0.6, color='gray')
    plt.title('Sign Model: Training vs Validation Losses')
    plt.legend()

    #Salvataggio
    plt.savefig(os.path.join(img_dir, "Sign_Train_Val_Loss.png"), dpi=300, bbox_inches='tight')
    print("Figura Sign_Train_Val_Loss.png salvata")

# PER RELAZIONE: alla prima epoca train loss è altissimo perché ai primi step i valori sono ancora tutti casuali,
#                quando arriva il test invece ha già visto 10mila somme


# print("Riassunto modello")
# summary(model, (X.shape[1],))

## PUNTO B
# Calcoliamo quanto è precisa la rete
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        predicted = torch.argmax(outputs.data, 1) # Tensore di 64 indici che indicano la prob più alta
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'\nAccuratezza sul Validation Set: {100 * correct / total:.2f}%')

##TEST COPPIE

test_cases = [[5, 7], [100, 200], [400, 200], [999, 999], [-50, -50], [-10, 10], [-5, 5], [-12.78, 12.78]]
test_cases = []
for i in range(5):
    x = rng.uniform(10, 100)
    test_cases.append([x, -x])
    z = np.random.randint(10, 100)
    test_cases.append([z, -z])
classes = ["Negativo", "Zero", "Positivo"] # Mappatura per leggere meglio il risultato

print("\n--- Test su casi specifici (Classificazione) ---")

model.eval()
with torch.no_grad():
    for coppia in test_cases:
        input_tensor = torch.tensor([coppia], dtype=torch.float32).to(device)
        
        output = model(input_tensor)
        predicted_idx = torch.argmax(output, dim=1).item() #indice della prob più alta
        
        # 3. Calcoliamo la realtà per confronto
        somma_reale = sum(coppia)
        
        #In questo modo posso lavorare senza problemi anche con i float
        if np.isclose(somma_reale, 0.0):
            segno_reale = 1
        else:
            segno_reale = int(np.sign(somma_reale)) + 1 #0, 1 o 2
            
        # 4. Stampiamo
        esito = "CORRETTO" if predicted_idx == segno_reale else "SBAGLIATO"
        
        print(f"Input: {coppia}")
        print(f"  Somma Reale: {somma_reale} -> Classe: {classes[segno_reale]}")
        print(f"  Predizione:  {classes[predicted_idx]} (Indice {predicted_idx})")
        print(f"  Esito: {esito}")

#PER RELAZIONE: Ci siamo resi conto che il modello non predice mai gli zeri; questo è dovuto al fatto che X, per come è stato
#               generato, quasi non ne contiene.
