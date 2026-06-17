import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

d = np.vstack([np.loadtxt("data/ECG5000/ECG5000_TRAIN.txt"),
               np.loadtxt("data/ECG5000/ECG5000_TEST.txt")]).astype("float32") #carrega todos os dados
X, y = d[:, 1:], d[:, 0].astype("int64") - 1 #primeiro elemento é o label, resto são os sinais (1-5 -> 0-4)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0) #30% pra teste
Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=0) #20% do resto para validação
m, s = Xtr.mean(), Xtr.std()
Xtr, Xva, Xte = (Xtr - m) / s, (Xva - m) / s, (Xte - m) / s

dev = "mps" #apple silicon, caso seja outro, usar "cpu"
Xtr_t = torch.tensor(Xtr).unsqueeze(1).to(dev)
ytr_t = torch.tensor(ytr).to(dev)
Xva_t = torch.tensor(Xva).unsqueeze(1).to(dev)
Xte_t = torch.tensor(Xte).unsqueeze(1).to(dev)
w = torch.tensor(len(ytr) / (5 * np.bincount(ytr)), dtype=torch.float32).to(dev) #balanceamento

########################## CNN Simples

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 5))

    def forward(self, x):
        return self.net(x)


########################## TCN        

class Chomp(nn.Module): # olha só o passado
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x):
        return x[:, :, :-self.c]


class TBlock(nn.Module):
    def __init__(self, i, o, dil):
        super().__init__()
        p = 6 * dil
        self.net = nn.Sequential(
            nn.Conv1d(i, o, 7, padding=p, dilation=dil), Chomp(p), nn.BatchNorm1d(o), nn.ReLU(),
            nn.Conv1d(o, o, 7, padding=p, dilation=dil), Chomp(p), nn.BatchNorm1d(o), nn.ReLU())
        self.down = nn.Conv1d(i, o, 1) if i != o else None

    def forward(self, x):
        r = x if self.down is None else self.down(x)
        return torch.relu(self.net(x) + r)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            TBlock(1, 32, 1), 
            TBlock(32, 32, 2), 
            TBlock(32, 32, 4), 
            TBlock(32, 32, 8),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 5))

    def forward(self, x):
        return self.net(x)


def run(model):
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4) #otimizador - Adam
    loss = nn.CrossEntropyLoss(weight=w) # função de perda
    best_f1, best, bad = 0, None, 0
    for e in range(1, 61):
        model.train() # treinamento
        perm = torch.randperm(len(Xtr_t)) # embaralha os dados para treino
        tot, nb = 0.0, 0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64] # pega os indices para o batch
            opt.zero_grad()
            l = loss(model(Xtr_t[idx]), ytr_t[idx]) # calcula a perda
            l.backward() # backpropagation
            opt.step() # otimiza
            tot, nb = tot + l.item(), nb + 1
        model.eval()
        with torch.no_grad():
            f = f1_score(yva, model(Xva_t).argmax(1).cpu().numpy(), average="macro") # roda o modelo em validação
        print(f"  época {e:2d} | loss treino {tot / nb:.3f} | f1 val {f:.3f}") 
        if f > best_f1: # armazena o melhor f1 até agora
            best_f1, best, bad = f, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad == 8: # se não melhorar por 8 epocas, encerra
                break
    model.load_state_dict(best) # carrega o melhor modelo
    model.eval() # avaliação
    with torch.no_grad():
        p = model(Xte_t).argmax(1).cpu().numpy() # pega as predições do modelo
    return accuracy_score(yte, p), f1_score(yte, p, average="macro") # calcula acurácia e f1

for name, M in [("CNN simples", CNN), ("TCN", TCN)]:
    print(f"\n=== {name} ===")
    acc, f1 = run(M())
    print(f"{name}: acuracia={acc:.3f} f1_macro={f1:.3f}")
