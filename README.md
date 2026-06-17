# ECG5000 — CNN simples × TCN

Classificação de batimentos de ECG em 5 classes, comparando uma implementação de CNN com uma de TCN utilizando PyTorch.

## Como rodar

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ecg.py
```

Por padrão usa a GPU da Apple (MPS). Se não for um processador Apple Silicon, troque na linha 16 do `ecg.py`:

```python
dev = "mps"

por:

dev = "cpu"
```



## Dataset

- **Nome:** ECG5000
- **Conteúdo:** 5000 batimentos de ECG, 140 pontos cada, 5 classes (desbalanceadas)
- **Fonte:** UCR/UEA Time Series Classification Archive
- **Origem dos sinais:** BIDMC Congestive Heart Failure Database (PhysioNet)
- **Página:** https://www.timeseriesclassification.com/description.php?Dataset=ECG5000
- **Download:** https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip

Arquivos em `data/ECG5000/`
