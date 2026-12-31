```powershell
# 1. Descarregar/carregar datasets e gerar dataset_summary.csv
python -m src.data

# 2. Correr o baseline (GBR sem tuning)
python -m src.experiments

# 3. Correr o tuning KFold (5 folds) das 4 famílias nos 3 datasets (~12 min)
python -m src.tuning

# 4. Gerar as figuras base e comparativas (300 DPI)
python -m src.plots --mode all

# 5. Correr as análises diagnósticas + 2 figuras extra (~1 min)
python -m src.analysis
```
