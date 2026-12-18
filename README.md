# lab2_PROJECT — Аналіз даних Breast Cancer

Модульний Python-проєкт для лабораторної роботи №2 з дисципліни «Технології розробки інтелектуальних систем». Реалізує конвеєр завантаження й підготовки даних набору Breast Cancer (`scikit-learn`), бінарну класифікацію (Random Forest, Logistic Regression), кластеризацію (K-means + PCA), серіалізацію найкращої моделі та модульне тестування.

## Структура проєкту

```text
lab2_PROJECT/
├── data/
│   └── dataset.csv
├── models/
│   └── model.pkl
├── reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── models.py
│   ├── evaluator.py
│   └── clustering.py
├── tests/
│   └── test_models.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## Датасет

Використовується набір `Breast Cancer Wisconsin (Diagnostic)` (`sklearn.datasets.load_breast_cancer`):
- Кількість записів: 569 (357 доброякісних — клас `1`, 212 злоякісних — клас `0`).
- Кількість ознак: 30 числових (`float64`), пропусків і дублікатів немає.
- Розбиття вибірки: 80 % навчальна (455) / 20 % тестова (114), стратифіковано (`random_state=42`).

## Залежності

Основні пакети фіксуються у `requirements.txt` (у використаному середовищі):
- `pandas==3.1.2`
- `numpy==2.5.5`
- `scikit-learn==1.10.0`
- `matplotlib==3.11.2`
- `seaborn==0.13.2`
- `joblib==1.6.0`
- `pytest==9.2.0`
- `flake8==7.5.0`

## Встановлення та запуск

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Якщо виникне помилка імпорту `src`, запускайте тести через `python -m pytest tests/ -v`.

## Основні результати

| Модель | Accuracy | Precision | Recall | F1-score | Recall (клас 0) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`n_estimators=100`) | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9286 | 0.9939 |
| Logistic Regression (`C=0.1`) | 0.9737 | 0.9726 | 0.9861 | 0.9793 | 0.9524 | 0.9957 |

- Найкраща збережена модель: `Logistic Regression (C=0.1)` у складі `Pipeline`.
- Кластеризація K-means: оптимальне `k = 2` (`Silhouette Score = 0.3434`, `Inertia = 11595.53`).
- Пояснена дисперсія перших двох компонент PCA: `63.24%` (`PC1 = 44.27%`, `PC2 = 18.97%`).