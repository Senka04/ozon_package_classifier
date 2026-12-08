# Классификация состояния коробок — ResNet18

Локальная версия проекта синхронизирована с последним успешным экспериментом в Kaggle.

## Результат последнего эксперимента

На показанной тестовой выборке из 147 изображений получено:
- Test accuracy: **90,48%**
- Macro F1-score: **90,31%**.
- Weighted F1-score: **90,46%**.
- Intact: precision 90,48%, recall 87,69%, F1 89,06% (support 65).
- Damaged: precision 90,48%, recall 92,68%, F1 91,57% (support 82).
- Лучшая эпоха: 13; early stopping завершился на 23-й эпохе.

## Конфигурация обучения

- Архитектура: ResNet18 с предобученными весами ImageNet.
- Классификационная голова: Dropout(0.3) + Linear.
- Optimizer: AdamW.
- Learning rate: `3e-5`.
- Weight decay: `5e-4`.
- Batch size: `32`.
- Максимум эпох: `60`.
- Early stopping: `patience=10`, критерий — минимальный `val_loss`.
- Разделение: train/validation/test = `70/15/15`, стратифицированное, `random_state=42`.
- Классы: `intact` (0), `damaged` (1).

## Структура датасета

Датасет: https://www.kaggle.com/datasets/senka04/boxes-damaged-and-intact

Распакуйте фотографии так:

```text
data/raw/
├── intact/
└── damaged/
```

## Установка

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Обучение

Из корня проекта:

```bash
python -m scripts.train --data data/raw --output models/best_model.pth
```

```bash
python -m scripts.train --lr 3e-5 --weight-decay 5e-4 --batch-size 32 --epochs 60 --patience 10
```

## Предсказание

```bash
python -m scripts.predict path/to/photo.jpg --model models/best_model.pth
```

Можно указать папку вместо одного изображения.

## Streamlit-приложение

```bash
streamlit run app.py
```

Приложение использует классификатор целого изображения. Чекпойнт `models/best_model.pth` нужно положить вручную после обучения.

## Демонстрация

[Посмотреть результаты работы приложения](docs/demo.md)