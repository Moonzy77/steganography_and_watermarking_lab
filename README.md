# Steganography and Watermarking Lab

Практический проект по скрытию информации в изображениях, стегоанализу и цифровым водяным знакам. В папке собраны три самостоятельных инструмента, каждый из которых отвечает за отдельную задачу в области защиты и сокрытия данных.

## Состав проекта

- `qim_steganography.py` - встраивание и извлечение сообщений в изображение методом `QIM`
- `qim_steganalysis_detector.py` - детектор стегоизображений на основе статистических признаков и `RandomForest`
- `frequency_domain_watermarking.py` - встраивание и извлечение цифрового водяного знака в частотной области

## Что умеет проект

### `qim_steganography.py`

- встраивание текстового сообщения в изображение
- извлечение сообщения из стегоизображения
- оценка `PSNR`
- тестирование устойчивости после `JPEG`, шума и кадрирования
- сравнение гистограмм оригинала и стегоизображения

### `qim_steganalysis_detector.py`

- извлечение признаков `QIM`
- обучение модели `RandomForest`
- сохранение и загрузка обученной модели
- анализ одиночного изображения
- хранение истории обучения
- запуск как через меню, так и через аргументы командной строки

### `frequency_domain_watermarking.py`

- встраивание водяного знака в частотной области
- извлечение водяного знака
- оценка качества через `PSNR` и `SSIM`
- визуальное сравнение изображений

## Зависимости

Установка библиотек:

```bash
python3 -m pip install numpy pillow bitarray matplotlib opencv-python scikit-learn scipy tqdm scikit-image
```

Используемые библиотеки:

- `numpy`
- `Pillow`
- `bitarray`
- `matplotlib`
- `opencv-python`
- `scikit-learn`
- `scipy`
- `tqdm`
- `scikit-image`

## Запуск

Встраивание и извлечение сообщения:

```bash
python3 qim_steganography.py
```

Стегоанализ:

Интерактивный режим:

```bash
python3 qim_steganalysis_detector.py
```

CLI-режим:

```bash
python3 qim_steganalysis_detector.py --cli --train --clean_dir clean_images --stego_dir stego_images
python3 qim_steganalysis_detector.py --cli --analyze image.png
```

Цифровой водяной знак:

```bash
python3 frequency_domain_watermarking.py
```
