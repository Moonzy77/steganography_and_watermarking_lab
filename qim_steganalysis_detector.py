import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle
from scipy.stats import skew, kurtosis
import json
from tqdm import tqdm
import argparse


class QIMSteganalysisDetector:
    def __init__(self, model_path='qim_detector.pkl', history_path='training_history.json'):
        self.model_path = model_path
        self.history_path = history_path
        self.clf = None
        self.scaler = None
        self.training_history = []
        self.load_history()

    def print_banner(self):
        print("""
        ***************************************
        *                                     *
        *      QIM Steganalysis Detector      *
        *      (Optimized for q=64)          *
        *                                     *
        ***************************************
        """)

    def compute_qim_features(self, img, q=64):
        """Вычисление признаков QIM-стего на основе остатков пикселей"""
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        remainders = img % q
        hist, _ = np.histogram(remainders, bins=q, range=(0, q))


        peak_0 = hist[0] / np.sum(hist)
        peak_q_half = hist[q // 2] / np.sum(hist)
        variance = np.var(remainders)
        skewness = skew(remainders.flatten())
        kurt = kurtosis(remainders.flatten())


        mean_diff = np.mean(np.abs(remainders[:-1, :] - remainders[1:, :]))  # Вертикальные различия
        uniformity = np.sum(hist ** 2) / (np.sum(hist) ** 2)  # Мера неравномерности

        return [peak_0, peak_q_half, variance, skewness, kurt, mean_diff, uniformity]

    def compute_qim_features_enhanced(img, q=64):
        base_features = compute_qim_features(img, q)  

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        remainders = img % q


        dct = cv2.dct(np.float32(img) / 255.0)
        h_corr = np.corrcoef(remainders[:-1, :].flatten(), remainders[1:, :].flatten())[
            0, 1]  # Горизонтальная корреляция
        v_corr = np.corrcoef(remainders[:, :-1].flatten(), remainders[:, 1:].flatten())[0, 1]  # Вертикальная корреляция

        return base_features + [
            np.sum(dct[3:, 3:] ** 2),
            h_corr,
            v_corr,
            np.median(remainders)
        ]


    def load_dataset(self, clean_dir, stego_dir, q=64, max_samples=1000):
        """Загрузка датасета с вычислением признаков"""
        X, y = [], []

        print("\nЗагрузка чистых изображений...")
        clean_files = [f for f in os.listdir(clean_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_samples]
        for img_name in tqdm(clean_files, desc="Чистые изображения"):
            img_path = os.path.join(clean_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            features = self.compute_qim_features(img, q)
            X.append(features)
            y.append(0)

        print("\nЗагрузка стего изображений...")
        stego_files = [f for f in os.listdir(stego_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_samples]
        for img_name in tqdm(stego_files, desc="Стего изображения"):
            img_path = os.path.join(stego_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            features = self.compute_qim_features(img, q)
            X.append(features)
            y.append(1)

        return np.array(X), np.array(y)

    def train_model(self, X, y, test_size=0.2):
        """Обучение модели"""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42
        )

        # Если модель уже существует
        if os.path.exists(self.model_path):
            self.load_model()
            print("Обнаружена существующая модель. Продолжаем обучение...")
        else:
            self.clf = RandomForestClassifier(n_estimators=100, random_state=42, warm_start=True)
            print("Создана новая модель.")

        self.clf.n_estimators += 50  # Добавляем деревья
        self.clf.fit(X_train, y_train)
        self.scaler = scaler

        # Оценка
        y_pred = self.clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        # Сохранение результатов
        result = {
            'accuracy': float(acc),
            'confusion_matrix': cm.tolist(),
            'n_estimators': self.clf.n_estimators,
            'dataset_size': len(X)
        }
        self.training_history.append(result)
        self.save_history()

        print("\nРезультаты оценки:")
        print(f"Точность: {acc * 100:.2f}%")
        print(f"Количество деревьев: {self.clf.n_estimators}")
        print("Матрица ошибок:")
        print(cm)

        return acc

    def save_model(self):
        """Сохранение модели"""
        with open(self.model_path, 'wb') as f:
            pickle.dump({'clf': self.clf, 'scaler': self.scaler}, f)

    def load_model(self):
        """Загрузка модели"""
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
        self.clf = data['clf']
        self.scaler = data['scaler']

    def analyze_image(self, image_path, q=64):
        """Анализ одиночного изображения"""
        if self.clf is None or self.scaler is None:
            print("Ошибка: модель не загружена")
            return

        img = cv2.imread(image_path)
        if img is None:
            print(f"Ошибка: не удалось загрузить {image_path}")
            return

        features = self.compute_qim_features(img, q)
        features_scaled = self.scaler.transform([features])

        prob = self.clf.predict_proba(features_scaled)[0]
        pred = self.clf.predict(features_scaled)[0]

        print("\nРезультат анализа:")
        print(f"Вероятность стего: {prob[1] * 100:.2f}%")
        print(f"Заключение: {'СТЕГО' if pred == 1 else 'ЧИСТОЕ'} изображение")

    def save_history(self):
        """Сохранение истории обучения"""
        with open(self.history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)

    def load_history(self):
        """Загрузка истории обучения"""
        if os.path.exists(self.history_path):
            with open(self.history_path, 'r') as f:
                self.training_history = json.load(f)

    def show_history(self):
        """Показать историю обучения"""
        if not self.training_history:
            print("История обучения пуста.")
            return

        print("\nИстория обучения:")
        for i, result in enumerate(self.training_history, 1):
            print(f"\nЭпоха {i}:")
            print(f"Точность: {result['accuracy'] * 100:.2f}%")
            print(f"Количество деревьев: {result['n_estimators']}")
            print(f"Размер датасета: {result['dataset_size']}")
            print("Матрица ошибок:")
            print(np.array(result['confusion_matrix']))

        # Статистика улучшений
        if len(self.training_history) > 1:
            last_acc = self.training_history[-1]['accuracy']
            best_acc = max([h['accuracy'] for h in self.training_history])
            print(f"\nЛучшая точность: {best_acc * 100:.2f}%")
            if last_acc == best_acc:
                print("Последняя модель является лучшей!")
            else:
                print(f"Текущая модель отстает от лучшей на {(best_acc - last_acc) * 100:.2f}%")


def main_menu():
    detector = QIMSteganalysisDetector()
    detector.print_banner()

    while True:
        print("\nГлавное меню:")
        print("1. Обучить модель")
        print("2. Проанализировать изображение")
        print("3. Показать историю обучения")
        print("4. Выход")

        choice = input("Выберите действие: ")

        if choice == '1':
            clean_dir = input(
                "Введите путь к папке с чистыми изображениями (по умолчанию 'clean_images'): ") or "clean_images"
            stego_dir = input(
                "Введите путь к папке со стего изображениями (по умолчанию 'stego_images'): ") or "stego_images"
            q = int(input("Введите шаг квантования QIM (по умолчанию 64): ") or "64")

            try:
                X, y = detector.load_dataset(clean_dir, stego_dir, q=q)
                if len(X) == 0:
                    print("Ошибка: нет данных для обучения")
                    continue

                detector.train_model(X, y)
                detector.save_model()
                print("Модель успешно обучена и сохранена!")
            except Exception as e:
                print(f"Ошибка при обучении: {e}")

        elif choice == '2':
            if not os.path.exists(detector.model_path):
                print("Модель не найдена. Сначала обучите модель.")
                continue

            detector.load_model()
            image_path = input("Введите путь к изображению для анализа: ")
            q = int(input("Введите шаг квантования QIM (по умолчанию 64): ") or "64")

            try:
                detector.analyze_image(image_path, q=q)
            except Exception as e:
                print(f"Ошибка при анализе: {e}")

        elif choice == '3':
            detector.show_history()

        elif choice == '4':
            print("Выход из программы.")
            break

        else:
            print("Неверный выбор. Пожалуйста, попробуйте снова.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QIM Steganalysis Detector")
    parser.add_argument('--cli', action='store_true', help="Запуск в командном режиме")
    parser.add_argument('-t', '--train', action='store_true', help="Обучить модель")
    parser.add_argument('-c', '--clean_dir', type=str, default="clean_images", help="Папка с чистыми изображениями")
    parser.add_argument('-s', '--stego_dir', type=str, default="stego_images", help="Папка со стего изображениями")
    parser.add_argument('-a', '--analyze', type=str, help="Проанализировать изображение")
    parser.add_argument('-q', '--quant_step', type=int, default=64, help="Шаг квантования QIM")
    args = parser.parse_args()

    detector = QIMSteganalysisDetector()

    if args.cli or args.train or args.analyze:

        if args.train:
            X, y = detector.load_dataset(args.clean_dir, args.stego_dir, q=args.quant_step)
            if len(X) == 0:
                print("Ошибка: нет данных для обучения")
                exit(1)

            detector.train_model(X, y)
            detector.save_model()
            print(f"Модель сохранена в {detector.model_path}")

        elif args.analyze:
            if not os.path.exists(detector.model_path):
                print(f"Ошибка: файл модели {detector.model_path} не найден")
                exit(1)

            detector.load_model()
            detector.analyze_image(args.analyze, q=args.quant_step)
    else:

        main_menu()
