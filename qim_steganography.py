import numpy as np
from PIL import Image
import bitarray
import math
import os
import matplotlib.pyplot as plt


class QIM:
    def __init__(self):
        self.q = None
        self.message_length = None

    def calculate_psnr(self, original, encoded):
        mse = np.mean((original - encoded) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 255.0
        return 20 * math.log10(max_pixel / math.sqrt(mse))

    def open_image(self, path):
        try:
            img = Image.open(path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            return np.array(img)
        except Exception as e:
            print(f"Ошибка открытия изображения: {e}")
            return None

    def save_image(self, array, path):
        try:
            Image.fromarray(array.astype('uint8')).save(path)
            return True
        except Exception as e:
            print(f"Ошибка сохранения изображения: {e}")
            return False

    def encode(self, image_path, message, output_path, q=None):
        img_array = self.open_image(image_path)
        if img_array is None:
            return False

        if q is None:
            while True:
                try:
                    q = int(input("Введите шаг квантования q: "))
                    if 1 <= q <= 255:
                        break
                    print("Шаг должен быть между 1 и 255")
                except ValueError:
                    print("Введите целое число")

        self.q = q
        original_array = img_array.copy()

        ba = bitarray.bitarray()
        ba.frombytes(message.encode('utf-8'))
        self.message_length = len(ba)
        termination_bits = bitarray.bitarray('00000000')
        ba.extend(termination_bits)

        available_bits = (img_array.size - 3)
        if len(ba) > available_bits:
            print(f"Ошибка: Сообщение слишком длинное. Максимум: {available_bits} бит")
            return False

        message_len_bytes = len(message.encode('utf-8'))
        img_array[0, 0, 0] = q
        img_array[0, 0, 1] = message_len_bytes // 256
        img_array[0, 0, 2] = message_len_bytes % 256

        counter = 0
        height, width, _ = img_array.shape
        for i in range(height):
            for j in range(width):
                if i == 0 and j == 0:
                    continue

                for k in range(3):
                    if counter < len(ba):
                        img_array[i, j, k] = q * (img_array[i, j, k] // q) + (q // 2) * ba[counter]
                        counter += 1
                    else:
                        break

        psnr = self.calculate_psnr(original_array, img_array)
        print(f"PSNR: {psnr:.2f} dB")
        print(f"Использовано бит: {len(ba)}")
        print(f"Длина сообщения: {message_len_bytes} байт")
        print(f"Шаг квантования q: {q}")

        if self.save_image(img_array, output_path):
            print(f"Сообщение успешно встроено в {output_path}")
            return True
        return False

    def decode(self, image_path, q):
        img_array = self.open_image(image_path)
        if img_array is None:
            return None

        bit_str = ""
        termination_seq = "00000000"
        found_termination = False

        height, width, _ = img_array.shape
        for i in range(height):
            for j in range(width):
                if i == 0 and j == 0:
                    continue

                for k in range(3):
                    c = img_array[i, j, k]
                    C0 = q * (c // q)
                    C1 = C0 + (q // 2)

                    diff0 = abs(int(c) - int(C0))
                    diff1 = abs(int(c) - int(C1))
                    bit_str += "0" if diff0 < diff1 else "1"

                    if len(bit_str) >= 8 and bit_str[-8:] == termination_seq:
                        found_termination = True
                        bit_str = bit_str[:-8]
                        break

                if found_termination:
                    break
            if found_termination:
                break

        try:
            ba = bitarray.bitarray(bit_str)
            return ba.tobytes().decode('utf-8')
        except Exception as e:
            print(f"Ошибка декодирования: {e}")
            return None

    def test_robustness(self, stego_path, q):

        tests = [
            ('jpeg', 80),
            ('jpeg', 60),
            ('jpeg', 40),
            ('noise', 5),
            ('crop', 5)
        ]

        print("\nТестирование устойчивости:")
        print("------------------------")

        img = Image.open(stego_path)
        img_array = np.array(img)

        for test_name, param in tests:
            temp_file = f"temp_{test_name}_{param}.png"

            # Применяем обработку
            if test_name == 'jpeg':
                img.save(temp_file, quality=param)
            elif test_name == 'noise':
                noise = np.random.normal(0, param, img_array.shape)
                noisy_img = np.clip(img_array + noise, 0, 255).astype('uint8')
                Image.fromarray(noisy_img).save(temp_file)
            elif test_name == 'crop':
                w, h = img.size
                crop_size = int(min(w, h) * param / 100)
                cropped = img.crop((crop_size, crop_size, w - crop_size, h - crop_size))
                cropped.save(temp_file)

            # Пытаемся извлечь сообщение
            decoded = self.decode(temp_file, q)
            success = decoded is not None
            status = "УСПЕХ" if success else "ПРОВАЛ"
            print(f"{test_name} {param}: {status}")

            # Удаляем временный файл
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def compare_histograms(self, original_path, stego_path):
        """Сравнение гистограмм оригинального и стегоизображения"""
        original = self.open_image(original_path)
        stego = self.open_image(stego_path)

        if original is None or stego is None:
            return

        plt.figure(figsize=(15, 5))
        colors = ('red', 'green', 'blue')
        channel_names = ('Красный канал', 'Зеленый канал', 'Синий канал')

        for i, (color, name) in enumerate(zip(colors, channel_names)):
            plt.subplot(1, 3, i + 1)
            plt.hist(original[..., i].ravel(), bins=256, alpha=0.5,
                     color=color, label='Оригинал')
            plt.hist(stego[..., i].ravel(), bins=256, alpha=0.5,
                     color='gray', label='Стего')
            plt.title(name)
            plt.xlabel('Значение пикселя')
            plt.ylabel('Частота')
            plt.legend()

        plt.tight_layout()
        plt.show()


def main():
    stego = QIM()

    while True:
        print("\nГлавное меню:")
        print("1. Встроить сообщение в изображение")
        print("2. Извлечь сообщение из изображения")
        print("3. Эксперименты (оценка устойчивости и гистограммы)")
        print("4. Выход")

        choice = input("Выберите действие (1-4): ")

        if choice == '1':
            image_path = input("Введите путь к исходному изображению: ")
            message = input("Введите сообщение для встраивания: ")
            output_path = input("Введите путь для сохранения стегоизображения: ")

            if not os.path.exists(image_path):
                print("Ошибка: файл не существует")
                continue

            stego.encode(image_path, message, output_path)

        elif choice == '2':
            image_path = input("Введите путь к стегоизображению: ")
            if not os.path.exists(image_path):
                print("Ошибка: файл не существует")
                continue

            q = int(input("Введите шаг квантования q: "))
            message = stego.decode(image_path, q)

            if message:
                print("\nИзвлеченное сообщение:")
                print("---------------------")
                print(message[:200] + ("..." if len(message) > 200 else ""))
                print(f"\nДлина сообщения: {len(message)} символов")
            else:
                print("Не удалось извлечь сообщение")

        elif choice == '3':
            print("\nЭксперименты:")
            print("1. Тестирование устойчивости")
            print("2. Сравнение гистограмм")
            print("3. Назад")

            exp_choice = input("Выберите эксперимент (1-3): ")

            if exp_choice == '1':
                stego_path = input("Введите путь к стегоизображению: ")
                if not os.path.exists(stego_path):
                    print("Ошибка: файл не существует")
                    continue

                q = int(input("Введите шаг квантования q: "))
                stego.test_robustness(stego_path, q)

            elif exp_choice == '2':
                original = input("Введите путь к оригинальному изображению: ")
                stego_img = input("Введите путь к стегоизображению: ")

                if not os.path.exists(original) or not os.path.exists(stego_img):
                    print("Ошибка: файл не существует")
                    continue

                stego.compare_histograms(original, stego_img)

            elif exp_choice == '3':
                continue
            else:
                print("Некорректный выбор")

        elif choice == '4':
            print("Выход из программы")
            break

        else:
            print("Некорректный выбор")


if __name__ == "__main__":
    main()
