import cv2
import numpy as np
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import os


def print_colored(text, color):
    colors = {
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'purple': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[97m',
        'end': '\033[0m'
    }
    print(f"{colors.get(color, '')}{text}{colors['end']}")


def print_menu():
    """Отображение главного меню"""
    print("\n" + "=" * 56)
    print_colored("Встраивание ЦВЗ в частотную область цифровых изображений", 'cyan')
    print("=" * 56)
    print_colored("1. Встроить ЦВЗ в изображение", 'green')
    print_colored("2. Извлечь ЦВЗ из изображения", 'blue')
    print_colored("3. Оценить качество (PSNR/SSIM)", 'yellow')
    print_colored("4. Выход", 'red')
    print("=" * 56)


def validate_image_path(path):
    """Проверка существования файла изображения"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")
    if not path.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise ValueError("Поддерживаются только файлы .png, .jpg, .jpeg")
    return path


def embed_watermark(container_path, watermark_path, output_path, alpha=0.03):
    """Встраивает цвз в изображение"""
    try:
        # Проверка существования файлов
        container_path = validate_image_path(container_path)
        watermark_path = validate_image_path(watermark_path)

        container = cv2.imread(container_path)
        watermark = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)

        if container is None:
            raise ValueError(f"Не удалось загрузить изображение: {container_path}")
        if watermark is None:
            raise ValueError(f"Не удалось загрузить водяной знак: {watermark_path}")


        container = cv2.resize(container, (512, 512))
        watermark = cv2.resize(watermark, (64, 64))

        ycrcb = cv2.cvtColor(container, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0].astype(np.float32) / 255.0

        for i in range(0, 512, 8):
            for j in range(0, 512, 8):
                block = y_channel[i:i + 8, j:j + 8]
                dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
                if i // 8 < 64 and j // 8 < 64:
                    dct_block[3, 3] += alpha * (watermark[i // 8, j // 8] / 255.0)
                y_channel[i:i + 8, j:j + 8] = idct(idct(dct_block.T, norm='ortho').T, norm='ortho')

        ycrcb[:, :, 0] = np.clip(y_channel * 255, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        cv2.imwrite(output_path, result)
        print(f"Успешно! Результат сохранён в {output_path}")
        return result

    except Exception as e:
        print(f"Ошибка: {str(e)}")
        return None


def extract_watermark(watermarked_path, original_path, output_path, alpha=0.1, watermark_size=(64, 64)):
    """Извлечение ЦВЗ из изображения"""
    try:
        # Проверка и загрузка изображений
        watermarked_path = validate_image_path(watermarked_path)
        original_path = validate_image_path(original_path)

        watermarked = cv2.imread(watermarked_path, cv2.IMREAD_GRAYSCALE)
        original = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)

        if watermarked is None or original is None:
            raise ValueError("Ошибка загрузки изображений!")


        watermarked = cv2.resize(watermarked, (512, 512))
        original = cv2.resize(original, (512, 512))

        # Извлечение водяного знака
        blocks_w = [watermarked[i:i + 8, j:j + 8] for i in range(0, 512, 8) for j in range(0, 512, 8)]
        blocks_o = [original[i:i + 8, j:j + 8] for i in range(0, 512, 8) for j in range(0, 512, 8)]

        extracted_watermark = np.zeros(watermark_size).flatten()

        for idx in range(len(extracted_watermark)):
            dct_w = dct(dct(blocks_w[idx].T, norm='ortho').T, norm='ortho')
            dct_o = dct(dct(blocks_o[idx].T, norm='ortho').T, norm='ortho')
            extracted_watermark[idx] = (dct_w[3, 3] - dct_o[3, 3]) / alpha

        extracted_watermark = extracted_watermark.reshape(watermark_size)
        extracted_watermark = np.clip(extracted_watermark, 0, 255).astype(np.uint8)
        cv2.imwrite(output_path, extracted_watermark)
        print_colored(f"\n✓ Водяной знак успешно извлечен! Результат сохранен в {output_path}", 'green')
        return extracted_watermark

    except Exception as e:
        print_colored(f"\n✗ Ошибка: {str(e)}", 'red')
        return None

def evaluate_quality(original_path, watermarked_path):
    """Оценка качества"""
    try:
        original_path = validate_image_path(original_path)
        watermarked_path = validate_image_path(watermarked_path)

        original = cv2.imread(original_path)
        watermarked = cv2.imread(watermarked_path)

        if original is None or watermarked is None:
            raise ValueError("Ошибка загрузки изображений!")


        original = cv2.resize(original, (512, 512))
        watermarked = cv2.resize(watermarked, (512, 512))


        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        watermarked_rgb = cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB)


        psnr_val = psnr(original, watermarked)
        ssim_val = ssim(original, watermarked, multichannel=True, channel_axis=2)

        # Вывод результатов
        print("\n" + "-" * 50)
        print_colored("ОЦЕНКА КАЧЕСТВА ВСТРАИВАНИЯ", 'cyan')
        print("-" * 50)
        print_colored(f"PSNR: {psnr_val:.2f} dB", 'yellow')
        print_colored(f"SSIM: {ssim_val:.4f}", 'yellow')
        print("-" * 50)

        # Визуализация
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(original_rgb)
        plt.title("Оригинал")
        plt.subplot(1, 2, 2)
        plt.imshow(watermarked_rgb)
        plt.title("С ЦВЗ")
        plt.show()

    except Exception as e:
        print_colored(f"\n✗ Ошибка: {str(e)}", 'red')

def main():
    """Главная функция программы"""
    while True:
        print_menu()
        choice = input("Выберите действие (1-4): ")

        if choice == "1":
            print("\n" + "=" * 50)
            print_colored("ВСТРАИВАНИЕ ВОДЯНОГО ЗНАКА", 'green')
            print("=" * 50)
            container = input("Введите путь к изображению-контейнеру: ")
            watermark = input("Введите путь к водяному знаку: ")
            output = input("Введите путь для сохранения результата: ")
            alpha = float(input("Введите силу встраивания: "))
            embed_watermark(container, watermark, output, alpha)

        elif choice == "2":
            print("\n" + "=" * 50)
            print_colored("ИЗВЛЕЧЕНИЕ ВОДЯНОГО ЗНАКА", 'blue')
            print("=" * 50)
            watermarked = input("Введите путь к изображению с ЦВЗ: ")
            original = input("Введите путь к оригинальному изображению: ")
            output = input("Введите путь для сохранения извлеченного ЦВЗ: ")
            alpha = float(input("Введите силу встраивания: "))
            extract_watermark(watermarked, original, output, alpha)

        elif choice == "3":
            print("\n" + "=" * 50)
            print_colored("ОЦЕНКА КАЧЕСТВА СТЕГОИЗОБРАЖЕНИЯ", 'yellow')
            print("=" * 50)
            original = input("Введите путь к оригинальному изображению: ")
            watermarked = input("Введите путь к изображению с ЦВЗ: ")
            evaluate_quality(original, watermarked)

        elif choice == "4":
            print_colored("\nВыход из программы...", 'red')
            break

        else:
            print_colored("\nНекорректный ввод! Попробуйте снова.", 'red')


if __name__ == "__main__":
    main()
