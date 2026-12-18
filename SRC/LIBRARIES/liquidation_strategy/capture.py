import time
from datetime import datetime
from pathlib import Path
from playwright.sync_api import sync_playwright
import random

# /Users/sergeikoshelnyk/Documents/GitHub/CRYPTO_MACAQUES/SRC/LIBRARIES/liquidation_strategy/venv/bin/python /Users/sergeikoshelnyk/Documents/GitHub/CRYPTO_MACAQUES/SRC/LIBRARIES/liquidation_strategy/capture.py

URL = "https://www.coinglass.com/ru/LiquidationHeatMap/BTC"
SAVE_DIR = Path(__file__).resolve().parent / "images"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def take_screenshot():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=2,
            locale="ru-RU",
            color_scheme="dark",  # Сообщаем сайту, что включена тёмная тема
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        page = context.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)

        # Ждём появления страницы и плашки куки
        time.sleep(5)

        # 1. Закрываем плашку куки
        # try:
        #     cookie_btn = page.locator("button:has-text('Accept'), button:has-text('Принять'), button:has-text('Согласен'), button:has-text('Consent')").first
        #     if cookie_btn.is_visible(timeout=3000):
        #         cookie_btn.click()
        #         time.sleep(1)
        # except Exception:
        #     pass

        # 2. Дожидаемся полной отрисовки тепловой карты и подгрузки рекламы
        # time.sleep(6)

        # 3. Убираем нижнюю рекламную плашку по точному рисунку крестика (ищем и на странице, и внутри iframe)
        # close_selector = "svg:has(path[d^='M13.41 12L18.7 6.71001'])"
        # closed = False
        #
        # # Сначала ищем на основной странице
        # try:
        #     btn = page.locator(close_selector).last
        #     if btn.is_visible(timeout=2000):
        #         btn.click(force=True)
        #         closed = True
        #         time.sleep(0.5)
        # except Exception:
        #     pass
        #
        # # Если не нашли (баннер в iframe), проверяем все фреймы
        # if not closed:
        #     for frame in page.frames:
        #         try:
        #             btn = frame.locator(close_selector).last
        #             if btn.is_visible(timeout=1000):
        #                 btn.click(force=True)
        #                 time.sleep(0.5)
        #                 break
        #         except Exception:
        #             continue
        #
        # time.sleep(0.5)

        # 4. Прокручиваем страницу вниз
        page.evaluate("window.scrollBy(0, 190)")
        time.sleep(1)


        filename = SAVE_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
        page.screenshot(path=str(filename))
        print(f"Сохранено: {filename}")
        browser.close()

if __name__ == "__main__":
    while True:
        try:
            take_screenshot()
        except Exception as e:
            print(f"Ошибка: {e}")
        # Пауза 10 минут (600 секунд). Для 5 мин поставьте 300, для 15 мин — 900
        time.sleep(random.randint(420, 780))
