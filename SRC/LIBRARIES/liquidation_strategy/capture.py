import subprocess
import random
import time
from datetime import datetime
from pathlib import Path
from playwright.sync_api import sync_playwright

ASSET = 'BTC'
WIDTH = 1920
HEIGHT = 1080
WAIT_SECONDS_A = 180
WAIT_SECONDS_B = 420

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "images" / ASSET
PROFILE_DIR = BASE_DIR / "browser_profile"
CAPTCHA_DETECTED = "CAPTCHA_DETECTED"
URL = f"https://coinglass.com/LiquidationHeatMap/{ASSET}"

TIMEOUT = 60000
RESTART_BROWSER_EVERY = 30

SAVE_DIR.mkdir(parents=True, exist_ok=True)
PROFILE_DIR.mkdir(parents=True, exist_ok=True)


def sleep_random_uniform(a, b):
    time.sleep(random.uniform(a, b))


def get_class_attr(tab):
    return tab.get_attribute("class") or ""


def imitate_human_mouse_move(page):
    for _ in range(random.randint(1, 2)):
        x = random.randint(WIDTH - 18, WIDTH - 2)
        y = random.randint(150, 900)
        page.mouse.move(x, y, steps=random.randint(8, 15))
        sleep_random_uniform(0.2, 0.5)

    page.mouse.move(WIDTH - 1, HEIGHT - 1)


def close_popups(page):
    try:
        cookie_btn = page.locator("button:has-text('Accept'), button:has-text('Принять'), button:has-text('Согласен'), button:has-text('Consent')").first

        if cookie_btn.is_visible(timeout=1500):
            cookie_btn.click()
            sleep_random_uniform(0.7, 1.3)
    except Exception:
        pass

    try:
        close_btn = page.locator("svg:has(path[d^='M13.41 12L18.7 6.71001'])").last

        if close_btn.is_visible(timeout=1200):
            close_btn.click(force=True)
            sleep_random_uniform(0.4, 0.8)
    except Exception:
        pass


def select_coin_mode(page):
    """Переключает режим отображения на 'Coin' / 'Монета'."""
    try:
        coin_tab = page.locator("li[data-index='tab-coin']").first
        coin_tab.wait_for(state="visible", timeout=5000)
        class_attr = get_class_attr(coin_tab)

        if "ui_on__" not in class_attr:
            coin_tab.click()
            sleep_random_uniform(1.5, 2.5)
    except Exception as e:
        print(f"⚠️ Не удалось переключить на Coin: {e}")


def select_line_mode(page):
    try:
        display_btn = page.locator("div[data-scope='main-content']:has(svg path[d^='M2.5 4.5h6'])").first
        display_btn.wait_for(state="visible", timeout=5000)
        display_btn.click()
        sleep_random_uniform(0.6, 1.2)
        line_tab = page.locator("li[data-index='tab-line']").first
        line_tab.wait_for(state="visible", timeout=3000)
        class_attr = get_class_attr(line_tab)

        if "ui_on__" not in class_attr:
            line_tab.click()
            sleep_random_uniform(1.0, 1.8)

        if line_tab.is_visible():
            display_btn.click()
            sleep_random_uniform(0.5, 1.0)
    except Exception as e:
        print(f"⚠️ Не удалось переключить на Line: {e}")


def check_captcha(page):
    page_content = page.content().lower()
    is_captcha = any(word in page_content for word in [
        "verify you are human",
        "just a moment...",
        "cf-turnstile",
        "подтвердите, что вы человек"
    ])

    if is_captcha:
        subprocess.run([
            "osascript",
            "-e",
            'display notification "Скрипт остановлен: пройдите капчу вручную" with title "CoinGlass: Капча!" sound name "Glass"'
        ])

        raise RuntimeError(CAPTCHA_DETECTED)


def is_page_broken(page) -> bool:
    title = page.title().lower()
    visible_text = page.locator("body").inner_text().lower()

    # Проверяем только в title! Если где-то на странице в данных появится 404, то скриншот исключён не будет.
    if "404" in title:
        return True

    error_markers = [
        "page not found",
        "not found",
        "page cannot be found",
        "страница не найдена",
        "application error"
    ]

    return any(marker in title or marker in visible_text for marker in error_markers)


def capture_cycle(page, is_first_load: bool):
    if is_first_load:
        page.goto(URL, wait_until="domcontentloaded", timeout=TIMEOUT)
    else:
        # Возвращаем скролл наверх перед обновлением, как это делает пользователь
        page.evaluate("window.scrollTo(0, 0)")
        sleep_random_uniform(0.4, 0.9)
        page.reload(wait_until="domcontentloaded", timeout=TIMEOUT)

    sleep_random_uniform(4.5, 6.0)
    imitate_human_mouse_move(page)
    close_popups(page)
    select_coin_mode(page)
    select_line_mode(page)
    sleep_random_uniform(5.5, 7.5)
    imitate_human_mouse_move(page)
    check_captcha(page)

    if is_page_broken(page):
        print("⚠️ Обнаружена страница Not Found — переоткрываем URL и пропускаем битый снимок...")
        page.goto(URL, wait_until="domcontentloaded", timeout=TIMEOUT)

        return

    page.evaluate(f"window.scrollBy(0, {random.randint(160, 180)})")
    sleep_random_uniform(0.8, 1.4)

    filename = SAVE_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
    page.screenshot(path=str(filename))
    print(f"Сохранено: {filename}")


def run():
    with sync_playwright() as p:
        while True:
            context = None

            try:
                # Запускаем реальный Chrome один раз на серию циклов
                context = p.chromium.launch_persistent_context(
                    user_data_dir=str(PROFILE_DIR),
                    channel="chrome",  # Используем установленный на Mac Google Chrome
                    headless=True,     # Set False if a CAPTCHA appears. After completing set True
                    ignore_default_args=["--enable-automation"],
                    args=["--disable-blink-features=AutomationControlled"],
                    viewport={"width": WIDTH, "height": HEIGHT},
                    device_scale_factor=2,
                    color_scheme="dark",
                )
                page = context.pages[0] if context.pages else context.new_page()

                for step in range(RESTART_BROWSER_EVERY):
                    try:
                        capture_cycle(page, is_first_load=(step == 0))
                    except RuntimeError as e:
                        if CAPTCHA_DETECTED in str(e):
                            raise  # Пробрасываем наверх для полной остановки
                    except Exception as e:
                        print(f"⚠️ Временная ошибка при обновлении страницы: {e}")

                        try:
                            page.goto(URL, wait_until="domcontentloaded", timeout=TIMEOUT)
                        except Exception:
                            pass

                    wait_seconds = random.randint(WAIT_SECONDS_A, WAIT_SECONDS_B)
                    print(f"Следующий скриншот через {wait_seconds // 60} мин {wait_seconds % 60} сек...")
                    time.sleep(wait_seconds)

                print("♻️ Плановый перезапуск браузера для очистки памяти...")

            except RuntimeError as e:
                if CAPTCHA_DETECTED in str(e):
                    print("🛑 Работа остановлена из-за капчи. Переключите headless=False и пройдите проверку.")

                    break
            finally:
                if context:
                    try:
                        context.close()
                    except Exception:
                        pass


if __name__ == "__main__":
    run()
