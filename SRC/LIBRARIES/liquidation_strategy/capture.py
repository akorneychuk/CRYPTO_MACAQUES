import subprocess
import random
import time
from datetime import datetime
from pathlib import Path
from playwright.sync_api import sync_playwright

ASSET_SYMBOL = 'BTC'
ASSET_NAME = 'bitcoin'
WIDTH = 1920
HEIGHT = 1080
RESTART_BROWSER_EVERY = 30
WAIT_SECONDS_A = 180
WAIT_SECONDS_B = 420

COINGLASS = "COINGLASS"
COINALYZE = "COINALYZE"
COINGLASS_URL = f"https://coinglass.com/LiquidationHeatMap/{ASSET_SYMBOL}"
COINALYZE_URL = f"https://coinalyze.net/{ASSET_NAME}/open-interest/"
CAPTCHA_DETECTED = "CAPTCHA_DETECTED"
NOT_FOUND = "NOT_FOUND"

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "images" / ASSET_SYMBOL
PROFILE_DIR = BASE_DIR / "browser_profile"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
PROFILE_DIR.mkdir(parents=True, exist_ok=True)


def sleep_random_uniform(a, b):
    time.sleep(random.uniform(a, b))


def check_captcha(page, name):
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
            f'display notification "Скрипт остановлен: пройдите капчу вручную" with title "{name.lower()}: Капча!" sound name "Glass"'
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


def imitate_human_mouse_move(page):
    for _ in range(random.randint(1, 2)):
        x = random.randint(WIDTH - 18, WIDTH - 2)
        y = random.randint(150, 900)
        page.mouse.move(x, y, steps=random.randint(8, 15))
        sleep_random_uniform(0.2, 0.5)

    page.mouse.move(WIDTH - 1, HEIGHT - 1)


def get_class_attr(tab):
    return tab.get_attribute("class") or ""


def prepare_capture(url, name, page, is_first_load):
    timeout = 60000

    if is_first_load or page.url == "about:blank":
        page.goto(url, wait_until="domcontentloaded", timeout=timeout)
    else:
        # Возвращаем скролл наверх перед обновлением, как это делает пользователь
        page.evaluate("window.scrollTo(0, 0)")
        sleep_random_uniform(0.4, 0.9)
        page.reload(wait_until="domcontentloaded", timeout=timeout)

    sleep_random_uniform(4.5, 6.0)
    check_captcha(page, name)

    if is_page_broken(page):
        raise ValueError(f"{name} вернул {NOT_FOUND}")

    imitate_human_mouse_move(page)


def close_coinglass_popups(page):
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


def select_coinglass_coin_mode(page):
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


def scroll_by(page, a, b):
    page.evaluate(f"window.scrollBy(0, {random.randint(a, b)})")


def get_img_bytes_and_timestamp(page):
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    img_bytes = page.screenshot()

    return img_bytes, timestamp


def close_coinalyze_cookie_banner(page):
    try:
        cookie_ok = page.locator("button:text-is('OK'), a:text-is('OK'), div:text-is('OK')").last

        if cookie_ok.is_visible(timeout=2500):
            cookie_ok.click(force=True)
            sleep_random_uniform(0.5, 1.0)
    except Exception:
        pass


def process_coinalyze_item(chart_frame, selector, timeout, a, b):
    locator = chart_frame.locator(selector).first
    locator.wait_for(state="visible", timeout=timeout)
    locator.click()
    sleep_random_uniform(a, b)


def capture_coinglass(page, is_first_load: bool) -> tuple[bytes, str]:
    prepare_capture(COINGLASS_URL, COINGLASS, page, is_first_load)
    close_coinglass_popups(page)
    select_coinglass_coin_mode(page)
    sleep_random_uniform(2.0, 4.5)
    imitate_human_mouse_move(page)
    scroll_by(page, 165, 180)
    sleep_random_uniform(0.8, 1.4)

    return get_img_bytes_and_timestamp(page)


def capture_coinalyze(page, is_first_load: bool) -> tuple[bytes, str]:
    prepare_capture(COINALYZE_URL, COINALYZE, page, is_first_load)
    close_coinalyze_cookie_banner(page)
    scroll_by(page, 485, 500)
    sleep_random_uniform(0.8, 1.2)
    close_coinalyze_cookie_banner(page)

    chart = "#futures-data-tv-chart iframe"
    page.locator(chart).first.wait_for(state="attached", timeout=20000)
    chart_frame = page.frame_locator(chart).first

    process_coinalyze_item(chart_frame, "#header-toolbar-intervals button", 25000, 0.6, 1.1)
    process_coinalyze_item(chart_frame, "text='5 minutes'", 5000, 1.0, 1.6)
    process_coinalyze_item(chart_frame, "#header-toolbar-indicators button", 5000, 0.9, 1.4)
    process_coinalyze_item(chart_frame, "text='Aggregated CVD Futures'", 5000, 0.8, 1.2)

    close_dialog = chart_frame.locator("[data-name='close']").first

    if close_dialog.is_visible(timeout=2000):
        close_dialog.click()
    else:
        page.keyboard.press("Escape")

    sleep_random_uniform(1.5, 2.5)
    imitate_human_mouse_move(page)
    page.mouse.move(0, 0)
    sleep_random_uniform(0.3, 0.6)

    return get_img_bytes_and_timestamp(page)


def write_bytes(name, timestamp, pair_id, bytes):
    path = SAVE_DIR / f"{timestamp}_{name.lower()}_{pair_id}.png"
    path.write_bytes(bytes)

    return path


def capture_pair_cycle(page_coinglass, page_coinalyze, is_first_load: bool):
    pair_id = random.randint(1000, 9999)
    coinglass_bytes, coinglass_timestamp = capture_coinglass(page_coinglass, is_first_load)
    coinalyze_bytes, coinalyze_timestamp = capture_coinalyze(page_coinalyze, is_first_load)
    coinglass_path = write_bytes(COINGLASS, coinglass_timestamp, pair_id, coinglass_bytes)
    coinalyze_path = write_bytes(COINALYZE, coinalyze_timestamp, pair_id, coinalyze_bytes)

    print(f"✅ Пара сохранена (ID {pair_id}): 1. {coinglass_path.name} 2. {coinalyze_path.name}")


def run():
    with sync_playwright() as p:
        while True:
            context = None

            try:
                # Запускаем реальный Chrome один раз на серию циклов
                context = p.chromium.launch_persistent_context(
                    user_data_dir=str(PROFILE_DIR),
                    channel="chrome",  # Используем установленный на Mac Google Chrome
                    headless=False,
                    ignore_default_args=["--enable-automation"],
                    args=["--disable-blink-features=AutomationControlled"],
                    viewport={"width": WIDTH, "height": HEIGHT},
                    device_scale_factor=2,
                    color_scheme="dark",
                )

                page_coinglass = context.pages[0] if context.pages else context.new_page()
                page_coinalyze = context.pages[1] if len(context.pages) > 1 else context.new_page()

                # Сворачиваем окно в Dock через DevTools Protocol
                cdp = context.new_cdp_session(page_coinglass)
                window_id = cdp.send("Browser.getWindowForTarget")["windowId"]
                cdp.send("Browser.setWindowBounds", {"windowId": window_id, "bounds": {"windowState": "minimized"}})

                for step in range(RESTART_BROWSER_EVERY):
                    try:
                        capture_pair_cycle(page_coinglass, page_coinalyze, is_first_load=(step == 0))
                    except RuntimeError as e:
                        if CAPTCHA_DETECTED in str(e):
                            raise  # Пробрасываем наверх для полной остановки
                    except Exception as e:
                        print(f"⚠️ Цикл пропущен: {e}")

                    wait_seconds = random.randint(WAIT_SECONDS_A, WAIT_SECONDS_B)
                    print(f"Следующая пара через {wait_seconds // 60} мин {wait_seconds % 60} сек...")
                    time.sleep(wait_seconds)

                print("♻️ Плановый перезапуск браузера для очистки памяти...")

            except RuntimeError as e:
                if CAPTCHA_DETECTED in str(e):
                    print("🛑 Работа остановлена из-за капчи. Пройдите проверку.")

                    break
            finally:
                if context:
                    try:
                        context.close()
                    except Exception:
                        pass


if __name__ == "__main__":
    run()
