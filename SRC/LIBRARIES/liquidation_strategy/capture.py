import subprocess
import random
import time
import re
from datetime import datetime, timezone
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

WARNING_SIGN = '⚠️  '
CHECK_MARK_SIGN = '✅ '
RESTART_BROWSER_SIGN = '♻️  '
RUNTIME_ERROR_SIGN = '🛑 '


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


def prepare_capture(url, name, page):
    timeout = 60000

    if page.url == "about:blank":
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
    except Exception as e:
        raise Exception(f"\n{WARNING_SIGN}Не удалось переключить на Coin: {e}")


def select_coinglass_lens_mode(page, mode):
    try:
        trigger = page.locator("div[data-role='select-trigger']").filter(has_text=re.compile(r"Heat|Bands|Walls")).first

        if trigger.is_visible(timeout=5000):
            if trigger.inner_text().strip() == mode:
                return

            trigger.click()
            sleep_random_uniform(1.3, 1.5)
            option = page.locator(f"div[data-scope='base-item-wrapper'][title='{mode}']").first
            option.wait_for(state="visible", timeout=5000)
            option.click()
    except Exception as e:
        raise Exception(f"\n{WARNING_SIGN}Не удалось переключить на {mode}: {e}")


def scroll_by(page, a, b):
    page.evaluate(f"window.scrollBy(0, {random.randint(a, b)})")


def get_img_bytes_and_timestamp(page, x_offset, height_deduction):
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')
    img_bytes = page.screenshot(clip={"x": x_offset, "y": 0, "width": WIDTH-x_offset*2, "height": HEIGHT-height_deduction})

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


def wait_for_coinalyze_oi_loaded(chart_frame):
    oi_legend = chart_frame.locator("[data-name='legend-source-item']:has-text('Aggregated Open Interest')").first
    oi_loader = oi_legend.locator("span[class*='loader-']").first
    oi_value = oi_legend.locator("div[title='Aggregated Open Interest']").first
    deadline_seconds = time.monotonic() + 60

    while time.monotonic() < deadline_seconds:
        try:
            loader_is_visible = oi_loader.is_visible()
            val_text = oi_value.inner_text(timeout=500).strip()
            has_digits = any(ch.isdigit() for ch in val_text)

            if not loader_is_visible and has_digits:
                return
        except Exception:
            pass

        time.sleep(0.5)

    raise TimeoutError("Aggregated Open Interest не прогрузился за отведённое время")


def capture_coinglass(page) -> tuple[bytes, str, bytes, str]:
    prepare_capture(COINGLASS_URL, COINGLASS, page)
    close_coinglass_popups(page)
    select_coinglass_coin_mode(page)
    sleep_random_uniform(0.8, 1.5)
    select_coinglass_lens_mode(page, 'Bands')
    sleep_random_uniform(2.0, 4.5)
    imitate_human_mouse_move(page)
    scroll_by(page, 165, 180)
    sleep_random_uniform(0.8, 1.4)
    bands_bytes, bands_timestamp = get_img_bytes_and_timestamp(page, 10, 140)
    select_coinglass_lens_mode(page, 'Walls')
    sleep_random_uniform(0.8, 1.4)
    walls_bytes, walls_timestamp = get_img_bytes_and_timestamp(page, 10, 140)

    return bands_bytes, bands_timestamp, walls_bytes, walls_timestamp


def capture_coinalyze(page) -> tuple[bytes, str]:
    prepare_capture(COINALYZE_URL, COINALYZE, page)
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
    process_coinalyze_item(chart_frame, "text='Aggregated CVD Spot'", 5000, 0.8, 1.2)
    process_coinalyze_item(chart_frame, "text='Aggregated Predicted Funding Rate'", 5000, 0.8, 1.2)

    close_dialog = chart_frame.locator("[data-name='close']").first

    if close_dialog.is_visible(timeout=2000):
        close_dialog.click()
    else:
        page.keyboard.press("Escape")

    wait_for_coinalyze_oi_loaded(chart_frame)

    sleep_random_uniform(1.5, 2.5)
    imitate_human_mouse_move(page)
    page.mouse.move(0, 0)
    sleep_random_uniform(0.3, 0.6)

    return get_img_bytes_and_timestamp(page, 220, 360)


def write_img_bytes(name, timestamp, triplet_id, img_bytes):
    path = SAVE_DIR / f"UTC_{timestamp}_{name.lower()}_{triplet_id}.png"
    path.write_bytes(img_bytes)

    return path


def capture_triplet_cycle(page_coinglass, page_coinalyze):
    triplet_id = random.randint(1000, 9999)
    coinglass_bands_bytes, coinglass_bands_timestamp, coinglass_walls_bytes, coinglass_walls_timestamp = capture_coinglass(page_coinglass)
    coinalyze_bytes, coinalyze_timestamp = capture_coinalyze(page_coinalyze)
    coinglass_bands_path = write_img_bytes(f'{COINGLASS}_bands', coinglass_bands_timestamp, triplet_id, coinglass_bands_bytes)
    coinglass_walls_path = write_img_bytes(f'{COINGLASS}_walls', coinglass_walls_timestamp, triplet_id, coinglass_walls_bytes)
    coinalyze_path = write_img_bytes(COINALYZE, coinalyze_timestamp, triplet_id, coinalyze_bytes)

    print(f"{CHECK_MARK_SIGN}Триплет сохранён (ID {triplet_id}): 1. {coinglass_bands_path.name} 2. {coinglass_walls_path.name} 3. {coinalyze_path.name}")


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
                    timezone_id="UTC"
                )

                page_coinglass = context.pages[0] if context.pages else context.new_page()
                page_coinalyze = context.pages[1] if len(context.pages) > 1 else context.new_page()

                for extra_page in context.pages[2:]:
                    extra_page.close()

                # Сворачиваем окно в Dock через DevTools Protocol
                cdp = context.new_cdp_session(page_coinglass)
                window_id = cdp.send("Browser.getWindowForTarget")["windowId"]
                cdp.send("Browser.setWindowBounds", {"windowId": window_id, "bounds": {"windowState": "minimized"}})

                for step in range(RESTART_BROWSER_EVERY):
                    try:
                        capture_triplet_cycle(page_coinglass, page_coinalyze)
                    except RuntimeError as e:
                        if CAPTCHA_DETECTED in str(e):
                            raise  # Пробрасываем наверх для полной остановки
                    except Exception as e:
                        print(f"\n{WARNING_SIGN}Цикл пропущен: {e}")

                    wait_seconds = random.randint(WAIT_SECONDS_A, WAIT_SECONDS_B)
                    print(f"Следующий триплет через {wait_seconds // 60} мин {wait_seconds % 60} сек...")
                    time.sleep(wait_seconds)

                print(f"\n{RESTART_BROWSER_SIGN}Плановый перезапуск браузера для очистки памяти...\n")

            except RuntimeError as e:
                if CAPTCHA_DETECTED in str(e):
                    print(f"\n{RUNTIME_ERROR_SIGN}Работа остановлена из-за капчи. Пройдите проверку.")

                    break
            finally:
                if context:
                    try:
                        context.close()
                    except Exception:
                        pass


if __name__ == "__main__":
    run()
