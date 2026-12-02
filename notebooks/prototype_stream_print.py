import argparse
import json
import re
import sys
import time

import requests
from requests_sse import EventSource, InvalidStatusCodeError, InvalidContentTypeError

# ── Настройки ──────────────────────────────────────────────────────────────
STREAM_URL = "https://stream.wikimedia.org/v2/stream/recentchange"
REQUEST_DELAY = 0.3
USER_AGENT = "MyWikiPlainTextBot/1.0 (https://example.org/contact)"
HEADERS = {"User-Agent": USER_AGENT}

# ── Регистр доступных языковых разделов ────────────────────────────────────
WIKIS: dict[str, dict[str, str]] = {
    "ruwiki": {"api_url": "https://ru.wikipedia.org/w/api.php", "label": "Русская Википедия"},
    "enwiki": {"api_url": "https://en.wikipedia.org/w/api.php", "label": "English Wikipedia"},
    "dewiki": {"api_url": "https://de.wikipedia.org/w/api.php", "label": "Deutsche Wikipedia"},
    "frwiki": {"api_url": "https://fr.wikipedia.org/w/api.php", "label": "Wikipédia en français"},
    "eswiki": {"api_url": "https://es.wikipedia.org/w/api.php", "label": "Wikipedia en español"},
    "itwiki": {"api_url": "https://it.wikipedia.org/w/api.php", "label": "Wikipedia in italiano"},
    "jawiki": {"api_url": "https://ja.wikipedia.org/w/api.php", "label": "ウィキペディア日本語版"},
    "zhwiki": {"api_url": "https://zh.wikipedia.org/w/api.php", "label": "中文维基百科"},
    "plwiki": {"api_url": "https://pl.wikipedia.org/w/api.php", "label": "Polska Wikipedia"},
    "ukwiki": {"api_url": "https://uk.wikipedia.org/w/api.php", "label": "Українська Вікіпедія"},
}


# ── Загрузка plain text статьи ─────────────────────────────────────────────
def fetch_article_text(api_url: str, title: str) -> str | None:
    """
    Возвращает чистый текст статьи (без разметки) через TextExtracts.
    explaintext=1 — отдаёт plain text вместо HTML/вики-разметки.
    exsectionformat=plain — заголовки секций без символов '=='.
    """
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "exlimit": 1,
        "exintro": 0,       # весь текст, а не только преамбула
        "redirects": 1,     # если страница переименована — идём по редиректу
        "titles": title,
        "format": "json",
        "formatversion": 2,
    }
    try:
        resp = requests.get(api_url, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        print(f"  [API ERROR] {api_url} title='{title}': {exc}")
        return None

    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None
    page = pages[0]
    if page.get("missing"):
        return None
    return page.get("extract")


def clean_text(text: str) -> str:
    """Лёгкая косметика: убираем висячие пробелы и лишние пустые строки."""
    lines = [line.rstrip() for line in text.splitlines()]
    result: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if not blank:
                result.append("")
            blank = True
        else:
            result.append(line)
            blank = False
    return "\n".join(result).strip()


# ── Выбор разделов ─────────────────────────────────────────────────────────
def interactive_select() -> list[str]:
    print("Доступные языковые разделы:")
    codes = list(WIKIS.keys())
    for i, code in enumerate(codes, 1):
        print(f"  {i:>2}. {code:<8} — {WIKIS[code]['label']}")
    print()
    raw = input(
        "Выберите разделы (номера/коды через запятую/пробел, "
        "или 'all' для всех): "
    ).strip().lower()

    if raw == "all":
        return codes
    if not raw:
        print("Ничего не выбрано, берём ruwiki по умолчанию.")
        return ["ruwiki"]

    tokens = raw.replace(",", " ").split()
    selected: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            idx = int(tok)
            if 1 <= idx <= len(codes):
                selected.append(codes[idx - 1])
            else:
                print(f"  [WARN] Номер {idx} вне диапазона — пропущен.")
        elif tok in WIKIS:
            selected.append(tok)
        else:
            print(f"  [WARN] Неизвестный код '{tok}' — пропущен.")

    if not selected:
        print("Ничего валидного не выбрано, берём ruwiki по умолчанию.")
        return ["ruwiki"]

    seen, unique = set(), []
    for c in selected:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def resolve_from_cli(args_wikis: list[str], use_all: bool) -> list[str]:
    if use_all:
        return list(WIKIS.keys())
    if not args_wikis:
        return interactive_select()
    selected = []
    for code in args_wikis:
        if code in WIKIS:
            selected.append(code)
        else:
            print(f"  [WARN] Неизвестный код '{code}' — пропущен.")
    return selected or interactive_select()


# ── Основная логика ────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Стрим правок Википедии с выводом чистого текста статьи."
    )
    parser.add_argument(
        "wikis", nargs="*",
        help=f"Коды разделов ({', '.join(WIKIS.keys())})",
    )
    parser.add_argument("--all", action="store_true", help="Все разделы из регистра")
    parser.add_argument(
        "--max-chars", type=int, default=5000,
        help="Обрезать вывод текста до N символов (0 — без ограничения). По умолчанию 5000.",
    )
    args = parser.parse_args()

    selected = resolve_from_cli(args.wikis, args.all)
    if not selected:
        print("Нечего слушать. Выход.")
        sys.exit(1)

    selected_set = set(selected)
    limit = args.max_chars

    print(f"Подключение к EventStreams: {STREAM_URL}")
    print(f"Разделы: {', '.join(selected)}")
    print(f"Лимит вывода: {'без ограничения' if limit == 0 else f'{limit} символов'}")
    print("Нажмите Ctrl+C для остановки.\n")

    try:
        with EventSource(STREAM_URL, headers=HEADERS, timeout=30) as stream:
            for event in stream:
                if event.type != "message" or event.data is None:
                    continue
                try:
                    change = json.loads(event.data)
                except (ValueError, TypeError):
                    continue

                wiki_code = change.get("wiki")
                if wiki_code not in selected_set:
                    continue
                if change.get("namespace") != 0:
                    continue
                if change.get("type") not in ("edit", "new"):
                    continue

                api_url = WIKIS[wiki_code]["api_url"]
                title = change.get("title", "?")
                user = change.get("user", "аноним")
                comment = change.get("comment", "")
                action = "СОЗДАНА" if change["type"] == "new" else "ОБНОВЛЕНА"
                new_rev = change.get("revision", {}).get("new")

                print(f"\n{'='*70}")
                print(f"[{action}] [{wiki_code}] «{title}»")
                print(f"  Пользователь: {user}")
                if comment:
                    print(f"  Комментарий: {comment}")
                if new_rev:
                    print(f"  Новая ревизия: {new_rev}")

                text = fetch_article_text(api_url, title)
                if text is None:
                    print("  Не удалось получить текст статьи.")
                    time.sleep(REQUEST_DELAY)
                    continue

                text = clean_text(text)
                if not text:
                    print("  (Статья пуста — возможно, только создана или весь текст скрыт)")
                    time.sleep(REQUEST_DELAY)
                    continue

                if limit > 0 and len(text) > limit:
                    suffix = f"\n… [обрезано, всего {len(text)} символов]"
                    print(f"--- Текст статьи (первые {limit} символов) ---")
                    print(text[:limit] + suffix)
                else:
                    print(f"--- Текст статьи (всего {len(text)} символов) ---")
                    print(text)
                print("--- Конец статьи ---")

                time.sleep(REQUEST_DELAY)

    except InvalidStatusCodeError as exc:
        print(f"Ошибка HTTP статуса при подключении к потоку: {exc}")
    except InvalidContentTypeError as exc:
        print(f"Сервер вернул неожиданный Content-Type: {exc}")
    except requests.RequestException as exc:
        print(f"Сетевая ошибка при работе с потоком: {exc}")
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")


if __name__ == "__main__":
    main()