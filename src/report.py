import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


class ReportWriter:
    def __init__(self, paths):
        self.paths = paths

    def json(self, name: str, payload: dict) -> None:
        (self.paths.reports / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8")

    def data_card(self, quality: dict, params: dict) -> None:
        card = f"""# Data Card · правки Википедии и статистика слов

**Происхождение:** поток Wikimedia EventStreams (`recentchange`), основное пространство имён,
типы edit/new, разделы {', '.join(params['wikis'])}. Текст — TextExtracts, HTML — `action=parse`,
история — `prop=revisions` (не более {params['revisions']} правок на статью).

**Метод 5V:** volume — {quality['raw']['articles']} статей и {quality['raw']['revisions']} правок;
velocity — правки собираются в реальном времени из потока; variety — JSONL потока, CSV метаданных,
HTML-разметка, JSON API; veracity — отклонено {quality['rejected']['articles']} статей и
{quality['rejected']['revisions']} правок с указанной причиной; value — частотная картина языка
разделов и предсказуемость отмены правки.

**Связанные источники:** `page_id` связывает статью, HTML и историю правок; `revid`/`parentid`
задают порядок версий.

**Объём:** RAW статей {quality['raw']['articles']}, CLEAN {quality['clean']['articles']};
правок RAW {quality['raw']['revisions']}, CLEAN {quality['clean']['revisions']}.

**Цель y:** отмена правки следующей правкой страницы (тег отката или комментарий отката),
0 — не отменена, NA — последняя правка в окне наблюдения.

**X на момент правки:** {', '.join(quality['features'])}. Запрещены `next_tags`, `next_comment`,
`label`, `size` конца наблюдения.

**Разбиение:** по страницам в хронологическом порядке первого изменения,
Train/Valid/Test = {quality['splits']['train']}/{quality['splits']['valid']}/{quality['splits']['test']}.

**Ограничения:** окно наблюдения — последние {params['revisions']} правок на статью; отмена
определяется по следующей правке приближённо; выборка ограничена моментом сбора; качество модели
на других периодах и разделах не измерялось.
"""
        (self.paths.reports / "data_card.md").write_text(card, encoding="utf-8")

    def plots(self, zipf: dict, hourly: pd.Series, labels: pd.Series) -> None:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for wiki, frame in zipf.items():
            axis.plot(frame["rank"], frame["count"], label=wiki)
        axis.set(xscale="log", yscale="log", xlabel="Ранг слова", ylabel="Частота",
                 title="Закон Ципфа в собранном корпусе")
        axis.grid(alpha=.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.paths.reports / "zipf.png", dpi=125)
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        hourly.plot(kind="bar", ax=axes[0], title="Правки по часам UTC")
        axes[0].set(xlabel="Час", ylabel="Правок")
        labels.plot(kind="bar", ax=axes[1], title="Метка отмены правки")
        axes[1].set(xlabel="Метка", ylabel="Правок")
        figure.tight_layout()
        figure.savefig(self.paths.reports / "activity.png", dpi=125)
        plt.close(figure)
