import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


class ReportWriter:
    def __init__(self, paths):
        self.paths = paths
        self.figures = paths.root.parent / "figures"
        self.figures.mkdir(parents=True, exist_ok=True)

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

**Регрессия:** цель `log1p(часы до следующей правки страницы)`, {quality['regression']['rows']} строк
по {quality['regression']['pages']} страницам; восемь моделей сравниваются через GridSearchCV и
предсказание baseline; лучшая модель — {quality['regression']['best_model']}.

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
        figure.savefig(self.figures / "zipf.png", dpi=125)
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        hourly.plot(kind="bar", ax=axes[0], title="Правки по часам UTC")
        axes[0].set(xlabel="Час", ylabel="Правок")
        labels.plot(kind="bar", ax=axes[1], title="Метка отмены правки")
        axes[1].set(xlabel="Метка", ylabel="Правок")
        figure.tight_layout()
        figure.savefig(self.figures / "activity.png", dpi=125)
        plt.close(figure)

    def regression_plots(self, result: dict) -> None:
        table = result["table"]
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        axes[0].bar(table["model_name"], table["test_RMSE"], color="steelblue")
        axes[0].set(title="RMSE на test: меньше — лучше", ylabel="RMSE, log1p(часы)")
        axes[1].bar(table["model_name"], table["test_R2"], color="seagreen")
        axes[1].set(title="R2 на test: больше — лучше", ylabel="R2")
        for axis in axes:
            axis.tick_params(axis="x", rotation=45, labelsize=8)
            axis.grid(axis="y", alpha=.25)
        figure.tight_layout()
        figure.savefig(self.figures / "regression_models.png", dpi=125)
        plt.close(figure)

        predictions = result["predictions"]
        figure, axis = plt.subplots(figsize=(6, 6))
        axis.scatter(predictions["y_true"], predictions["y_pred"], alpha=.25, s=8)
        low = min(predictions["y_true"].min(), predictions["y_pred"].min())
        high = max(predictions["y_true"].max(), predictions["y_pred"].max())
        axis.plot([low, high], [low, high], color="black", linewidth=1)
        axis.set(xlabel="Факт: log1p(часы до следующей правки)",
                 ylabel="Прогноз модели", title=f"Факт против прогноза: {result['best_name']}")
        axis.grid(alpha=.25)
        figure.tight_layout()
        figure.savefig(self.figures / "regression_fact_vs_pred.png", dpi=125)
        plt.close(figure)

        importance = result["importance"].head(12).sort_values("importance")
        if not importance.empty:
            figure, axis = plt.subplots(figsize=(8, 4.5))
            axis.barh(importance["feature"], importance["importance"], color="indianred")
            axis.set(xlabel="Важность", title=f"Важность признаков: {result['best_name']}")
            axis.grid(axis="x", alpha=.25)
            figure.tight_layout()
            figure.savefig(self.figures / "regression_importance.png", dpi=125)
            plt.close(figure)
