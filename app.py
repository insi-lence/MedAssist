import os
import pandas as pd
import altair as alt
import requests
import streamlit as st

from settings import EXAMPLE, FEATURES

API = os.environ.get("MEDASSIST_API", "http://127.0.0.1:8765")
st.set_page_config(page_title="MedAssist · Учебный стенд", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{max-width:1110px;padding-top:2.1rem;padding-bottom:2rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"]{display:none}
h1,h2,h3 {letter-spacing:-.035em}
</style>""", unsafe_allow_html=True)


def api(method, path, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=15, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        st.error("Сервис модели недоступен. Проверьте запуск API и повторите запрос.")
        return None


def clear_result():
    st.session_state.pop("ranked", None)
    st.session_state.pop("detail", None)


def fill_example():
    clear_result()
    st.session_state.temp = EXAMPLE[0]
    st.session_state.signs = [f for f, present in zip(FEATURES[1:], EXAMPLE[1:]) if present]
    st.session_state.confirm_absent = False


st.title("MedAssist")
st.caption("Учебный стенд поддержки врачебных решений · Данные UCI Acute Inflammations")
view = st.segmented_control("Раздел", ["Учебный случай", "Статистика и качество"],
                            default="Учебный случай", selection_mode="single", label_visibility="collapsed",
                            on_change=clear_result)
if view == "Статистика и качество":
    st.header("Статистика и качество")
    aggregates, report = api("GET", "/stats"), api("GET", "/evaluation")
    if aggregates is not None and report is not None:
        first, second, third = st.columns(3)
        first.metric("Успешные расчёты", aggregates["requests"])
        second.metric("Среднее время модели", f"{aggregates['mean_ms']:.0f} мс")
        third.metric("Случаев в тесте", report["test"])
        st.subheader("Сравнение на отложенной выборке")
        lines = []
        for key, name in [("model", "Random Forest"), ("baseline", "Частая метка")]:
            result = report[key]
            lines.append({"Метод": name, "Accuracy¹": round(result["exact"], 3),
                          "Macro-F1": round(result["macro_f1"], 3), "ROC-AUC": round(result["auc"], 3)})
        st.table(pd.DataFrame(lines).set_index("Метод"))
        st.caption("¹ Доля случаев, где обе метки предсказаны верно. Macro-F1 и ROC-AUC усреднены по двум меткам.")
        st.write(f"Проверка на новых сочетаниях симптомов: macro-F1 {report['grouped']['macro_f1']:.3f}. "
                 f"По очереди исключалась каждая из {report['groups']} групп с одинаковыми бинарными признаками.")
        st.caption("Модель проверена на экспертных учебных примерах. Клиническая валидация не проводилась.")
    st.stop()

left, right = st.columns([0.9, 1.15], gap="large")
with left:
    st.subheader("Признаки случая")
    st.button("Заполнить пример", on_click=fill_example)
    temp = st.number_input("Температура, °C", min_value=35., max_value=42., value=None, step=.1,
                           format="%.1f", placeholder="От 35,0 до 42,0", key="temp", on_change=clear_result)
    selected = st.multiselect("Отмеченные симптомы", FEATURES[1:], key="signs",
                              placeholder="Выберите из списка", on_change=clear_result)
    st.caption("Все неотмеченные симптомы будут учтены как отсутствующие.")
    absent = False
    if not selected:
        absent = st.checkbox("Все пять симптомов отсутствуют", key="confirm_absent", on_change=clear_result)
    if st.button("Рассчитать оценки", type="primary", use_container_width=True):
        clear_result()
        if temp is None or (not selected and not absent):
            st.warning("Введите температуру и отметьте симптомы либо подтвердите их отсутствие.")
        else:
            data = api("POST", "/predict", json={"temperature": temp, "symptoms": [f in selected for f in FEATURES[1:]]})
            if data is not None:
                st.session_state.ranked = data["results"]
with right:
    st.subheader("Оценки модели")
    if "ranked" not in st.session_state:
        st.info("Заполните учебный случай и нажмите «Рассчитать оценки».")
    else:
        ranked = st.session_state.ranked
        for row in ranked:
            st.markdown(f"**{row['label']}** · {row['score']*100:.1f} %")
            st.progress(max(0., min(1., row["score"])))
        st.caption("Две метки могут встречаться вместе. Каждая шкала показывает оценку отдельной метки.")
        st.markdown("#### Вклад признаков")
        name = st.selectbox("Показать вклады для", [r["label"] for r in ranked], key="detail")
        row = next(r for r in ranked if r["label"] == name)
        table = pd.DataFrame(sorted(row["contributions"].items(), key=lambda v: -abs(v[1])),
                             columns=["Признак", "Вклад"])
        table["Вклад"] *= 100
        chart = alt.Chart(table).mark_bar(cornerRadius=2, height=11).encode(
            x=alt.X("Вклад:Q", title="Изменение оценки, п. п."),
            y=alt.Y("Признак:N", sort=table["Признак"].tolist(), title=None,
                    axis=alt.Axis(labelLimit=250, labelOverlap=False, labelFontSize=11)),
            color=alt.condition(alt.datum["Вклад"] >= 0, alt.value("#087d77"), alt.value("#a85732")),
            tooltip=["Признак", alt.Tooltip("Вклад:Q", format="+.2f")])
        st.altair_chart(chart.properties(height=205), use_container_width=True)
        st.caption(f"Базовая оценка {row['base']*100:.1f} %. Прибавление вкладов SHAP даёт оценку выбранной метки.")
st.divider()
st.caption("Только для учебных случаев. Проценты отражают выход модели на экспертном наборе и не измеряют клинический риск.")
