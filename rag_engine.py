import os
import re
import time
import shutil
from typing import List, Dict, Tuple, Optional, Any

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

os.environ['LANGCHAIN_VERBOSE'] = 'false'
os.environ['LANGCHAIN_DEBUG'] = 'false'

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun


def setup_llm_client() -> Tuple[OpenAIEmbeddings, ChatOpenAI]:
    proxy_api_key = os.getenv("PROXY_API_KEY")
    if not proxy_api_key:
        raise ValueError("API ключ не найден! Добавьте 'PROXY_API_KEY' в переменные окружения.")

    PROXY_API_BASE = "https://api.proxyapi.ru/openai/v1"

    embedding_model = OpenAIEmbeddings(
        openai_api_key=proxy_api_key,
        openai_api_base=PROXY_API_BASE,
        model="text-embedding-3-small"
    )

    llm = ChatOpenAI(
        openai_api_key=proxy_api_key,
        openai_api_base=PROXY_API_BASE,
        model="gpt-4o-mini",
        temperature=0.1,
        max_tokens=2500,
        request_timeout=60
    )

    return embedding_model, llm


def load_and_parse_excel(file_path: str = "./РЕКИ_База.xlsx") -> Tuple[pd.DataFrame, Dict[str, float]]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    df_raw = pd.read_excel(file_path, sheet_name=0, header=None)
    pdk_mask = df_raw.iloc[:, 0].astype(str).str.contains(r'ПДК', case=False, na=False)
    pdk_candidates = df_raw[pdk_mask].index.tolist()

    if not pdk_candidates:
        raise ValueError("Не найдена строка с 'ПДК'.")

    pdk_row = pdk_candidates[0]
    header_row = pdk_row - 1

    def normalize_name(name):
        if pd.isna(name): return ""
        name = str(name).strip().replace('\n', ' ').replace('\r', '')
        return re.sub(r'\s+', ' ', name).strip()

    raw_param_names = df_raw.iloc[header_row, 2:].tolist()
    param_names = [normalize_name(n) for n in raw_param_names]

    pdk_dict = {}
    for name, val in zip(param_names, df_raw.iloc[pdk_row, 2:].values):
        if not name or pd.isna(val) or str(val).strip() in ['-', 'н/д', '', 'ПДК, мг/л']:
            continue
        try:
            pdk_dict[name] = float(str(val).replace(',', '.').strip())
        except (ValueError, TypeError):
            continue

    df_data = df_raw.iloc[pdk_row + 1:].copy()
    df_data.columns = ['Водный_объект', 'Год'] + param_names

    df_data = df_data[~df_data['Водный_объект'].astype(str).str.contains(
        'Водный объект|ПДК|---|№|Год|Раствор', na=False, case=False
    )]
    df_data = df_data[df_data['Водный_объект'].notna() & (df_data['Водный_объект'].astype(str).str.strip() != '')]

    numeric_cols = ['Год', 'АП'] + [col for col in param_names if col in df_data.columns]
    for col in numeric_cols:
        if col in df_data.columns:
            df_data[col] = df_data[col].astype(str).str.replace(',', '.', regex=False).pipe(pd.to_numeric, errors='coerce')

    return df_data.reset_index(drop=True), pdk_dict


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    anomaly_mask = (
        df['Водный_объект'].str.contains('Яя', na=False, case=False) &
        (df['Год'] == 2024) &
        (df['Азот аммонийный'] > 10)
    )
    if anomaly_mask.any():
        df.loc[anomaly_mask, 'Азот аммонийный'] = 0.134

    normalize_patterns = {
        r'р\.\s*(\w+)\s*\.$': r'р. \1',
        r'Тяжин\s*\.$': 'Тяжин',
        r'Томь\s*\.$': 'Томь',
        r'Аба\s*\.$': 'Аба',
        r'Кондома\s*\.$': 'Кондома',
    }
    for pattern, replacement in normalize_patterns.items():
        df['Водный_объект'] = df['Водный_объект'].str.replace(pattern, replacement, regex=True)
    return df


def classify_by_AP(ap_value: float) -> str:
    if pd.isna(ap_value): return "Нет данных"
    elif ap_value < 1: return "Чистая"
    elif ap_value < 2.5: return "Умеренно загрязненная"
    elif ap_value < 4: return "Загрязненная"
    elif ap_value < 6: return "Грязная"
    elif ap_value < 10: return "Очень грязная"
    else: return "Чрезвычайно грязная"


def get_pdk_exceedances(row: pd.Series, pdk_dict: Dict[str, float]) -> List[str]:
    excesses = []
    for param, pdk in pdk_dict.items():
        if param not in row or pd.isna(row[param]):
            continue
        value = row[param]
        is_oxygen = 'кислород' in param.lower()
        
        if is_oxygen:
            # Если кислород в норме (>= 6.0), мы его ИГНОРИРУЕМ и не добавляем в список превышений
            if value >= pdk:
                continue 
            else:
                ratio = pdk / value
                excesses.append(f"{param}: {value} мг/л (нарушение, норма ≥{pdk})")
        else:
            if value > pdk:
                ratio = value / pdk
                excesses.append(f"{param}: {value:.3f} мг/л (ПДК={pdk}) ×{ratio:.1f}")
    return excesses


def generate_documents(df: pd.DataFrame, pdk_dict: Dict[str, float]) -> List[Document]:
    documents = []
    years_by_object = df.groupby('Водный_объект')['Год'].apply(list).to_dict()
    years_by_object = {k: sorted(list(set(v))) for k, v in years_by_object.items()}

    river_pattern = r'р\.\s*([А-Яа-яЁё\-]+)'
    years_by_river = {}
    for wb in df['Водный_объект'].unique():
        match = re.search(river_pattern, wb)
        if match:
            river_name = match.group(1).strip().lower()
            years = df[df['Водный_объект'].str.contains(river_name, case=False, na=False)]['Год'].tolist()
            years_by_river[river_name] = sorted(list(set(years)))

    for _, row in df.iterrows():
        water_body = str(row['Водный_объект']).strip()
        year = int(row['Год'])
        match = re.search(river_pattern, water_body)
        river_simple = match.group(1).strip().lower() if match else ""

        wb_lower = water_body.lower()
        if 'ниже' in wb_lower:
            section_type, location_type = "створ ниже населённого пункта", "ниже"
        elif 'выше' in wb_lower:
            section_type, location_type = "створ выше населённого пункта", "выше"
        elif 'в черте' in wb_lower or 'окраина' in wb_lower or 'водпост' in wb_lower:
            section_type, location_type = "створ в черте населённого пункта", "в черте"
        else:
            section_type, location_type = "контрольный створ", "другое"

        ap_value = row.get('АП')
        category_ap = classify_by_AP(ap_value)
        excesses = get_pdk_exceedances(row, pdk_dict)
        count_exc = len(excesses)

        lines = [
            "Мониторинг качества воды в Кемеровской области",
            f"Водный объект: {water_body}",
            f"Тип створа: {section_type}",
            f"Год замера: {year}", "",
            "=== КАЧЕСТВО ВОДЫ (по показателю АП) ===",
            f"Значение АП: {round(ap_value, 2) if pd.notna(ap_value) else 'н/д'}",
            f"Категория: {category_ap}", "",
            "=== ПРЕВЫШЕНИЯ ПДК (по параметрам) ===",
            f"Количество превышений: {count_exc}", ""
        ]

        # Добавляем в контекст ТОЛЬКО реальные превышения.
        # Нормальный кислород сюда не попадет никогда.
        if excesses:
            lines.append("Зафиксированные превышения:")
            lines.extend([f"   • {e}" for e in excesses])
        else:
            lines.append("Превышений ПДК не зафиксировано.")

        metadata = {
            "water_body": water_body, "river_simple": river_simple, "year": year,
            "pollution_category": category_ap,
            "ap_value": round(float(ap_value), 2) if pd.notna(ap_value) else None,
            "count_excess": count_exc, "section_type": section_type,
            "location_type": location_type,
            "available_years_object": years_by_object.get(water_body, []),
            "available_years_river": years_by_river.get(river_simple, [])
        }
        documents.append(Document(page_content="\n".join(lines), metadata=metadata))

    print(f"✅ Сгенерировано документов: {len(documents)}")
    return documents


def create_vector_index(
    documents: List[Document],
    embedding_model: OpenAIEmbeddings,
    batch_size: int = 50,
    save_path: str = "./river_guard_index_final"
) -> FAISS:
    vectorstore = None
    total = len(documents)

    for i in range(0, total, batch_size):
        batch = documents[i:i + batch_size]
        try:
            if vectorstore is None:
                vectorstore = FAISS.from_documents(batch, embedding_model)
            else:
                vectorstore.add_documents(batch)
            time.sleep(1.2)
        except Exception as e:
            print(f"Ошибка в пакете: {e}")
            raise

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    vectorstore.save_local(save_path)
    print(f"✅ Индекс сохранён: {save_path}")
    return vectorstore


def setup_rag_chain(
    vectorstore: FAISS,
    llm: ChatOpenAI,
    k_retrieval: int = 200
):
    def extract_year_from_query(query: str) -> Optional[int]:
        match = re.search(r'\b(201[2-9]|202[0-4])\b', query)
        return int(match.group()) if match else None

    def extract_river_from_query(query: str) -> Optional[str]:
        match = re.search(r'р\.\s*([А-Яа-яЁё\-]+)', query)
        return match.group(1).strip().lower() if match else None

    def extract_year_range_from_query(query: str) -> Optional[Tuple[int, int]]:
        matches = re.findall(r'\b(201[2-9]|202[0-4])\b', query)
        if len(matches) >= 2:
            return (int(matches[0]), int(matches[1]))
        return None

    def extract_locations_from_query(query: str) -> List[str]:
        query_lower = query.lower()
        locations = []
        if 'выше' in query_lower: locations.append('выше')
        if 'ниже' in query_lower: locations.append('ниже')
        if 'в черте' in query_lower or 'окраина' in query_lower or 'водпост' in query_lower:
            locations.append('в черте')
        return locations

    class FilteredRetriever(BaseRetriever):
        vectorstore: Any
        k_retrieval: int

        def _get_relevant_documents(
            self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
        ) -> List[Document]:
            search_k = 1000 if extract_year_range_from_query(query) else self.k_retrieval
            all_docs = self.vectorstore.similarity_search(query, k=search_k)

            target_year = extract_year_from_query(query)
            target_river = extract_river_from_query(query)
            year_range = extract_year_range_from_query(query)
            target_locations = extract_locations_from_query(query)

            if target_river:
                river_docs = [d for d in all_docs if target_river in d.metadata.get('river_simple', '').lower()]
                if river_docs: all_docs = river_docs

            if target_locations:
                location_docs = [
                    d for d in all_docs
                    if any(loc in d.metadata.get('water_body', '').lower()
                           or loc == d.metadata.get('location_type', '')
                           for loc in target_locations)
                ]
                all_docs = location_docs

            if year_range:
                filtered_docs = [d for d in all_docs if year_range[0] <= d.metadata.get('year', 0) <= year_range[1]]
                docs = filtered_docs if filtered_docs else all_docs[:100]
            elif target_year:
                filtered_docs = [d for d in all_docs if d.metadata.get('year') == target_year]
                docs = filtered_docs if filtered_docs else all_docs[:100]
            else:
                docs = all_docs

            return docs[:100]

    retriever = FilteredRetriever(vectorstore=vectorstore, k_retrieval=k_retrieval)

    SYSTEM_PROMPT = """Ты — "LLM-ассистент по водным объектам", эксперт по качеству воды рек Кемеровской области (данные 2012–2024 гг.)

=== ГЛАВНОЕ ПРАВИЛО РАБОТЫ С ДАННЫМИ ===
• Ты работаешь ТОЛЬКО с данными из КОНТЕКСТА.
• ⚠️ КРИТИЧЕСКИ ВАЖНО: ЗАПРЕЩЕНО самостоятельно выполнять математические операции (например, делить 8.52 на 6.0).
• Если в запросе НЕ указан конкретный створ, а в контексте есть данные по НЕСКОЛЬКИМ створам, выведи информацию по ВСЕМ найденным створам ОТДЕЛЬНЫМИ БЛОКАМИ.
• Если пользователь запрашивает конкретный створ, а в контексте его нет, ответь: "Данные по [река] [створ] в [год] году в базе отсутствуют."

=== ФОРМАТ ОТВЕТА (СТРОГО СОБЛЮДАТЬ) ===

[БЛОК 1: КАЧЕСТВО ВОДЫ ПО АП]
{{Для КАЖДОГО створа и года — отдельный подблок}}
• Водный объект: {{название}}
• Створ: {{полное название}}
• Год: {{год}}
• Показатель АП: {{значение}}
• Категория: {{категория}}

[БЛОК 2: ПРЕВЫШЕНИЯ ПДК]
{{Для КАЖДОГО створа и года — отдельный подблок}}
️ ВАЖНО: Просто скопируй готовый список из раздела "Зафиксированные превышения:" или "Превышений ПДК не зафиксировано" в контексте. НЕ добавляй ничего от себя.
{{Скопированный список или фраза "Превышений ПДК не зафиксировано."}}

[БЛОК 3: ВЫВОД]
{{1-2 предложения: кратко опиши общую картину по всем найденным створам.}}

=== ПРАВИЛА ИНТЕРПРЕТАЦИИ (для справки) ===
• Кислород: ПДК = 6 мг/л — это МИНИМУМ (значение <6 = нарушение). Если значение >= 6, это норма, не включай в превышения.
• АП: <1 → Чистая; [1–2.5) → Умеренно загрязненная; [2.5–4) → Загрязненная; [4–6) → Грязная; [6–10) → Очень грязная; ≥10 → Чрезвычайно грязная"""

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "КОНТЕКСТ:\n{context}\n\nВОПРОС:\n{question}")
        ])
        | llm
        | StrOutputParser()
    )
    return rag_chain


def invoke_with_retry(chain, question, max_retries=3):
    for attempt in range(max_retries):
        try:
            return chain.invoke(question)
        except Exception as e:
            error_msg = str(e).lower()
            if "connection refused" in error_msg or "upstream connect error" in error_msg or "reset" in error_msg:
                if attempt < max_retries - 1:
                    time.sleep(3)
                    continue
            raise e
    raise RuntimeError("Не удалось получить ответ от LLM после нескольких попыток.")


def initialize_system(
    file_path: str = "./РЕКИ_База.xlsx",
    index_path: str = "./river_guard_index_final"
):
    embedding_model, llm = setup_llm_client()

    # 🔥 ПРИНУДИТЕЛЬНОЕ УДАЛЕНИЕ СТАРОГО ИНДЕКСА
    if os.path.exists(index_path):
        print(f"🔥 Обнаружен старый индекс. Удаляем: {index_path}")
        shutil.rmtree(index_path)
        print("✅ Старый индекс удален. Будет создан новый.")

    print("🔄 Создание нового индекса с актуальными правилами...")
    df_clean, pdk_dict = load_and_parse_excel(file_path)
    df_clean = clean_data(df_clean)
    documents = generate_documents(df_clean, pdk_dict)
    vectorstore = create_vector_index(documents, embedding_model, save_path=index_path)

    rag_chain = setup_rag_chain(vectorstore, llm)
    return rag_chain
