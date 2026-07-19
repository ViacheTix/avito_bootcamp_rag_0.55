import re
from bs4 import BeautifulSoup
import pandas as pd
from typing import Dict, Any
from tqdm.auto import tqdm

try:
    import pymorphy3
    _MORPH = pymorphy3.MorphAnalyzer()
    _USE_PYMORPHY = True
except ImportError:
    from nltk.stem.snowball import SnowballStemmer
    _STEMMER = SnowballStemmer("russian")
    _USE_PYMORPHY = False

# Кэш для ускорения лемматизации/стемминга
_WORD_CACHE = {}


def lemmatize_word(word: str) -> str:
    word_lower = word.lower()
    if word_lower in _WORD_CACHE:
        return _WORD_CACHE[word_lower]
    if _USE_PYMORPHY:
        res = _MORPH.parse(word_lower)[0].normal_form
    else:
        res = _STEMMER.stem(word_lower)
    _WORD_CACHE[word_lower] = res
    return res


def tokenize_and_lemmatize(text: str) -> str:
    """
    Разбивает текст на слова и лемматизирует (или стеммит) каждое слово.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    words = re.findall(r'[а-яёa-z0-9]+', text.lower())
    return " ".join([lemmatize_word(w) for w in words if len(w) > 1 or w.isdigit()])


def parse_article_html(html_text: str) -> Dict[str, str]:
    """
    Извлекает из HTML статьи ключевые смысловые поля:
    - headers: заголовки (h1-h4), жирный текст (b, strong), заголовки спойлеров/вкладок (summary)
    - steps: элементы списков и инструкции (li, dt, dd)
    - body_clean: весь текст без HTML тегов
    """
    if not isinstance(html_text, str) or not html_text.strip():
        return {
            "headers": "",
            "steps": "",
            "body_clean": ""
        }
        
    soup = BeautifulSoup(html_text, "html.parser")
    
    # 1. Извлекаем заголовки и важные выделения
    headers_tags = soup.find_all(['h1', 'h2', 'h3', 'h4', 'b', 'strong', 'summary', 'th'])
    headers_text = " ".join([tag.get_text(separator=" ", strip=True) for tag in headers_tags if tag.get_text(strip=True)])
    
    # 2. Извлекаем элементы списков и шаги
    steps_tags = soup.find_all(['li', 'ol', 'ul', 'dt', 'dd'])
    steps_text = " ".join([tag.get_text(separator=" ", strip=True) for tag in steps_tags if tag.get_text(strip=True)])
    
    # 3. Полный чистый текст
    body_clean = soup.get_text(separator=" ", strip=True)
    
    # Убираем лишние пробелы
    headers_text = re.sub(r'\s+', ' ', headers_text).strip()
    steps_text = re.sub(r'\s+', ' ', steps_text).strip()
    body_clean = re.sub(r'\s+', ' ', body_clean).strip()
    
    return {
        "headers": headers_text,
        "steps": steps_text,
        "body_clean": body_clean
    }


def process_articles_dataframe(articles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Обрабатывает DataFrame со статьями (articles.f) и добавляет поля:
    - title_clean, title_lem
    - headers_clean, headers_lem
    - steps_clean, steps_lem
    - body_clean, body_lem
    - full_lem
    """
    df = articles_df.copy()
    print("Парсинг HTML полей (headers, steps, body_clean)...")
    parsed_fields = df['body'].apply(parse_article_html)
    
    df['headers_clean'] = [p['headers'] for p in parsed_fields]
    df['steps_clean'] = [p['steps'] for p in parsed_fields]
    df['body_clean'] = [p['body_clean'] for p in parsed_fields]
    df['title_clean'] = df['title'].fillna("").astype(str).apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    
    print(f"Токенизация и лемматизация полей (движок: {'pymorphy3' if _USE_PYMORPHY else 'snowball'})...")
    df['title_lem'] = df['title_clean'].apply(tokenize_and_lemmatize)
    df['headers_lem'] = df['headers_clean'].apply(tokenize_and_lemmatize)
    df['steps_lem'] = df['steps_clean'].apply(tokenize_and_lemmatize)
    df['body_lem'] = df['body_clean'].apply(tokenize_and_lemmatize)
    
    df['full_lem'] = (
        df['title_lem'] + " " + 
        df['headers_lem'] + " " + 
        df['steps_lem'] + " " + 
        df['body_lem']
    ).apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    
    return df


if __name__ == "__main__":
    # Unit-тест HTML парсера
    sample_html = """
    <div class="faq-item">
        <h2>Как отправить товар покупателю через пункт Авито?</h2>
        <p>Если покупатель оформил заказ, выполните простые шаги:</p>
        <ol>
            <li>Упакуйте товар надежно в коробку или пакет.</li>
            <li>Принесите в пункт выдачи и назовите <b>номер заказа</b> из приложения.</li>
        </ol>
        <summary>Условия возврата</summary>
    </div>
    """
    parsed = parse_article_html(sample_html)
    print("Пример парсинга HTML:")
    print("Headers:", parsed['headers'])
    print("Steps:", parsed['steps'])
    print("Body clean:", parsed['body_clean'])
    
    assert "Как отправить товар покупателю" in parsed['headers'], "Заголовок h2 не извлечен"
    assert "номер заказа" in parsed['headers'], "Тег b не извлечен"
    assert "Упакуйте товар надежно" in parsed['steps'], "Шаг из li не извлечен"
    print("Unit-тест html_processor.py успешно пройден!")
