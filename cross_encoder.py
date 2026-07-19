import torch
import numpy as np
import pandas as pd
from typing import List, Dict
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class CrossEncoderRanker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", batch_size: int = 32, max_length: int = 512):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Загрузка Cross-Encoder модели '{self.model_name}' на {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Внимание: Не удалось загрузить '{self.model_name}': {e}. Попытка загрузить DiTy/cross-encoder-russian-msmarco...")
            self.model_name = "DiTy/cross-encoder-russian-msmarco"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
            self.model.eval()

    def predict_scores(self, pairs: List[List[str]]) -> np.ndarray:
        """
        pairs: список пар [[query1, passage1], [query2, passage2], ...]
        Возвращает numpy массив скоров (логитов или вероятностей).
        """
        if not pairs:
            return np.array([])
            
        scores = []
        for i in tqdm(range(0, len(pairs), self.batch_size), desc="Cross-Encoder Scoring", leave=False):
            batch = pairs[i:i + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            ).to(self.device)
            
            with torch.no_grad():
                output = self.model(**encoded)
                # Если 1 выходной нейрон (регрессия/логит), либо 2 (бинарная классификация)
                if output.logits.shape[1] == 1:
                    batch_scores = output.logits.squeeze(-1).cpu().numpy()
                else:
                    batch_scores = output.logits[:, 1].cpu().numpy()
            scores.append(batch_scores)
            
        return np.concatenate(scores) if scores else np.array([])

    def score_candidates(self, queries: List[str], candidate_lists: List[List[int]], articles_df: pd.DataFrame) -> List[Dict[int, float]]:
        """
        Для каждого запроса вычисляет Cross-Encoder логит для каждого отобранного article_id.
        Возвращает список словарей {article_id: cross_encoder_score}.
        """
        article_text_map = {}
        for _, row in articles_df.iterrows():
            aid = row['article_id']
            # Формируем компактное и информативное представление пассажа:
            # Заголовок, заголовки разделов, шаги и начало чистого текста
            title = str(row.get('title', ''))
            headers = str(row.get('headers_clean', ''))
            steps = str(row.get('steps_clean', ''))
            body = str(row.get('body_clean', ''))[:800]
            
            passage_text = f"{title}. {headers}. {steps}. {body}".strip()
            article_text_map[aid] = passage_text
            
        # Готовим плоский список пар для батч-инференса
        pairs = []
        pair_to_query_cand = []
        
        for q_idx, q_text in enumerate(queries):
            for aid in candidate_lists[q_idx]:
                passage = article_text_map.get(aid, "")
                pairs.append([q_text, passage])
                pair_to_query_cand.append((q_idx, aid))
                
        print(f"Вычисление Cross-Encoder логитов для {len(pairs)} пар (запрос-кандидат)...")
        all_scores = self.predict_scores(pairs)
        
        # Собираем обратно в словари по запросам
        results = [dict() for _ in range(len(queries))]
        for idx, (q_idx, aid) in enumerate(pair_to_query_cand):
            results[q_idx][aid] = float(all_scores[idx])
            
        return results
