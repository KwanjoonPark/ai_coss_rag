import os
import sys
from typing import Any
import uvicorn
import pandas as pd
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager

collection = None
generation_model = None

# --- Pydantic 모델 정의 (Request/Response Body) ---
class FeatureQuery(BaseModel):
    features: dict[str, Any]

class AveragedFeaturesResponse(BaseModel):
    averaged_features: list

def setup_database():
    global collection # 전역 변수 사용
    
    if collection.count() > 0:
        print(f"인덱싱 건너뛰기: DB에 이미 {collection.count()}개의 문서가 있습니다.")
        return

    print("파일에서 인덱싱 시작: PTID_list.csv, X_light.csv")
    try:
        df_ptid = pd.read_csv('PTID_list.csv')
        df_x = pd.read_csv('X_light.csv')
    except FileNotFoundError as e:
        print(f"오류: {e.filename} 파일을 찾을 수 없습니다.")
        return

    # Assuming the files align row by row
    df_combined = pd.concat([df_ptid, df_x], axis=1)

    documents_to_embed = []
    ids = []
    metadatas = []
    
    feature_columns = df_x.columns.tolist()

    print("문서 및 메타데이터 준비 중...")
    for index, row in df_combined.iterrows():
        doc_id = str(row['PTID'])
        
        # Create content string for embedding from X_light features only
        doc_text = ', '.join([f"{col}: {row[col]}" for col in feature_columns])
        documents_to_embed.append(doc_text)
        
        ids.append(doc_id)
        
        # Store original features from X_light in metadata
        metadata = {col: row[col] for col in feature_columns}
        for k, v in metadata.items():
            if pd.isna(v):
                metadata[k] = None
            elif hasattr(v, 'item'):
                metadata[k] = v.item()
        metadatas.append(metadata)

    print(f"임베딩 생성 시작 ({len(documents_to_embed)}개 문서)...")
    
    # Batch embedding
    all_embeddings = []
    batch_size = 100
    for i in range(0, len(documents_to_embed), batch_size):
        batch_texts = documents_to_embed[i:i+batch_size]
        response = genai.embed_content(
            model="models/text-embedding-004",
            content=batch_texts,
            task_type="RETRIEVAL_DOCUMENT"
        )
        all_embeddings.extend(response['embedding'])
        print(f"  {i+len(batch_texts)} / {len(documents_to_embed)} 문서 임베딩 완료...")

    if documents_to_embed:
        collection.add(
            embeddings=all_embeddings,
            documents=documents_to_embed,
            ids=ids,
            metadatas=metadatas
        )
        print(f"인덱싱 완료! {len(documents_to_embed)}개의 문서가 DB에 저장되었습니다.")

import numpy as np
from statistics import mode, StatisticsError

def calculate_feature_average(features: dict[str, Any], top_k: int = 5) -> list:
    global collection
    
    # Convert feature dictionary to a structured string for embedding
    query_text = ", ".join([f"{k}: {v}" for k, v in features.items()])
    print(f"\n[1] '검색' 단계 시작 (Features: {query_text})")
    
    query_response = genai.embed_content(
        model="models/text-embedding-004",
        content=query_text,
        task_type="RETRIEVAL_QUERY"
    )
    query_vector = query_response['embedding']
    
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["metadatas"] 
    )
    
    if not results or not results['metadatas'] or not results['metadatas'][0]:
        print("[2] '계산' 실패: 유사한 문서를 찾을 수 없습니다.")
        return []

    retrieved_metadatas = results['metadatas'][0]
    print(f"[2] '계산' 시작. {len(retrieved_metadatas)}개의 유사한 문서에서 특성 집계...")
    
    # Assuming all metadatas have the same keys, get keys from the first one
    feature_keys = list(retrieved_metadatas[0].keys())
    
    # Group values by feature name
    features_by_name = {key: [] for key in feature_keys}
    for metadata in retrieved_metadatas:
        for key in feature_keys:
            features_by_name[key].append(metadata.get(key))

    final_aggregated_features = []
    for key in feature_keys:
        values = [v for v in features_by_name[key] if v is not None]
        if not values:
            final_aggregated_features.append(None) # Or a default value
            continue

        # Check if the feature is numeric or categorical
        is_numeric = True
        try:
            # Try to convert all values to float
            numeric_values = [float(v) for v in values]
        except (ValueError, TypeError):
            is_numeric = False

        if is_numeric:
            # Calculate mean for numeric features
            aggregated_value = np.mean(numeric_values)
        else:
            # Calculate mode for categorical features
            try:
                aggregated_value = mode(values)
            except StatisticsError:
                # Handle cases where there is no unique mode (e.g., [a, a, b, b, c])
                # In this case, we can just return the first value as a fallback
                aggregated_value = values[0]
        
        final_aggregated_features.append(aggregated_value)

    print(f"[2] '계산' 완료. 집계된 특성: {final_aggregated_features}")
    
    return final_aggregated_features


# 서버 시작 시 1회 실행, 종료 시 1회 실행
@asynccontextmanager
async def lifespan(app: FastAPI):
    # === 서버 시작 시 실행 ===
    print("서버 시작... 초기화 작업을 수행합니다.")
    global collection, generation_model
    
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("GOOGLE_API_KEY가 .env 파일에 없습니다.")
        sys.exit(1)
    genai.configure(api_key=api_key)
    
    # generation_model is no longer used for the main logic, but can be kept for other purposes
    generation_model = genai.GenerativeModel('gemini-2.0-flash')
    
    client = chromadb.PersistentClient(path="./my_chroma_db")
    collection = client.get_or_create_collection(name="PTID_base")
    
    # Before starting, you might want to clear the old collection if the data format has changed significantly
    # client.delete_collection(name="PTID_base")
    # collection = client.get_or_create_collection(name="PTID_base")
    
    setup_database()
    
    print("초기화 완료. 서버가 준비되었습니다.")
    
    yield # 이 시점에서 FastAPI가 요청을 받기 시작
    
    print("서버 종료.")


# --- FastAPI 앱 생성 ---
app = FastAPI(lifespan=lifespan)

# --- API 엔드포인트 정의 ---
@app.post("/query", response_model=AveragedFeaturesResponse, summary="유사 특성 평균 계산")
async def handle_feature_query(request: FeatureQuery):
    """
    사용자로부터 특성 튜플(리스트)을 받아, DB에서 가장 유사한 5개의 특성 튜플을 찾아
    각 특성의 평균값을 계산하여 반환합니다.
    """
    averaged_features = calculate_feature_average(request.features)
    return AveragedFeaturesResponse(averaged_features=averaged_features)

@app.get("/", summary="서버 상태 확인")
async def root():
    return {"message": "Feature Averaging API 서버가 정상적으로 실행 중입니다."}

if __name__ == "__main__":
    print("Uvicorn 서버를 127.0.0.1:8000 에서 실행합니다.")
    uvicorn.run(app, host="127.0.0.1", port=8000)