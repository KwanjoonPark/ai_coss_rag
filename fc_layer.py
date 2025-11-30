import pandas as pd
import numpy as np
import os
import random
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --- 1. 랜덤 시드 고정 함수 ---
def reset_random_seeds(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

# --- 2. "검색용" 경량 모델 정의 ---
def create_lightweight_model(input_dim):
    """
    40개 피처를 입력받아 50차원 임베딩을 생성하고
    3클래스로 분류하는 "검색용" 모델
    """
    model = Sequential()
    
    # 입력층: 40 -> 64 (특징 확장 및 학습)
    model.add(Dense(64, input_shape=(input_dim,), activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    # 임베딩 층: 64 -> 50 (RAG 검색에 사용할 '임상 지문')
    model.add(Dense(50, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))

    # 출력층: 50 -> 3 (분류기)
    model.add(Dense(3, activation="softmax"))
    
    # 모델 컴파일
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"]
    )
    return model

# --- 3. 메인 실행부 ---
def main():
    print("--- 1. [A] 데이터 로드 ---")
    try:
        X = pd.read_csv("X_light.csv").values
        y = pd.read_csv("y_labels.csv").values.astype(int).flatten()
    except FileNotFoundError as e:
        print(f"오류: {e}. X_light.csv와 y_labels.csv가 필요합니다.")
        return

    print(f"데이터 로드 완료: X shape {X.shape}, y shape {y.shape}")

    # --- 2. 훈련/테스트 데이터 분리 ---
    # 시드 고정
    reset_random_seeds(42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train/Test 분리 완료: Train {X_train.shape}, Test {X_test.shape}")

    # --- 3. 모델 생성 ---
    input_dim = X_train.shape[1]  # 40
    model_lightweight = create_lightweight_model(input_dim)
    
    print("\n--- 모델 아키텍처 (model_lightweight) ---")
    model_lightweight.summary()

    # --- 4. 모델 훈련 ---
    
    # 4-1. 클래스 가중치 계산
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    d_class_weights = dict(enumerate(class_weights))
    print(f"\n클래스 가중치: {d_class_weights}")

    # 4-2. 콜백 정의
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=0.00001,
        verbose=1
    )
    
    print("\n--- 모델 훈련 시작 ---")
    
    # 4-3. 훈련 실행
    history = model_lightweight.fit(
        X_train, y_train,
        epochs=100,
        validation_data=(X_test, y_test),
        batch_size=16,
        class_weight=d_class_weights,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    print("\n--- 모델 훈련 완료 ---")

    # --- 5. 모델 저장 ---
    model_lightweight.save("model_lightweight.h5")
    print(f"✅ 훈련된 모델을 model_lightweight.h5 로 저장했습니다.")
    
    # 훈련 성과 (참고용)
    test_loss, test_acc = model_lightweight.evaluate(X_test, y_test, verbose=0)
    print(f"최종 테스트 정확도: {test_acc*100:.2f}%")

if __name__ == '__main__':
    main()