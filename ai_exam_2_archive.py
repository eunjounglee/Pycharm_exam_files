import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize
from tensorflow.keras.optimizers import Adam

# TensorFlow 관련 임포트 정리
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Conv2D, MaxPool2D, Dense, Flatten, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils import class_weight

# 1. 데이터 로드
X_train = np.load('./binary_X_train.npy', allow_pickle=True)
X_test = np.load('./binary_X_test.npy', allow_pickle=True)
Y_train = np.load('./binary_Y_train.npy', allow_pickle=True)
Y_test = np.load('./binary_Y_test.npy', allow_pickle=True)

print(f"Train Shape: {X_train.shape}, {Y_train.shape}")
print(f"Test Shape: {X_test.shape}, {Y_test.shape}")

# 2. 모델 정의 (Input 층 명시)
model = Sequential()
model.add(Input(shape=(128, 128, 3)))
model.add(Conv2D(32, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(5,5), padding='same'))
model.add(Conv2D(64, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Conv2D(128, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Conv2D(256, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(128, activation='relu')) # Feature Extraction Layer (-3)
model.add(Dropout(0.5))
model.add(Dense(4, activation='softmax'))

model.summary()

# 3. 학습 설정 및 실행
model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.0005), metrics=['accuracy'])

# restore_best_weights=True: 학습 중 가장 성능 좋았던 모델로 되돌림 (필수!)
early_stopping = EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True)

# 가중치 자동 계산 (데이터 비율에 맞게 알아서 계산해줌)
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(Y_train),
    y=Y_train
)
class_weights = dict(enumerate(weights))

print("계산된 클래스 가중치:", class_weights)

# 학습 시 가중치 적용
fit_hist = model.fit(
    X_train, Y_train,
    batch_size=16,
    epochs=100,
    validation_split=0.15,
    callbacks=[early_stopping],
    class_weight=class_weights  # <--- 이 줄을 추가하는 게 핵심! ⭐
)

# 4. 기본 평가 및 저장
loss, accuracy = model.evaluate(X_test, Y_test)
print(f'Final Test Loss: {loss:.4f}')
print(f'Final Test Accuracy: {accuracy:.4f}')

model.save(f'./spec_rotor_{accuracy:.4f}.h5')

# 학습 그래프 시각화
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(fit_hist.history['loss'], label='Train Loss')
plt.plot(fit_hist.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss')

plt.subplot(1, 2, 2)
plt.plot(fit_hist.history['accuracy'], label='Train Accuracy')
plt.plot(fit_hist.history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title('Accuracy')
plt.show()

# ==========================================
# [중요] 여기서 예측(Prediction)을 딱 한 번만 수행!
# ==========================================
Y_pred_probs = model.predict(X_test)       # 확률값 (ROC용)
Y_pred_classes = np.argmax(Y_pred_probs, axis=1) # 정수 클래스 (Confusion Matrix용)
categories = ['Healthy', 'Fault10', 'Fault30', 'Fault60']

# 5. 혼동 행렬 (Confusion Matrix)
cm = confusion_matrix(Y_test, Y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix', fontsize=15)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# 6. 오답 노트 (Failure Analysis)
diff_indices = np.where(Y_test != Y_pred_classes)[0]
plt.figure(figsize=(15, 5))
num_view = 5
for i in range(min(len(diff_indices), num_view)):
    idx = diff_indices[i]
    plt.subplot(1, num_view, i + 1)
    plt.imshow(X_test[idx])
    plt.axis('off')
    true_name = categories[Y_test[idx]]
    pred_name = categories[Y_pred_classes[idx]]
    plt.title(f"True: {true_name}\nPred: {pred_name}", color='red')
plt.suptitle(f'Wrong Predictions (Total: {len(diff_indices)})', fontsize=16)
plt.tight_layout()
plt.show()

# 7. t-SNE 시각화
# Dropout이 아닌 Dense(128) 층(-3) 추출
intermediate_layer_model = Model(inputs=model.inputs, outputs=model.layers[-3].output)
feature_vectors = intermediate_layer_model.predict(X_test)

tsne = TSNE(n_components=2, random_state=42)
tsne_results = tsne.fit_transform(feature_vectors)

plt.figure(figsize=(10, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for i, category in enumerate(categories):
    indices = np.where(Y_test == i)
    plt.scatter(tsne_results[indices, 0], tsne_results[indices, 1], label=category, alpha=0.7, s=50, c=colors[i])
plt.title('t-SNE Visualization', fontsize=16)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 8. ROC Curve (아까 구해둔 Y_pred_probs 재사용)
Y_test_bin = label_binarize(Y_test, classes=[0, 1, 2, 3])
n_classes = Y_test_bin.shape[1]

fpr = dict()
tpr = dict()
roc_auc = dict()

plt.figure(figsize=(8, 6))
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(Y_test_bin[:, i], Y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], lw=2, label=f'{categories[i]} (AUC = {roc_auc[i]:0.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve', fontsize=16)
plt.legend(loc="lower right")
plt.show()