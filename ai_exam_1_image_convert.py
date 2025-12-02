from PIL import Image
import glob
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 경로 설정 (데스크탑 환경에 맞게 확인 필수!)
img_dir = '/media/user13/data/archive/'
categories = ['spec_healthy', 'spec_rotor_fault10', 'spec_rotor_fault30', 'spec_rotor_fault60']

image_w = 128
image_h = 128

X = []
Y = []

print("데이터 로딩 시작...")

for idx, category in enumerate(categories):
    # [안전장치] os.path.join을 쓰거나, 기존 방식 유지하되 경로 확인
    # 만약 파일명이 'spec_healthy_1.png' 식이라면 아래 코드가 맞습니다.
    # 만약 폴더 방식이라면 os.path.join(img_dir, category, '*.png')를 써야 합니다.
    search_path = img_dir + category + '*.png'
    files = glob.glob(search_path)

    print(f"카테고리 [{category}] 파일 개수: {len(files)}")  # 파일이 제대로 읽혔는지 확인

    for i, f in enumerate(files):
        try:
            img = Image.open(f)
            img = img.convert('RGB')
            img = img.resize((image_w, image_h))

            # [최적화] PIL 이미지를 바로 넘파이 배열로 변환해서 리스트에 넣음
            data = np.asarray(img)
            X.append(data)
            Y.append(idx)
        except Exception as e:
            print(f"Error loading {f}: {e}")

X = np.array(X)
Y = np.array(Y)

# 정규화
X = X.astype('float32') / 255.0

print(f"\n전체 데이터 모양: {X.shape}")
print(f"전체 라벨 모양: {Y.shape}")

# [핵심 수정 부분] ==========================================
# 1. stratify=Y : 클래스 비율을 유지하며 나눔 (데이터 적을 때 필수!)
# 2. random_state=42 : 언제 돌려도 똑같이 나뉘도록 고정 (노트북/데스크탑 결과 통일)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.3,
    stratify=Y,  # <--- 중요!
    random_state=42  # <--- 중요!
)
# =========================================================

print(f"Train Set 개수: {len(X_train)}")
print(f"Test Set 개수: {len(X_test)}")

np.save('./binary_X_train.npy', X_train)
np.save('./binary_X_test.npy', X_test)
np.save('./binary_Y_train.npy', Y_train)
np.save('./binary_Y_test.npy', Y_test)

print("전처리 완료 및 저장 성공!")

# 한글 폰트 설정 (필요시 운영체제에 맞게 설정, 영문으로 할 거면 생략 가능)
# plt.rc('font', family='Malgun Gothic')

plt.figure(figsize=(10, 6))
unique, counts = np.unique(Y, return_counts=True)
sns.barplot(x=categories, y=counts, palette='viridis')

plt.title('Number of Samples per Category', fontsize=15)
plt.ylabel('Count')
plt.xlabel('Category')
# 막대 위에 숫자 표시
for i, v in enumerate(counts):
    plt.text(i, v + 5, str(v), ha='center', fontsize=12)

plt.show()

plt.figure(figsize=(15, 4))

for i, category in enumerate(categories):
    # 해당 카테고리의 첫 번째 이미지 인덱스 찾기
    idx = np.where(Y == i)[0][0]

    plt.subplot(1, 4, i + 1)
    plt.imshow(X[idx])  # 이미 스케일링(0~1) 되어있어도 imshow는 잘 보여줍니다.
    plt.title(category)
    plt.axis('off')  # 축 제거 (깔끔하게)

plt.suptitle('Spectrogram Sample for Each Class', fontsize=16)
plt.tight_layout()
plt.show()

sizes = [len(X_train), len(X_test)]
labels = ['Train Set', 'Test Set']
colors = ['#ff9999', '#66b3ff'] # 예쁜 파스텔 톤

plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors, textprops={'fontsize': 14})
plt.title('Data Split Ratio', fontsize=16)
plt.show()