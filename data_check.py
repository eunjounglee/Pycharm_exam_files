import numpy as np
import matplotlib.pyplot as plt

# 1. 저장된 데이터 불러오기
print("데이터 로딩 중...")
try:
    X_train = np.load('./binary_X_train.npy', allow_pickle=True)
    Y_train = np.load('./binary_Y_train.npy', allow_pickle=True)
    X_test = np.load('./binary_X_test.npy', allow_pickle=True)
    Y_test = np.load('./binary_Y_test.npy', allow_pickle=True)
except FileNotFoundError:
    print("오류: .npy 파일을 찾을 수 없습니다. 경로를 확인해주세요!")
    exit()

# 2. 데이터 개수 점검
print("-" * 30)
print(f"Train 개수: {len(X_train)}")
print(f"Test 개수 : {len(X_test)}")
print("-" * 30)

# 3. 클래스별 개수 확인 (불균형 확인)
unique_train, counts_train = np.unique(Y_train, return_counts=True)
unique_test, counts_test = np.unique(Y_test, return_counts=True)

print("Train 데이터 분포:", dict(zip(unique_train, counts_train)))
print("Test 데이터 분포 :", dict(zip(unique_test, counts_test)))

# 4. 데이터 값 범위 확인 (스케일링 확인)
print("-" * 30)
if len(X_train) > 0:
    print(f"X 데이터 최소값: {X_train.min()} (0에 가까워야 함)")
    print(f"X 데이터 최대값: {X_train.max()} (1에 가까워야 함)")
else:
    print("데이터가 비어있습니다!")

# 5. 이미지 샘플 확인
print("-" * 30)
if len(X_train) > 0:
    print("첫 번째 이미지 출력 확인...")
    plt.figure(figsize=(4, 4))
    plt.imshow(X_train[0])
    plt.title(f"Label: {Y_train[0]}")
    plt.colorbar()
    plt.show()