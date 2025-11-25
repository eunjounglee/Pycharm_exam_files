# 이미지 전처리
from PIL import Image
import glob
import numpy as np
from sklearn.model_selection import train_test_split

img_dir = '/media/user13/data/cat_dog/train/'
categories = ['cat', 'dog']

image_w = 64
image_h = 64

pixel = image_h * image_w * 3 # RGB channel

X = []
Y = []
files = None

for idx, category in enumerate(categories):
    files = glob.glob(img_dir + category + '*.jpg')
    for i, f in enumerate(files):
        try:
            img = Image.open(f)
            img = img.convert('RGB')
            data = img.resize((image_w, image_h))
            X.append(data)
            Y.append(idx)
            if i % 300 == 0: # 파일이 많아서, 다 끝날때까지 잘 되고있는지 확인하는 용도.
                print(category, ':', f)
        except:
            print(category, i, 'error')
X = np.array(X)
Y = np.array(Y)
X = X / 255 # 스케일링
print(X[0])
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.1)
np.save('./binary_X_train.npy', X_train)
np.save('./binary_X_test.npy', X_test)
np.save('./binary_Y_train.npy', Y_train)
np.save('./binary_Y_test.npy', Y_test)

# 처음에는 /media/user13/data/cat_dog/train/cat*.jpg 로 돈다.
# glob 경로를 지정해줌
# enumerate: 인덱스와 같이 튜플로 묶어줌. 즉 고양이사진은 인덱스 0, 강아지 사진의 경우 인덱스 1 저장
# except: error 나도 프로그램이 종료되지 않고 왜 error가 났는지 확인할 수 있음.