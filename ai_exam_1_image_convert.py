# 이미지 전처리
from PIL import Image
import glob
import numpy as np
from sklearn.model_selection import train_test_split

img_dir = '/media/user13/data/archive/'
categories = ['spec_healthy', 'spec_rotor_fault10', 'spec_rotor_fault30', 'spec_rotor_fault60']

image_w = 128
image_h = 128

pixel = image_h * image_w * 3 # RGB channel

X = []
Y = []
files = None

for idx, category in enumerate(categories):
    files = glob.glob(img_dir + category + '*.png')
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
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.3)
np.save('./binary_X_train.npy', X_train)
np.save('./binary_X_test.npy', X_test)
np.save('./binary_Y_train.npy', Y_train)
np.save('./binary_Y_test.npy', Y_test)