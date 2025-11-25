import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
from keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

X_train = np.load('./binary_X_train.npy', allow_pickle=True)
X_test = np.load('./binary_X_test.npy', allow_pickle=True)
Y_train = np.load('./binary_Y_train.npy', allow_pickle=True)
Y_test = np.load('./binary_Y_test.npy', allow_pickle=True)
print(X_train.shape, X_train.shape)
print(X_test.shape, Y_test.shape)

model = Sequential()
model.add(Conv2D(32, input_shape=(64, 64, 3), kernel_size=(3,3), padding='same', activation='relu'))
# 1 layer: 커널 사이즈 3*3, RGB = 3 / 즉 {3*3*3+1(bias)} * filter 수 32개 = 총 파라미터 수 : 896 -> (output_shape: 64, 64, 32)
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
# 2 layer: shape의 x, y 만 줄여주기 때문에 파라미터: 0 여기서 shape = (output_shape : 32, 32, 32)
model.add(Conv2D(32, kernel_size=(3,3), padding='same', activation='relu'))
# 3 layer: 32 개가 입력, 커널 사이즈 3*3 / {32*3*3+1(bias)} * 32 = 총 파라미터 수 : 9248 (output_shape : 32, 32, 32)
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
# 4 layer: shape의 x, y 만 줄여주기 때문에 파라미터: 0 여기서 shape = (16, 16, 32)
model.add(Conv2D(64, kernel_size=(3,3), padding='same', activation='relu'))
# 5 layer: 32 개가 입력, 커널 사이즈 3*3 / {32*3*3+1(bias)} * 64 = 총 파라미터 수 : 18496 (output_shape : 16, 16, 64)
model.add((MaxPool2D(pool_size=(2,2), padding='same')))
# 6 layer: shape의 x, y 만 줄여주기 때문에 파라미터: 0 여기서 shape = (output_shape : 8, 8, 64)
model.add(Dropout(0.25))
# 7 layer: 전체 중에 25 프로는 학습하지 못하게 함.
model.add(Flatten())
# 8 layer: 직렬 전환 ->  파라미터: 0 (output_shape : 4096)
model.add(Dense(256, activation='relu'))
# 9 layer: {4096+1(bias)}*256 = 총 파라미터 수 : 1048832 (output_shape : 256)
model.add(Dropout(0.5))
# 10 layer: 전체 중에 50 프로는 학습하지 못하게 함.
model.add(Dense(1, activation='sigmoid'))
# 11 layer: 총 파라미터 수: 256+1(bias) (output_shape : 1)
model.summary()

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
early_stopping = EarlyStopping(monitor='val_accuracy', patience=7) # 검증 accuracy가 7epoch 동안 좋아지지 않다면 학습을 멈춤
fit_hist = model.fit(X_train, Y_train, batch_size=64, epochs=100, validation_split=0.15, callbacks=[early_stopping])

score = model.evaluate(X_test,Y_test)
print('Evaluation loss: ', score[0])
print('Evaluation accuracy : ', score[0])

model.save('./cat_and_dog_binary_classification_{}.h5'.format(score[1]))
plt.plot(fit_hist.history['loss'], label = 'loss')
plt.plot(fit_hist.history['val_loss'], label = 'validation loss')
plt.legend()
plt.show()

plt.plot(fit_hist.history['accuracy'], label = 'train accuracy')
plt.plot(fit_hist.history['val_accuracy'], label = 'validation accuracy')
plt.legend()
plt.show()
