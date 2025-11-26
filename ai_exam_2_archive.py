import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
from keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from tensorflow.python.data.experimental import unique

X_train = np.load('./binary_X_train.npy', allow_pickle=True)
X_test = np.load('./binary_X_test.npy', allow_pickle=True)
Y_train = np.load('./binary_Y_train.npy', allow_pickle=True)
Y_test = np.load('./binary_Y_test.npy', allow_pickle=True)
print(X_train.shape, Y_train.shape)
print(X_test.shape, Y_test.shape)

model = Sequential()
model.add(Conv2D(32, input_shape=(128, 128, 3), kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Conv2D(64, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Conv2D(64, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Conv2D(64, kernel_size=(3,3), padding='same', activation='relu'))
model.add(MaxPool2D(pool_size=(2,2), padding='same'))
model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(4, activation='softmax'))
model.summary()

# 1. 데이터의 생김새와 처음 10개 값 확인
print("Y_train 모양(Shape):", Y_train.shape)
print("Y_train 샘플 10개:", Y_train[:10])

# 2. 어떤 종류(클래스)가 있는지, 각 몇 개씩 있는지 확인 (가장 중요!)
unique_classes, counts = np.unique(Y_train, return_counts=True)
print("클래스 종류와 개수:", dict(zip(unique_classes, counts)))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
early_stopping = EarlyStopping(monitor='val_accuracy', patience=7) # 검증 accuracy가 7epoch 동안 좋아지지 않다면 학습을 멈춤
fit_hist = model.fit(X_train, Y_train, batch_size=32, epochs=100, validation_split=0.15, callbacks=[early_stopping])

score = model.evaluate(X_test,Y_test)
print('Evaluation loss: ', score[0])
print('Evaluation accuracy : ', score[0])

model.save('./spec_rotor_{}.h5'.format(score[1]))
plt.plot(fit_hist.history['loss'], label = 'loss')
plt.plot(fit_hist.history['val_loss'], label = 'validation loss')
plt.legend()
plt.show()

plt.plot(fit_hist.history['accuracy'], label = 'train accuracy')
plt.plot(fit_hist.history['val_accuracy'], label = 'validation accuracy')
plt.legend()
plt.show()
