import sys
from PyQt5.QtWidgets import *
from PyQt5 import uic
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtGui import QPixmap
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2

from_window = uic.loadUiType('./cat_and_dog.ui')[0] # ui를 class로 바꾸는것

# QWidget 기본적인 위젯으로써의 기능
# Exam 은 QWidget class 와 from_window class 를 상속함
class Exam(QWidget, from_window):
    def __init__(self):
        super().__init__()
        # 조상 class init
        self.path = None
        self.setupUi(self)
        self.model = load_model('./cat_and_dog_binary_classification_0.8615999817848206.h5')
        self.pushButton.clicked.connect(self.button_slot)
        # button을 실행하면 button_slot과 연결됨
        # signal slot system
        # 경로추적은 OS의 파일매니저를 쓰면 된다!
        # 운영체제가 제공해주는 기본적인 기능들을 응용프로그램 이라고 한다.
    def button_slot(self):
        capture = cv2.VideoCapture(0)

        capture.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
        flag = True
        while flag:
            print('debug01')
            ret,frame = capture.read()
            cv2.imwrite('./capture.png', frame)
            print('debug02')
            cv2.imshow('VidioFrame', frame)
            print('debug03')

            key = cv2.waitKey(33)
            if key == 27:
                flag = False

            pixmap = QPixmap('./capture.png')
            self.label.setPixmap(pixmap)

        try:
            img = Image.open('./capture.png')
            img = img.convert('RGB')
            img = img.resize((64,64))
            data = np.asarray(img)
            data = data / 255
            data = data.reshape(1, 64, 64, 3)

            predict_value = self.model.predict(data)
            print(predict_value)
            if predict_value > 0.5:
                self.label_2.setText('개일 확률: ' + str((predict_value[0][0]*100).round()) + '%')
            else:
                self.label_2.setText('고양이일 확률: ' + str((100-predict_value[0][0]*100).round()) + '%')
        except:
            print('error')

# QApplication 객체 만듬
# app.exec_() 이 실행하면 mainWindow 호출
# sys.exit(app.exec_()) 는 앱이 실행중일 땐 동작안함, 실행이 끝나면 리턴값에 의해 종료됨
app = QApplication(sys.argv)
mainWindow = Exam()
mainWindow.show()
sys.exit(app.exec_())