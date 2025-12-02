import sys
import numpy as np
from PIL import Image

# [핵심 변경] TensorFlow를 PyQt보다 먼저 import 하세요.
# 무거운 연산 라이브러리가 먼저 자리를 잡도록 하는 것이 안정적입니다.
from tensorflow.keras.models import load_model

# [GUI 관련] 화면을 그리는 PyQt 라이브러리는 가장 마지막에 import 합니다.
from PyQt5.QtWidgets import *
from PyQt5 import uic
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtGui import QPixmap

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
        self.path = QFileDialog.getOpenFileName(self, caption='Open file', directory='/home/user13/Downloads',
                                    filter='Image Files(*.jpg);;Text Files(*.txt);;All File(*.*)')
        print(self.path)
        pixmap = QPixmap(self.path[0])
        self.label.setPixmap(pixmap)

        try:
            img = Image.open(self.path[0])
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