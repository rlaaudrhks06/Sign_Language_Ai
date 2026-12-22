# Sign_Language_Ai

> 웹캠으로 손동작을 인식해 알파벳을 입력하는 프로그램

## 동작 방식

1. MediaPipe로 손의 관절 21개를 찾는다.
2. 관절 사이의 각도 15개를 계산한다.
3. 학습 데이터와 비교해 가장 가까운 동작을 고른다(KNN, k=3).
4. 같은 동작을 1초 넘게 유지하면 글자를 입력한다.

알파벳 a~z와 띄어쓰기, 전체 지우기를 지원한다.

## 실행

```bash
pip install opencv-python mediapipe numpy pandas keyboard
python Project-training.py
```

코드가 데이터를 `python/Sign_Language/dataSet.txt`에서 읽으므로, 실행 전에 `dataSet.txt`를 그 위치에 두거나 코드의 경로를 바꾼다.

## 데이터

`dataSet.txt`는 한 행이 각도 15개와 동작 번호로 이루어진다. 동작마다 550행이 있다.
