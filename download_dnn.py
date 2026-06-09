import urllib.request
import os

print("Downloading DNN face detector files...")

url1 = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
url2 = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

urllib.request.urlretrieve(url1, "deploy.prototxt")
print("Downloaded deploy.prototxt")

urllib.request.urlretrieve(url2, "res10_300x300_ssd_iter_140000.caffemodel")
print("Downloaded caffemodel")

print("Both files downloaded successfully!")