# OE Logo Inference
Contains code for making prediction with the trained YOLO model.

## Usage
In order to use the code you need to install the [yolov5](https://github.com/ultralytics/yolov5/) python package.

## YOLO_v5_OE
The predict.py module defines a YOLO_v5_OE class that can be used to load and prediction with the YOLO model.

Example:
```python
model = YOLO_v5_OE('WEIGHT_FILE_PATH')    # create model from weight file
img_np = cv2.imread('IMAGE_FILE_PATH')    # get an image as a numpy array in openCV format
print(model.predict(img_np))    # predict with model
```

## Acknowledgement
The development of this software carried out between 2021 and August 2024 was implemented within project no. 2019-1.3.1-KK-2019-00007 (Cyber-Medical Competence Centre, KIKOK), with the support provided from the National Research, Development and Innovation Fund of Hungary, financed under the 2019-1.3.1-KK funding scheme.
