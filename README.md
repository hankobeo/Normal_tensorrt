### 动态分辨率模型转换 20251024

#### 1、tensorrt_yolo
```
pip install tensorrt_yolo
trtyolo export -v yolov5 -w k2d.pt -o ./ -b -1 -s
```

#### 2、yolo-convert
```
Tensorrt导出带efficientNms plugin，只支持动态分辨率
pip install yolo-convert
yolo_convert -i yolov5s.pt --tensorrt --dynamic
```



#### 新增trt支持静态、动态分辨率