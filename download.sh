wget https://github.com/liebharc/homr/releases/download/checkpoints/segnet_155-1240eedca553155b3c75fc9c7f643465383430a0.zip -O segent.zip
unzip segent.zip
rm segent.zip
mv *.pth app/src/main/assets/models/

wget https://github.com/liebharc/homr/releases/download/onnx_checkpoints/decoder_pytorch_model_286-0daf75fea21e6ea6a865405e03a4bc7e73e9aa14.zip -O decoder.zip
unzip decoder.zip
rm decoder.zip
mv *.onnx app/src/main/assets/models/

wget https://github.com/liebharc/homr/releases/download/onnx_checkpoints/encoder_pytorch_model_286-0daf75fea21e6ea6a865405e03a4bc7e73e9aa14.zip -O encoder.zip
unzip encoder.zip
rm encoder.zip
mv *.onnx app/src/main/assets/models/

wget https://github.com/opencv/opencv/releases/download/4.13.0/opencv-4.13.0-android-sdk.zip -O opencv.zip
unzip opencv.zip
mv OpenCV-android-sdk/sdk opencv
rm -rf OpenCV-android-sdk opencv.zip
