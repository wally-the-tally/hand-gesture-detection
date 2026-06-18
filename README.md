# hand-gesture-detection

This repository is for a learning project I undertook to challenge myself to learn about machine learning algorithms. This project tested my ability to build, train and test a CNN(Convolutional Neural Network). The
goal of the model is to be able to translate a hand sign(sign language) into its correponding character.
For example:

<img width="416" height="416" alt="image" src="https://github.com/user-attachments/assets/2059265b-2c36-409e-827a-63e3d582b496" />

Should translate into "L"

This model was trained using a dataset downloaded from kaggle(which I do not own nor produced): https://www.kaggle.com/datasets/ahmedkhanak1995/sign-language-gesture-images-dataset

Things I have learnt from this project:
- How a CNN works
- Why a CNN is more efficient for image classification than a regular NN
- Basics of the Pytorch Library
- Basics of the Numpy library
- Basics of the OpenCV library

Things this model does well:
- Generalise to unseen images
- Ignores irrelevant features(skin tone, however this is due to preprocessing I have programmed in using opencv rather than the model disregarding said features)
- Returns accurate results most of the time

Things this model could do better:
- Process faster
- Be able to handle a broader variety of test images
For example: 
<img width="484" height="612" alt="image" src="https://github.com/user-attachments/assets/803f1a11-70ad-46ca-9a54-3cd02856cf01" />

This image will return "C" when processed by the model. This is likely due to the angle between the hand and arm, the model would perform a lot better if this feature was ignored.
