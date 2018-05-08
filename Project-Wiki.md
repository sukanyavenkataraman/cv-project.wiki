# Synthesizing Text from Lip Movements

_Pragathi Praveena, Yogesh Chockalingam, Sukanya Venkataraman_

**Analyze merits of traditional computer vision techniques within the deep learning pipeline in the context of synthesizing text from lip movements**

Traditionally synthesizing text from lip movements has been done by applying various vision
algorithms, such as feature extraction (from images) and optical flow/movement estimation (for
feature extraction from videos). With the recent advent of neural networks, various deep
learning architectures have been applied to automate the process. We propose a combination
of the two: preprocessing video frames using existing vision pipelines, and training classifiers
on this to recognize words and/or sentences.

Within this context, we also wish to explore the merits of traditional vision algorithms in
processing pipeline: Do vision algorithms play any significance? Can we improve the
accuracy/reduce resource consumption (such as time taken to train a model) by using them?
What exactly are the features of an image/video that a neural network learns, and how can we
improve upon these? Or can we use the vision algorithms to make predictions after or in
combination with the outcome of a neural network’s prediction?

## Motivation
### Merits of Computer Vision algorithms
Extracting features using traditional computer vision algorithms such as optical flow, give us better understanding and control over model training. We can debug better and perform faster, well informed iterations (as opposed to blind hyper parameter tuning) to produce (hopefully!) better results.  

### Lip reading
Lip reading is not just an extremely interesting technical problem to solve, but also has a ton of applications, such as using it in combination with speech to improve speech to text translations and using it standalone in environments when speech data is noisy (for eg., multiple speakers). Additionally, it is also a perfect application to test our overall goal of merits of computer vision algorithms - features for lip reading are (mostly) limited to lip and jaw movements, thus reducing the amount of feature engineering we might need to do.

## Datasets
We tested the model and our hypothesis on the following datasets:

[AV Letters Database](http://www.ee.surrey.ac.uk/Projects/LILiR/datasets/avletters1/index.html) - 10 speakers, 26 letters (of the English alphabet)

[The GRID audiovisual sentence corpus](http://spandh.dcs.shef.ac.uk/gridcorpus/) - 37 speakers, English sentences (6 words)

## State-of-art
![Model](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/lipnet.PNG)

Depicted above is the architecture of the [state of the art](https://arxiv.org/pdf/1703.04105.pdf) inspired from [LipNet](https://arxiv.org/pdf/1611.01599.pdf). The following are the main components:

**1. Facial landmarks and data augmentation:**

   Used to detect the facial key points and isolate only those points around the lips, jaw and chin. Augmentation  is used to increase the robustness of the network.

**2. Spatio-temporal front-end**

   Since lip reading needs a sequence of frames to analyze and detect the spoken word, we need not only the    spatial components of the image, but also these components across time. These features are extracted using a 3D [convolutional network](https://en.wikipedia.org/wiki/Convolutional_neural_network).

**3. Residual Network**

   This is an off the shelf 34-layer [ResNet](https://arxiv.org/pdf/1512.03385.pdf) used to better extract features from the input frames.

**4. Bidirectional LSTM back-end with Connectionist Temporal Classification (CTC) loss.**

The process of detecting the spoken word over time manifests as a time series problem and hence we use a recurrent neural network as the last layer. We use dual bidirectional LSTM layers and use the CTC loss over the outputs. The main advantage of CTC loss is that we don't have to align the frames and the spoken word in the training data. You can read more about CTC loss [here](https://medium.com/corti-ai/ctc-networks-and-language-models-prefix-beam-search-explained-c11d1ee23306) and [here](https://gab41.lab41.org/speech-recognition-you-down-with-ctc-8d3b558943f0)

## Implementation

### Proposed Architecture
![Model](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/model.png)

The diagram above depicts our modifications atop the original architecture.  

The convolutional neural net served to extract features from the input frames. These contributed to roughly 20M of the 23M parameters in the architecture and adds a lot of complexity. We propose to replace the entire convolutional network by performing optical flow (described below) and passing the flow vectors to the recurrent neural network.  

In addition to that, we also replace the LSTM layer with a GRU layer as the number of parameters is lesser for a GRU layer and hence it's less prone to over-fitting.

### Data preparation

In the preprocessing step, we discard the redundant information in the video and focus on the mouth region. For this we use facial landmarks. Facial landmarks is a subset of the shape prediction problem. A shape predictor gets key points of interest along the shape. The first step here is to detect the face. In this application, all we require is a bounding box for the face. The second step is to detect key facial features. We use [dlib's](http://dlib.net/) facial landmark detector. This pre-trained facial landmark detector trained on [iBUG 300-W dataset](https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/) is used to estimate the location of 68 points that map to facial structures on the face. Points 49 to 68 correspond to the mouth region. The extremes of the landmark points are used to generate a bounding box for the mouth regions. There is potential to use the landmarks for the mouth (and jaw) to track movement across frames for alternate algorithms. 

### Optical Flow
![Optical Flow](https://github.com/sukanyavenkataraman/cv-project/blob/master/Images/of.png)

[Optical Flow](https://en.wikipedia.org/wiki/Optical_flow) is used to obtain the distribution of apparent velocities of objects. We use it to extract features as only the points moving between adjacent frames contribute to the word being spoken and these are calculated using optical flow, giving us the flow vectors.  

We use two variants of optical flow: 

**1. Sparse optical flow**

We extract the keypoints using dlib and track only these points.  

**2. Dense optical flow**

In cases where we are not able to extract the keypoints using dlib, we used dense optical flow. This involves tracking all the pixels in the image. While computationally expensive when compared to optical flow, this allows us to extract more features from the frames. 

## Experiments

We both our architecture, and the state-of-the-art on the two data sets - AVLetters and GRID, and used the following metrics for comparison -

1. CTC Loss (Validation + Training)- As explained above
2. Word/Character error rate - The fraction of character/word substitutions, insertions and deletions to the number of characters/words in the sentence
3. Bilingual Evaluation Understudy (BLEU) - A modified form of precision that compares the model output with reference output. Read more [here](https://en.wikipedia.org/wiki/BLEU)

### AVLETTERS
Metric/Architecture | Our architecture | Baseline
--- | --- | ---
Number of hyper parameters | __20 Million__ | 23 Million
Time per epoch | __~20 s__ | ~40 s

Since we replace the spatio-temporal front end and resnet with optical flow vectors, our architecture has lesser number of hyper parameters to tune, and reduces the training time per epoch by half.

## Difficulties and Challenges

We had two main challenges: the state-of-art neural network was complex (Time distributed convolutional layers in combination with bidirectional LSTMs), and the size of data was huge (GRID was a 70GB corpus). Thus, we weren't able to successfully train the neural network on the entire data and report the train and test accuracies. Added to this, the loss function used during training, CTC (Connectionist Temporal Classification) doesn't give good results for small amounts of data, or long time sequences (GRID was 75 frames per video).

## Future Work
